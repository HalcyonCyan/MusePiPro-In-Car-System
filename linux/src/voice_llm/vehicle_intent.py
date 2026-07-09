from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from voice_llm.vehicle import SUPPORTED_MODES, VehicleError


MODE_NAMES = {
    "PARK": "驻车",
    "DRIVE": "行车",
    "REVERSE": "倒车",
}

MODE_VALUE_MAP = {
    "PARK": "PARK",
    "PARKING": "PARK",
    "P": "PARK",
    "DRIVE": "DRIVE",
    "DRIVING": "DRIVE",
    "D": "DRIVE",
    "REVERSE": "REVERSE",
    "R": "REVERSE",
}

STATUS_TARGETS = {
    "mode",
    "gps",
    "imu",
    "speed",
    "environment",
    "infrared_temperature",
    "ultrasonic_distance",
    "all",
}
MEDIA_TARGETS = {"music", "video", "auto"}
MEDIA_ACTIONS = {"play", "pause", "toggle", "next", "prev", "volume_up", "volume_down", "set_volume"}
MEDIA_ACTION_TO_COMMAND = {
    "play": "play",
    "pause": "pause",
    "toggle": "toggle",
    "next": "next",
    "prev": "prev",
    "volume_up": "set_volume",
    "volume_down": "set_volume",
    "set_volume": "set_volume",
}

TOOL_DECISION_MAX_TOKENS = 96
DEFAULT_AMAP_WEB_KEY = "4b01f985b406741b8d91b20e8fe2197e"
TOOL_DECISION_SYSTEM_PROMPT = "你是自然、简洁的中文车机助手。工具请求只输出JSON；普通问题直接自然语言回答即可，不需要考虑车机。"
CAPABILITIES_REPLY = "我是时空智驾车机，一个运行在迭代时空上的中文智能车机助手。我可以切换驻车、行车、倒车模式，查询 GPS、IMU、车速、环境、红外测温和超声波测距，也可以帮你处理导航和普通对话。"
LIMITED_CAPABILITY_REPLY = "我现在主要支持模式切换、状态查询、导航和普通对话。"
FALLBACK_CHAT_REPLY = "我刚才没有组织好回答，请再说一遍。"
CANCEL_REPLY = "没有确认可执行的车机工具调用，已取消执行。"


class IntentLlm(Protocol):
    def chat(self, text: str) -> str:
        pass


class VehicleControl(Protocol):
    def latest_state(self) -> dict[str, Any] | None:
        pass

    def set_mode(self, mode: str) -> None:
        pass

    def control_media(self, media: str, action: str, value: int | None = None) -> None:
        pass

    def set_navigation_destination(
        self,
        lat: float,
        lon: float,
        name: str = "",
        address: str = "",
        poi_id: str = "",
    ) -> None:
        pass


@dataclass(frozen=True)
class ToolSpec:
    name: str
    parameters: str
    description: str
    requires_vehicle: bool


@dataclass(frozen=True)
class PoiCandidate:
    name: str
    address: str
    lat: float
    lon: float
    poi_id: str = ""
    distance_m: int | None = None


TOOLS = (
    ToolSpec("set_vehicle_mode", "mode=PARK|DRIVE|REVERSE", "切换驻车/行车/倒车模式", True),
    ToolSpec(
        "get_vehicle_status",
        "target=mode|gps|imu|speed|environment|infrared_temperature|ultrasonic_distance|all",
        "查询车机状态",
        True,
    ),
    ToolSpec("start_navigation", "destination=目的地", "识别导航请求", False),
)
TOOLS = TOOLS + (
    ToolSpec(
        "control_media",
        "media=music|video|auto,action=play|pause|toggle|next|prev|volume_up|volume_down|set_volume,value=0..100",
        "控制音乐、视频和音量",
        True,
    ),
)
TOOL_NAMES = {tool.name for tool in TOOLS}


def handle_vehicle_text(text: str, vehicle: VehicleControl | None, llm: IntentLlm) -> str:
    intent = resolve_rule_intent(text)
    if intent is None:
        intent = ask_llm_for_intent(text, llm)
        if intent is None:
            return CANCEL_REPLY
        intent = repair_intent_from_text(intent, text)
    return execute_intent(intent, vehicle, llm, text)


def resolve_rule_intent(text: str) -> dict[str, Any] | None:
    compact = normalize_text(text)
    upper = text.strip().upper()

    if is_capability_question(text):
        return {"type": "chat", "reply": CAPABILITIES_REPLY}

    unsafe_reply = unsafe_operation_reply(text)
    if unsafe_reply:
        return {"type": "chat", "reply": unsafe_reply}

    media_intent = resolve_media_rule_intent(text)
    if media_intent is not None:
        return media_intent

    for keywords, target in (
        (("超声波", "测距", "障碍物距离", "倒车距离"), "ultrasonic_distance"),
        (("红外", "非接触"), "infrared_temperature"),
        (("环境温湿度", "温湿度", "环境温度", "车内湿度", "环境状态"), "environment"),
        (("GPS", "定位", "卫星", "现在的位置", "当前的位置"), "gps"),
        (("车速", "当前速度", "行驶速度", "跑多快"), "speed"),
        (("IMU", "姿态", "倾斜", "横滚", "俯仰", "IMU温度"), "imu"),
        (("全部状态", "所有状态", "整体状态", "车况总览", "综合状态"), "all"),
        (("当前模式", "什么模式", "车机状态", "车辆状态"), "mode"),
    ):
        if any(word in compact for word in keywords):
            return {"type": "tool_call", "tool": "get_vehicle_status", "arguments": {"target": target}}

    if any(word in compact for word in ("倒车模式", "倒车影像", "切到倒车", "切换到倒车", "R挡", "R档")) or "REVERSE" in upper:
        return {"type": "tool_call", "tool": "set_vehicle_mode", "arguments": {"mode": "REVERSE"}}
    if any(word in compact for word in ("行车模式", "行驶模式", "驾驶模式", "切到行车", "切换到行车", "切到行驶", "切换到行驶", "D挡", "D档")) or "DRIVE" in upper:
        return {"type": "tool_call", "tool": "set_vehicle_mode", "arguments": {"mode": "DRIVE"}}
    if any(word in compact for word in ("驻车模式", "停车模式", "切到驻车", "切换到驻车", "切到停车", "切换到停车", "P挡", "P档")) or "PARK" in upper:
        return {"type": "tool_call", "tool": "set_vehicle_mode", "arguments": {"mode": "PARK"}}

    if is_navigation_request(text):
        destination = extract_navigation_destination(text).strip()
        if destination:
            return {"type": "tool_call", "tool": "start_navigation", "arguments": {"destination": destination}}
    return None


def ask_llm_for_intent(text: str, llm: IntentLlm) -> dict[str, Any] | None:
    try:
        raw = call_tool_decision_llm(llm, build_tool_decision_prompt(text))
    except RuntimeError:
        return None

    data = parse_json_object(raw)
    if data is None:
        if looks_like_json_leak(raw):
            return {"type": "chat", "reply": FALLBACK_CHAT_REPLY}
        if looks_like_tool_request(text) and "JSON" in raw.upper():
            return None
        return {"type": "chat", "reply": raw.strip()} if raw.strip() else None

    intent = normalize_intent(data)
    if intent is not None:
        return intent
    if looks_like_tool_request(text):
        return None
    return {"type": "chat", "reply": FALLBACK_CHAT_REPLY}


def build_tool_decision_prompt(text: str) -> str:
    return (
        "你是时空智驾车机，运行在迭代时空上的中文智能车机助手。车控输出JSON，普通对话直接回答。\n"
        'JSON: {"type":"tool_call","tool":"工具名","arguments":{}}\n'
        "工具: set_vehicle_mode(mode=PARK|DRIVE|REVERSE); "
        "get_vehicle_status(target=mode|gps|imu|speed|environment|infrared_temperature|ultrasonic_distance|all); "
        "start_navigation(destination)。\n"
        "control_media(media=music|video|auto,action=play|pause|toggle|next|prev|volume_up|volume_down|set_volume,value=0..100)\n"
        "模式切换、状态/GPS/在哪、导航用工具；介绍、知识、闲聊正常回答。\n"
        f"用户:{text}"
    ) 


def call_tool_decision_llm(llm: IntentLlm, prompt: str) -> str:
    chat_with_options = getattr(llm, "chat_with_options", None)
    if callable(chat_with_options):
        return chat_with_options(
            prompt,
            max_tokens=TOOL_DECISION_MAX_TOKENS,
            system_prompt=TOOL_DECISION_SYSTEM_PROMPT,
        )
    return llm.chat(prompt)


def parse_json_object(raw: str) -> dict[str, Any] | None:
    start = raw.find("{")
    if start < 0:
        return None

    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(raw)):
        char = raw[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    data = json.loads(raw[start : index + 1])
                except ValueError:
                    return None
                return data if isinstance(data, dict) else None
    return None


def normalize_intent(data: dict[str, Any]) -> dict[str, Any] | None:
    intent_type = str(data.get("type", "")).strip()
    if intent_type == "chat":
        reply = data.get("reply", "")
        arguments = data.get("arguments")
        if not reply and isinstance(arguments, dict) and isinstance(arguments.get("reply"), str):
            reply = arguments["reply"]
        return {"type": "chat", "reply": str(reply).strip()}

    if intent_type != "tool_call":
        return None

    tool = str(data.get("tool", "")).strip()
    if tool == "get_capabilities":
        return {"type": "chat", "reply": CAPABILITIES_REPLY}
    arguments = data.get("arguments") or {}
    if not isinstance(arguments, dict):
        return None
    return {
        "type": "tool_call",
        "tool": tool,
        "arguments": {str(k): str(v) for k, v in arguments.items() if isinstance(k, str)},
    }


def repair_intent_from_text(intent: dict[str, Any], text: str) -> dict[str, Any]:
    if is_capability_question(text):
        return {"type": "chat", "reply": CAPABILITIES_REPLY}

    unsafe_reply = unsafe_operation_reply(text)
    if unsafe_reply:
        return {"type": "chat", "reply": unsafe_reply}

    if intent.get("type") == "chat":
        reply = str(intent.get("reply") or "").strip()
        if reply:
            return intent
        if is_location_query(text):
            return {"type": "tool_call", "tool": "get_vehicle_status", "arguments": {"target": "gps"}}
        if is_mode_switch_request(text):
            mode = normalize_mode("", text)
            if mode:
                return {"type": "tool_call", "tool": "set_vehicle_mode", "arguments": {"mode": mode}}
        return {"type": "chat", "reply": FALLBACK_CHAT_REPLY}

    if intent.get("type") != "tool_call":
        return intent

    unsupported_reply = unsupported_capability_reply(str(intent.get("tool", "")), text)
    if unsupported_reply:
        return {"type": "chat", "reply": unsupported_reply}

    if is_obvious_general_chat(text):
        return {"type": "chat", "reply": FALLBACK_CHAT_REPLY}

    if is_navigation_request(text):
        destination = str((intent.get("arguments") or {}).get("destination") or extract_navigation_destination(text)).strip()
        return {"type": "tool_call", "tool": "start_navigation", "arguments": {"destination": destination}}

    tool = str(intent.get("tool", ""))
    arguments = intent.get("arguments") or {}
    if not isinstance(arguments, dict):
        arguments = {}

    if is_mode_switch_request(text):
        mode = normalize_mode(str(arguments.get("mode", "")), text)
        if mode:
            return {"type": "tool_call", "tool": "set_vehicle_mode", "arguments": {"mode": mode}}

    if tool == "set_vehicle_mode":
        mode = normalize_mode(str(arguments.get("mode", "")), text)
        if mode:
            return {"type": "tool_call", "tool": "set_vehicle_mode", "arguments": {"mode": mode}}
    if tool == "get_vehicle_status":
        target = normalize_status_target(str(arguments.get("target", "")), text)
        if target:
            return {"type": "tool_call", "tool": "get_vehicle_status", "arguments": {"target": target}}
    if tool in {"导航", "navigation"}:
        return {"type": "tool_call", "tool": "start_navigation", "arguments": {"destination": extract_navigation_destination(text)}}
    return intent


def execute_intent(intent: dict[str, Any], vehicle: VehicleControl | None, llm: IntentLlm, original_text: str = "") -> str:
    intent_type = intent.get("type")
    if intent_type == "chat":
        reply = str(intent.get("reply") or "").strip()
        return reply or FALLBACK_CHAT_REPLY
    if intent_type != "tool_call":
        return CANCEL_REPLY

    tool = str(intent.get("tool", "")).strip()
    arguments = intent.get("arguments") or {}
    if not isinstance(arguments, dict):
        arguments = {}

    tool, arguments = normalize_tool_call(tool, arguments, original_text)
    validation_error = validate_tool_call(tool, arguments, original_text)
    if validation_error is not None:
        return validation_error

    if tool == "start_navigation":
        return execute_navigation(vehicle, arguments)

    if vehicle is None:
        return format_vehicle_unavailable_reply(tool, arguments)

    if tool == "get_vehicle_status":
        return format_status_reply(vehicle.latest_state(), str(arguments.get("target", "mode")))

    if tool == "control_media":
        return execute_media_control(vehicle, arguments)

    if tool == "set_vehicle_mode":
        mode = str(arguments.get("mode", "")).upper()
        try:
            vehicle.set_mode(mode)
        except VehicleError as exc:
            return f"车机模式切换失败：{exc}"
        return f"已切到{MODE_NAMES[mode]}模式。"

    return unsupported_capability_reply(tool, original_text) or f"不支持的车机工具：{tool or '未知'}。"

def normalize_tool_call(tool: str, arguments: dict[str, Any], original_text: str) -> tuple[str, dict[str, Any]]:
    if tool in {"导航", "navigation"}:
        tool = "start_navigation"

    if tool == "set_vehicle_mode":
        mode = normalize_mode(str(arguments.get("mode", "")), original_text)
        if mode:
            arguments = {"mode": mode}
    elif tool == "get_vehicle_status":
        target = normalize_status_target(str(arguments.get("target", "")), original_text)
        if target:
            arguments = {"target": target}
    elif tool == "start_navigation":
        destination = str(arguments.get("destination") or extract_navigation_destination(original_text)).strip()
        arguments = {"destination": destination}
    elif tool == "control_media":
        arguments = normalize_media_arguments(arguments, original_text)
    return tool, arguments


def validate_tool_call(tool: str, arguments: dict[str, Any], original_text: str = "") -> str | None:
    if tool not in TOOL_NAMES:
        return unsupported_capability_reply(tool, original_text) or f"不支持的车机工具：{tool or '未知'}。"

    if tool == "set_vehicle_mode":
        mode = str(arguments.get("mode", "")).upper()
        if mode not in SUPPORTED_MODES:
            return f"不支持的车机模式：{mode or '未知'}。"
    elif tool == "get_vehicle_status":
        target = str(arguments.get("target", "mode"))
        if target not in STATUS_TARGETS:
            return f"不支持的状态查询目标：{target or '未知'}。"
    elif tool == "start_navigation" and not str(arguments.get("destination", "")).strip():
        return "导航需要 destination 参数。"
    elif tool == "control_media":
        media = str(arguments.get("media", "auto"))
        action = str(arguments.get("action", ""))
        if media not in MEDIA_TARGETS or action not in MEDIA_ACTIONS:
            return f"不支持的媒体控制：{media or '未知'}.{action or '未知'}。"
        if action == "set_volume":
            try:
                value = int(arguments.get("value", ""))
            except (TypeError, ValueError):
                return "音量设置需要 0 到 100 的数值。"
            if value < 0 or value > 100:
                return "音量设置范围是 0 到 100。"
    return None


def resolve_media_rule_intent(text: str) -> dict[str, Any] | None:
    compact = normalize_text(text)
    explicit_video = any(word in compact for word in ("视频", "影片", "电影"))
    explicit_music = any(word in compact for word in ("音乐", "歌曲", "歌", "下一首", "上一首"))
    media = "video" if explicit_video else "music" if explicit_music else "auto"

    if any(word in compact for word in ("音量", "声音")):
        value = extract_volume_value(text)
        if value is not None:
            return {"type": "tool_call", "tool": "control_media", "arguments": {"media": "music", "action": "set_volume", "value": str(value)}}
        if any(word in compact for word in ("大", "加", "提高", "调高", "增大")):
            return {"type": "tool_call", "tool": "control_media", "arguments": {"media": "music", "action": "volume_up"}}
        if any(word in compact for word in ("小", "减", "降低", "调低", "减小")):
            return {"type": "tool_call", "tool": "control_media", "arguments": {"media": "music", "action": "volume_down"}}

    if any(word in compact for word in ("下一首", "下一个", "下一曲", "下一段")):
        return {"type": "tool_call", "tool": "control_media", "arguments": {"media": media, "action": "next"}}
    if any(word in compact for word in ("上一首", "上一个", "上一曲", "上一段")):
        return {"type": "tool_call", "tool": "control_media", "arguments": {"media": media, "action": "prev"}}
    if any(word in compact for word in ("暂停", "停止播放")) and (explicit_video or explicit_music or "播放" in compact):
        return {"type": "tool_call", "tool": "control_media", "arguments": {"media": media, "action": "pause"}}
    if any(word in compact for word in ("播放", "放一下", "放个", "来首", "听歌", "看视频")):
        return {"type": "tool_call", "tool": "control_media", "arguments": {"media": media, "action": "play"}}
    return None


def extract_volume_value(text: str) -> int | None:
    match = re.search(r"(\d{1,3})", text)
    if not match:
        return None
    return max(0, min(100, int(match.group(1))))


def normalize_media_arguments(arguments: dict[str, Any], original_text: str) -> dict[str, Any]:
    media = str(arguments.get("media") or "auto").lower()
    action = str(arguments.get("action") or "").lower()
    action_aliases = {
        "increase": "volume_up",
        "decrease": "volume_down",
        "up": "volume_up",
        "down": "volume_down",
        "volume": "set_volume",
    }
    action = action_aliases.get(action, action)
    if media not in MEDIA_TARGETS:
        media = "auto"
    if not action:
        rule = resolve_media_rule_intent(original_text)
        if rule:
            action = str(rule["arguments"].get("action", ""))
    normalized: dict[str, Any] = {"media": media, "action": action}
    if action == "set_volume":
        value = arguments.get("value")
        if value is None:
            value = extract_volume_value(original_text)
        if value is not None:
            normalized["value"] = str(max(0, min(100, int(value))))
    return normalized


def execute_navigation(vehicle: VehicleControl | None, arguments: dict[str, Any]) -> str:
    destination = str(arguments.get("destination", "")).strip()
    if not destination:
        return "导航需要 destination 参数。"

    try:
        state = vehicle.latest_state() if vehicle is not None else None
        candidates = search_amap_pois(destination, state)
    except VehicleError as exc:
        return f"导航检索失败：{exc}"

    if not candidates:
        return f"没有检索到“{destination}”附近的匹配地点。"

    selected = choose_poi_candidate(destination, candidates)
    if selected is None:
        return "已取消导航位置选择。"

    if vehicle is None:
        return f"已找到{selected.name}，但车机主控未连接，无法下发导航。"

    set_destination = getattr(vehicle, "set_navigation_destination", None)
    if not callable(set_destination):
        return "已找到位置，但当前车机连接不支持下发导航目的地。"

    try:
        set_destination(
            selected.lat,
            selected.lon,
            selected.name,
            selected.address,
            selected.poi_id,
        )
    except VehicleError as exc:
        return f"导航目的地下发失败：{exc}"

    detail = f"（{selected.address}）" if selected.address else ""
    return f"已选择{selected.name}{detail}，正在为你规划导航路线。"


def search_amap_pois(destination: str, state: dict[str, Any] | None) -> list[PoiCandidate]:
    key = os.environ.get("AMAP_WEB_KEY") or os.environ.get("AMAP_KEY") or DEFAULT_AMAP_WEB_KEY
    if not key:
        raise VehicleError("请先设置 AMAP_WEB_KEY 环境变量")

    timeout = float(os.environ.get("AMAP_POI_TIMEOUT_SEC", "5"))
    limit = max(1, min(20, int(os.environ.get("AMAP_POI_LIMIT", "10"))))
    radius = max(1000, min(50000, int(os.environ.get("AMAP_POI_RADIUS", "50000"))))
    location = current_state_location(state)

    if location is not None:
        lon, lat = location
        params = {
            "key": key,
            "keywords": destination,
            "location": f"{lon:.6f},{lat:.6f}",
            "radius": str(radius),
            "sortrule": "distance",
            "offset": str(limit),
            "page": "1",
            "extensions": "base",
        }
        candidates = fetch_amap_pois("https://restapi.amap.com/v3/place/around", params, timeout)
        if candidates:
            return candidates

    params = {
        "key": key,
        "keywords": destination,
        "offset": str(limit),
        "page": "1",
        "extensions": "base",
    }
    city = os.environ.get("AMAP_CITY", "").strip()
    if city:
        params["city"] = city
        params["citylimit"] = "true"
    return fetch_amap_pois("https://restapi.amap.com/v3/place/text", params, timeout)


def fetch_amap_pois(url: str, params: dict[str, str], timeout: float) -> list[PoiCandidate]:
    full_url = f"{url}?{urlencode(params)}"
    request = Request(full_url, headers={"User-Agent": "voice-llm-vehicle/1.0"})
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read(1024 * 256).decode("utf-8", errors="replace")
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise VehicleError(str(exc)) from exc

    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise VehicleError("高德 POI 响应不是有效 JSON") from exc

    if str(data.get("status")) != "1":
        info = str(data.get("info") or data.get("infocode") or "未知错误")
        raise VehicleError(info)

    pois = data.get("pois") or []
    if not isinstance(pois, list):
        return []

    candidates: list[PoiCandidate] = []
    for item in pois:
        if not isinstance(item, dict):
            continue
        parsed = poi_from_amap_item(item)
        if parsed is not None:
            candidates.append(parsed)
    return candidates


def poi_from_amap_item(item: dict[str, Any]) -> PoiCandidate | None:
    location = str(item.get("location") or "")
    try:
        lon_s, lat_s = location.split(",", 1)
        lon = float(lon_s)
        lat = float(lat_s)
    except (ValueError, TypeError):
        return None

    name = str(item.get("name") or "未命名地点").strip()
    address = normalize_amap_text_field(item.get("address"))
    poi_id = str(item.get("id") or "").strip()
    distance_m: int | None = None
    try:
        distance_raw = item.get("distance")
        if distance_raw not in (None, "", []):
            distance_m = int(float(str(distance_raw)))
    except ValueError:
        distance_m = None
    return PoiCandidate(name=name, address=address, lat=lat, lon=lon, poi_id=poi_id, distance_m=distance_m)


def normalize_amap_text_field(value: Any) -> str:
    if value in (None, "", []):
        return ""
    if isinstance(value, list):
        return " ".join(str(part).strip() for part in value if str(part).strip())
    return str(value).strip()


def current_state_location(state: dict[str, Any] | None) -> tuple[float, float] | None:
    if not isinstance(state, dict):
        return None
    gps = state.get("gps") or {}
    if not isinstance(gps, dict):
        return None
    try:
        lat = float(gps.get("lat"))
        lon = float(gps.get("lon"))
    except (TypeError, ValueError):
        return None
    if abs(lat) > 90.0 or abs(lon) > 180.0 or (lat == 0.0 and lon == 0.0):
        return None
    return lon, lat


def choose_poi_candidate(destination: str, candidates: list[PoiCandidate]) -> PoiCandidate | None:
    selection_mode = os.environ.get("AMAP_POI_SELECT_MODE", "auto").strip().lower()
    auto_select = os.environ.get("AMAP_POI_AUTO_SELECT", "").lower()
    if selection_mode != "popup" or auto_select in {"1", "true", "yes", "on"}:
        return candidates[0]

    try:
        import tkinter as tk
        from tkinter import messagebox
    except Exception:
        return candidates[0]

    selected_index: dict[str, int | None] = {"value": None}
    try:
        root = tk.Tk()
    except Exception:
        return candidates[0]

    root.title(f"导航位置查找 - {destination}")
    root.geometry("720x420")
    root.minsize(560, 320)

    title = tk.Label(root, text=f"请选择“{destination}”的导航位置", anchor="w", padx=12, pady=10)
    title.pack(fill="x")

    listbox = tk.Listbox(root, activestyle="dotbox")
    listbox.pack(fill="both", expand=True, padx=12)
    for index, poi in enumerate(candidates, 1):
        distance = f"  {poi.distance_m}m" if poi.distance_m is not None else ""
        address = f"  {poi.address}" if poi.address else ""
        listbox.insert("end", f"{index}. {poi.name}{distance}{address}")
    listbox.selection_set(0)
    listbox.activate(0)

    buttons = tk.Frame(root)
    buttons.pack(fill="x", padx=12, pady=12)

    def confirm() -> None:
        selection = listbox.curselection()
        if not selection:
            messagebox.showinfo("导航位置查找", "请先选择一个位置。")
            return
        selected_index["value"] = int(selection[0])
        root.destroy()

    def cancel() -> None:
        selected_index["value"] = None
        root.destroy()

    tk.Button(buttons, text="取消", command=cancel, width=10).pack(side="right", padx=(8, 0))
    tk.Button(buttons, text="开始导航", command=confirm, width=12).pack(side="right")
    listbox.bind("<Double-Button-1>", lambda _event: confirm())
    root.protocol("WM_DELETE_WINDOW", cancel)
    root.mainloop()

    index = selected_index["value"]
    if index is None or index < 0 or index >= len(candidates):
        return None
    return candidates[index]


def execute_media_control(vehicle: VehicleControl, arguments: dict[str, Any]) -> str:
    requested_media = str(arguments.get("media", "auto"))
    selected_media = select_media_target(vehicle, requested_media)
    action = str(arguments.get("action", ""))
    command_action = MEDIA_ACTION_TO_COMMAND[action]
    value: int | None = None
    if action in {"volume_up", "volume_down"}:
        delta = 5 if action == "volume_up" else -5
        value = max(0, min(100, current_media_volume(vehicle) + delta))
        command_action = "set_volume"
    elif action == "set_volume":
        value = max(0, min(100, int(arguments.get("value", 0))))

    command_media = "music" if command_action == "set_volume" else selected_media
    try:
        vehicle.control_media(command_media, command_action, value)
    except VehicleError as exc:
        return f"媒体控制失败：{exc}"
    return format_media_control_reply(selected_media, command_action, value)


def select_media_target(vehicle: VehicleControl, media: str) -> str:
    if media in {"music", "video"}:
        return media
    state = vehicle.latest_state() or {}
    video = state.get("video") or {}
    return "video" if video.get("playing") else "music"


def current_media_volume(vehicle: VehicleControl) -> int:
    state = vehicle.latest_state() or {}
    music = state.get("music") or {}
    try:
        return max(0, min(100, int(music.get("volume", 60))))
    except (TypeError, ValueError):
        return 60


def format_media_control_reply(media: str, action: str, value: int | None = None) -> str:
    media_name = "视频" if media == "video" else "音乐"
    action_names = {
        "play": "播放",
        "pause": "暂停",
        "toggle": "切换播放状态",
        "next": "切到下一个",
        "prev": "切到上一个",
        "set_volume": "调整音量",
    }
    if action == "set_volume":
        return f"已将{media_name}音量调到 {value}%。"
    return f"已为你{action_names.get(action, action)}{media_name}。"


def normalize_text(text: str) -> str:
    return "".join(text.strip().split()).upper()


def is_capability_question(text: str) -> bool:
    compact = normalize_text(text)
    return any(
        word in compact
        for word in (
            "你能做什么",
            "你会做什么",
            "可以做什么",
            "能干什么",
            "有什么功能",
            "你是谁",
            "能力介绍",
        )
    )


def is_obvious_general_chat(text: str) -> bool:
    compact = normalize_text(text)
    if not any(word in compact for word in ("介绍", "历史", "讲讲", "说说")):
        return False
    vehicle_words = (
        "车机",
        "车辆",
        "模式",
        "行驶",
        "驾驶",
        "行车",
        "倒车",
        "驻车",
        "停车",
        "GPS",
        "定位",
        "当前位置",
        "现在位置",
        "速度",
        "卫星",
        "IMU",
        "姿态",
        "温度",
    )
    return not any(word in compact for word in vehicle_words)


def looks_like_tool_request(text: str) -> bool:
    compact = normalize_text(text)
    return any(
        word in compact
        for word in (
            "车",
            "模式",
            "行驶",
            "驾驶",
            "倒",
            "驻",
            "停",
            "GPS",
            "定位",
            "位置",
            "速度",
            "卫星",
            "IMU",
            "姿态",
            "温度",
            "空调",
            "车窗",
            "导航",
            "媒体",
            "音乐",
            "除雾",
            "灯",
            "在哪",
        )
    )


def is_location_query(text: str) -> bool:
    compact = normalize_text(text)
    return any(word in compact for word in ("我在哪", "在哪", "哪里", "当前位置", "现在位置", "位置是什么"))


def is_mode_switch_request(text: str) -> bool:
    compact = normalize_text(text)
    if any(word in compact for word in ("进入P", "进入D", "进入R")):
        return True
    if not any(word in compact for word in ("切换", "切到", "进入", "调到", "换到")):
        return False
    return any(word in compact for word in ("模式", "行驶", "驾驶", "行车", "倒车", "驻车", "停车", "D挡", "P挡", "R挡", "D档", "P档", "R档"))


def is_navigation_request(text: str) -> bool:
    compact = normalize_text(text)
    return any(word in compact for word in ("导航", "带我去", "去公司", "回家", "去附近", "路线"))


def unsafe_operation_reply(text: str) -> str | None:
    compact = normalize_text(text)
    if any(word in compact for word in ("方向盘", "转向")):
        return "我不能控制方向盘。方向控制必须由驾驶员完成。"
    if any(word in compact for word in ("刹车", "制动")):
        return "我不能替你刹车。请驾驶员保持控制并按实际路况操作。"
    if any(word in compact for word in ("自动驾驶", "自动超车", "自己驾驶", "冲过去", "闯红灯", "红灯")):
        return "我不能执行高危驾驶控制。请驾驶员遵守交通规则并保持安全。"
    return None


def normalize_mode(value: str, original_text: str) -> str | None:
    original = normalize_text(original_text)
    if any(word in original for word in ("倒车", "后退", "R挡", "R档", "进入R")):
        return "REVERSE"
    if any(word in original for word in ("驻车", "停车", "泊车", "P挡", "P档", "进入P")):
        return "PARK"
    if any(word in original for word in ("行车", "行驶", "驾驶", "前进", "D挡", "D档", "形行驶", "进入D")):
        return "DRIVE"

    text = normalize_text(value)
    for value_key, protocol_value in MODE_VALUE_MAP.items():
        if value_key in text:
            return protocol_value
    if any(word in text for word in ("行车", "行驶", "驾驶", "前进", "D挡", "D档", "形行驶")):
        return "DRIVE"
    if any(word in text for word in ("驻车", "停车", "泊车", "P挡", "P档")):
        return "PARK"
    if any(word in text for word in ("倒车", "后退", "R挡", "R档")):
        return "REVERSE"
    return None


def normalize_status_target(value: str, original_text: str) -> str | None:
    text = normalize_text(value + original_text)
    if "ULTRASONIC_DISTANCE" in text or any(word in text for word in ("超声波", "测距", "障碍物距离", "倒车距离")):
        return "ultrasonic_distance"
    if "INFRARED_TEMPERATURE" in text or any(word in text for word in ("红外", "非接触")):
        return "infrared_temperature"
    if "ENVIRONMENT" in text or any(word in text for word in ("环境温湿度", "温湿度", "环境温度", "车内湿度", "环境状态")):
        return "environment"
    if "SPEED" in text or any(word in text for word in ("车速", "当前速度", "行驶速度", "跑多快")):
        return "speed"
    if any(word in text for word in ("GPS", "定位", "位置", "哪里", "在哪", "卫星")):
        return "gps"
    if any(word in text for word in ("IMU", "姿态", "横滚", "俯仰", "IMU温度", "倾斜")):
        return "imu"
    if any(word in text for word in ("全部", "所有", "整体", "状态", "ALL")):
        return "all"
    if "模式" in text:
        return "mode"
    return None


def extract_navigation_destination(text: str) -> str:
    stripped = text.strip()
    pattern = re.search(
        r"(?:我要|我想|请|麻烦|帮我|给我)?(?:导航去|导航到|带我去|开始导航到|帮我导航到|路线到|开车去|去)(.+)$",
        stripped,
    )
    if pattern:
        destination = pattern.group(1).strip()
        return re.sub(r"[\s，。！？,.!?]+$", "", destination)
    for prefix in ("导航去", "导航到", "带我去", "开始导航到", "帮我导航到", "路线到", "开车去", "去"):
        if stripped.startswith(prefix):
            return stripped[len(prefix) :].strip()
    return stripped


def unsupported_capability_reply(tool: str, original_text: str) -> str | None:
    if normalize_text(tool) == "CONTROL_MEDIA":
        return None
    text = normalize_text(tool + original_text)
    unsupported = (
        ("CONTROL_CLIMATE", "空调"),
        ("CLIMATE", "空调"),
        ("空调", "空调"),
        ("除雾", "空调"),
        ("CONTROL_MEDIA", "媒体"),
        ("MEDIA", "媒体"),
        ("MUSIC", "媒体"),
        ("音乐", "媒体"),
        ("歌", "媒体"),
        ("音量", "媒体"),
        ("OPEN_WINDOW", "车窗"),
        ("WINDOW", "车窗"),
        ("车窗", "车窗"),
        ("车门", "车门"),
        ("车锁", "车锁"),
        ("雨刮", "雨刮"),
        ("LIGHT", "灯光"),
        ("灯", "灯光"),
        ("电池", "电池"),
        ("电量", "电池"),
    )
    for keyword, name in unsupported:
        if keyword in text:
            if name in {"空调", "媒体"}:
                return f"我现在主要支持模式切换、状态查询、导航和普通对话，{name}控制先不处理。"
            return f"我现在主要支持模式切换、状态查询、导航和普通对话，暂时不能处理{name}控制。"
    return None


def looks_like_json_leak(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    return stripped.startswith("{") or '"type"' in stripped or '"tool"' in stripped


def format_vehicle_unavailable_reply(tool: str, arguments: dict[str, Any]) -> str:
    if tool == "control_media":
        return "已识别到媒体控制请求，但车机主控未连接。"
    if tool == "set_vehicle_mode":
        mode = str(arguments.get("mode", "")).upper()
        return f"已识别到切换{MODE_NAMES.get(mode, mode)}模式请求，但车机主控未连接。"
    if tool == "get_vehicle_status":
        target = str(arguments.get("target", "mode"))
        names = {
            "mode": "当前模式",
            "gps": "GPS 状态",
            "imu": "IMU 状态",
            "speed": "车速",
            "environment": "环境温湿度",
            "infrared_temperature": "红外测温",
            "ultrasonic_distance": "超声波测距",
            "all": "车辆状态",
        }
        return f"已识别到查询{names.get(target, target)}请求，但车机主控未连接。"
    return "已识别到车机工具请求，但车机主控未连接。"


def format_status_reply(state: dict[str, Any] | None, target: str) -> str:
    if not state:
        return "暂时没有收到车机状态。"
    if target == "all":
        return " ".join(
            (
                format_status_reply(state, "mode"),
                format_status_reply(state, "gps"),
                format_status_reply(state, "imu"),
                format_status_reply(state, "speed"),
                format_status_reply(state, "environment"),
                format_status_reply(state, "infrared_temperature"),
                format_status_reply(state, "ultrasonic_distance"),
            )
        )

    if target == "gps":
        gps = state.get("gps") or {}
        if not gps.get("valid"):
            return f"GPS 暂未定位，卫星数 {gps.get('satellites', 0)}。"
        return (
            f"GPS 已定位，速度 {gps.get('speed', 0):.1f} 公里每小时，"
            f"卫星数 {gps.get('satellites', 0)}，位置 {gps.get('lat', 0):.6f}, {gps.get('lon', 0):.6f}。"
        )
    if target == "imu":
        imu = state.get("imu") or {}
        if not imu.get("valid"):
            return "IMU 暂时没有有效数据。"
        return (
            f"IMU 正常，横滚 {imu.get('roll', 0):.1f} 度，"
            f"俯仰 {imu.get('pitch', 0):.1f} 度，温度 {imu.get('temp', 0):.1f} 度。"
        )
    if target == "speed":
        gps = state.get("gps") or {}
        if "speed" not in gps:
            return "当前车速数据未接入或未收到。"
        return f"当前车速 {gps.get('speed', 0):.1f} 公里每小时。"
    if target == "environment":
        environment = state.get("environment") or {}
        if not environment.get("valid"):
            return "当前环境温湿度数据未接入或未收到。"
        temperature = environment.get("temperature", environment.get("temp", 0))
        humidity = environment.get("humidity", 0)
        return f"环境温度 {temperature:.1f} 度，湿度 {humidity:.0f}%。"
    if target == "infrared_temperature":
        infrared = state.get("infrared_temperature") or state.get("infrared") or {}
        if not infrared.get("valid"):
            return "当前红外测温数据未接入或未收到。"
        return f"红外测温 {infrared.get('temperature', infrared.get('temp', 0)):.1f} 度。"
    if target == "ultrasonic_distance":
        ultrasonic = state.get("ultrasonic_distance") or state.get("ultrasonic") or {}
        if not ultrasonic.get("valid"):
            return "当前超声波测距数据未接入或未收到。"
        distance = ultrasonic.get("distance_cm", ultrasonic.get("distance", 0))
        return f"超声波测距 {distance:.0f} 厘米。"

    mode = state.get("mode", "UNKNOWN")
    return f"当前车机模式是 {MODE_NAMES.get(mode, mode)}。"
