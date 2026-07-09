"""Simple Flask web UI for voice_llm voice assistant.

Usage:
    python -m voice_llm.ui

This does NOT modify any existing code in the project.
It imports and reuses existing components.
"""
from __future__ import annotations

import io
import os
import sys
import time
from pathlib import Path

from flask import Flask, Response, render_template_string, request, jsonify

# Import existing project components
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice_llm.config import AppConfig
from voice_llm.llm import create_llm_client

app = Flask(__name__)

# Global (lazy-initialized) components
_config: AppConfig | None = None
_llm = None
_asr = None
_tts = None


def get_config() -> AppConfig:
    global _config
    if _config is None:
        _config = AppConfig()
    return _config


def get_llm():
    global _llm
    if _llm is None:
        _llm = create_llm_client(get_config())
    return _llm


def get_asr():
    global _asr
    if _asr is None:
        try:
            from voice_llm.asr import ChineseAsr
            _asr = ChineseAsr(get_config())
        except (ImportError, FileNotFoundError) as e:
            print(f"[UI] ASR 不可用: {e}")
    return _asr


def get_tts():
    global _tts
    if _tts is None:
        try:
            from voice_llm.tts import ChineseTts
            _tts = ChineseTts(get_config())
        except (ImportError, FileNotFoundError) as e:
            print(f"[UI] TTS 不可用: {e}")
    return _tts


def get_map_config() -> dict[str, object]:
    dotenv = _read_dotenv(Path(".env"))
    amap_js_key = _config_value(dotenv, "AMAP_JS_KEY") or _config_value(dotenv, "AMAP_WEB_KEY")
    amap_security_code = _config_value(dotenv, "AMAP_SECURITY_CODE")
    return {
        "amap_js_key": amap_js_key,
        "amap_security_code": amap_security_code,
        "configured": bool(amap_js_key),
    }


def _config_value(dotenv: dict[str, str], name: str) -> str:
    return os.environ.get(name, dotenv.get(name, "")).strip()


def _read_dotenv(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}

    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, value = stripped.split("=", 1)
        values[name.strip()] = value.strip().strip('"').strip("'")
    return values


# HTML Template (single-page, no external dependencies)
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>当前位置地图</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body, #map { width: 100%; height: 100%; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #f4f6f8; color: #17202a; }
  .topbar { position: fixed; z-index: 10; top: 16px; left: 16px; right: 16px; display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 12px 14px; background: rgba(255,255,255,0.94); border: 1px solid rgba(23,32,42,0.12); border-radius: 8px; box-shadow: 0 8px 24px rgba(23,32,42,0.12); }
  .title { font-size: 16px; font-weight: 650; }
  .status { flex: 1; text-align: right; font-size: 13px; color: #566573; }
  .status.error { color: #b03a2e; }
  .locate { border: 0; border-radius: 8px; padding: 9px 12px; background: #1f7a5c; color: #fff; font-size: 13px; cursor: pointer; }
  .locate:disabled { background: #95a5a6; cursor: wait; }
</style>
</head>
<body>
<div class="topbar">
  <div class="title">当前位置</div>
  <div class="status" id="status">正在加载地图...</div>
  <button class="locate" id="locateBtn" type="button">重新定位</button>
</div>
<div id="map"></div>

<script>
const statusEl = document.getElementById('status');
const locateBtn = document.getElementById('locateBtn');
let map = null;
let marker = null;
let geolocation = null;

function setStatus(msg, isError=false) {
  statusEl.textContent = msg;
  statusEl.className = 'status' + (isError ? ' error' : '');
}

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = src;
    script.onload = resolve;
    script.onerror = () => reject(new Error('高德地图脚本加载失败'));
    document.head.appendChild(script);
  });
}

function showPosition(position) {
  const point = [position.lng, position.lat];
  map.setZoomAndCenter(16, point);
  if (marker) {
    marker.setPosition(point);
  } else {
    marker = new AMap.Marker({
      map: map,
      position: point,
      title: '当前位置'
    });
  }
  setStatus('当前位置：' + point[0].toFixed(6) + ', ' + point[1].toFixed(6));
}

function formatLocationError(result) {
  const raw = result && result.message ? result.message : '';
  const lower = raw.toLowerCase();
  if (lower.includes('permission denied')) {
    return '请在浏览器中允许位置权限，然后点击重新定位。';
  }
  if (raw) {
    return raw;
  }
  return '定位失败，请确认浏览器定位权限已开启。';
}

function locateCurrentPosition() {
  locateBtn.disabled = true;
  setStatus('正在定位当前位置...');
  geolocation.getCurrentPosition(function(status, result) {
    locateBtn.disabled = false;
    if (status === 'complete') {
      showPosition(result.position);
      return;
    }
    setStatus(formatLocationError(result), true);
  });
}

async function initMap() {
  const resp = await fetch('/api/map-config');
  const config = await resp.json();
  if (!config.configured) {
    setStatus('请先在 .env 中设置 AMAP_WEB_KEY，或设置 AMAP_JS_KEY 环境变量', true);
    locateBtn.disabled = true;
    return;
  }

  if (config.amap_security_code) {
    window._AMapSecurityConfig = { securityJsCode: config.amap_security_code };
  }
  await loadScript('https://webapi.amap.com/maps?v=2.0&key=' + encodeURIComponent(config.amap_js_key));

  map = new AMap.Map('map', {
    zoom: 13,
    center: [116.397428, 39.90923],
    viewMode: '2D'
  });

  AMap.plugin('AMap.Geolocation', function() {
    geolocation = new AMap.Geolocation({
      enableHighAccuracy: true,
      timeout: 10000,
      zoomToAccuracy: true
    });
    map.addControl(geolocation);
    locateCurrentPosition();
  });
}

locateBtn.addEventListener('click', function() {
  if (geolocation) {
    locateCurrentPosition();
  }
});

initMap().catch(function(error) {
  locateBtn.disabled = true;
  setStatus(error.message, true);
});
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/api/map-config")
def api_map_config():
    return jsonify(get_map_config())


@app.route("/api/chat", methods=["POST"])
def api_chat():
    """Process text: LLM → TTS → return reply + audio."""
    data = request.get_json(force=True)
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "文本不能为空"}), 400

    llm = get_llm()
    if llm is None:
        return jsonify({"error": "LLM 不可用，请检查配置"}), 500

    steps: list[tuple[str, float]] = []

    # LLM
    t0 = time.perf_counter()
    try:
        reply = llm.chat(text)
    except Exception as e:
        return jsonify({"error": f"LLM 调用失败: {e}"}), 500
    t1 = time.perf_counter()
    steps.append(("LLM", t1 - t0))

    # TTS
    audio_url = None
    tts = get_tts()
    if tts is not None:
        try:
            runtime = get_config().runtime_dir
            runtime.mkdir(parents=True, exist_ok=True)
            wav_path = runtime / f"reply_{int(time.time())}.wav"
            tts.synthesize_to_file(reply, wav_path)
            audio_url = f"/audio/{wav_path.name}"
        except Exception as e:
            print(f"[UI] TTS 失败: {e}")
    t2 = time.perf_counter()
    if tts:
        steps.append(("TTS", t2 - t1))

    timing_str = " | ".join(f"{name}: {sec:.2f}s" for name, sec in steps)
    return jsonify({
        "reply": reply,
        "audio_path": audio_url,
        "timing": timing_str,
    })


@app.route("/api/asr", methods=["POST"])
def api_asr():
    """Transcribe uploaded WAV audio."""
    if "audio" not in request.files:
        return jsonify({"error": "请上传音频文件"}), 400

    file = request.files["audio"]
    asr = get_asr()
    if asr is None:
        return jsonify({"error": "ASR 不可用，请检查模型文件"}), 500

    try:
        runtime = get_config().runtime_dir
        runtime.mkdir(parents=True, exist_ok=True)
        wav_path = runtime / f"input_{int(time.time())}.wav"
        file.save(str(wav_path))
        text = asr.transcribe(wav_path)
        if not text:
            return jsonify({"error": "没有识别到有效中文"})
        return jsonify({"text": text})
    except Exception as e:
        return jsonify({"error": f"ASR 失败: {e}"}), 500


@app.route("/audio/<filename>")
def serve_audio(filename: str):
    """Serve generated audio files."""
    wav_path = get_config().runtime_dir / filename
    if not wav_path.is_file():
        return "文件不存在", 404
    return Response(
        wav_path.read_bytes(),
        mimetype="audio/wav",
        headers={"Content-Disposition": f"inline; filename={filename}"},
    )


@app.route("/api/status")
def api_status():
    """Return component availability status."""
    def check_comp(name: str) -> str:
        try:
            __import__(name)
            return "ok"
        except ImportError:
            return "missing: " + name

    llm_ok = get_llm() is not None
    asr_ok = get_asr() is not None
    tts_ok = get_tts() is not None

    return jsonify({
        "llm": "可用" if llm_ok else "不可用",
        "asr": "可用" if asr_ok else "不可用",
        "tts": "可用" if tts_ok else "不可用",
        "dependencies": {
            "sherpa_onnx": check_comp("sherpa_onnx"),
            "sounddevice": check_comp("sounddevice"),
            "soundfile": check_comp("soundfile"),
            "numpy": check_comp("numpy"),
        },
        "config": {
            "llama_server_url": get_config().llama_server_url,
            "llm_gguf_model": str(get_config().llm_gguf_model),
            "amap_configured": get_map_config()["configured"],
        },
    })


def main():
    import os
    import sys

    print("=" * 50, flush=True)
    print("  voice_llm Web UI", flush=True)
    print("=" * 50, flush=True)

    map_config = get_map_config()
    print(f"  高德地图: {'已配置' if map_config['configured'] else '未配置'}", flush=True)
    if not map_config["configured"]:
        print("  请先在 .env 中设置 AMAP_WEB_KEY，或设置 AMAP_JS_KEY。", flush=True)
    print(flush=True)
    print("  🌐 打开浏览器访问: http://127.0.0.1:5000", flush=True)
    print("  按 Ctrl+C 停止", flush=True)
    print("=" * 50, flush=True)

    try:
        app.run(host="127.0.0.1", port=5000, debug=False)
    except OSError as e:
        print(f"  ❌ 端口 5000 被占用: {e}", flush=True)
        print("  可修改 port=5000 为其他端口号。", flush=True)
        _pause_on_windows()


def _pause_on_windows():
    import os
    if os.name == "nt":
        input("  按 Enter 键退出...")


if __name__ == "__main__":
    main()
