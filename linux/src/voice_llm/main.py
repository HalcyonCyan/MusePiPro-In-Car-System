from __future__ import annotations

from voice_llm.asr import ChineseAsr
from voice_llm.audio import play_wav, record_until_enter, record_with_vad
from voice_llm.config import build_arg_parser, config_from_args
from voice_llm.llm import ChatClient, LlmError, create_llm_client
from voice_llm.timing import StepTimer
from voice_llm.tts import ChineseTts
from voice_llm.vehicle import VehicleClient, VehicleError
from voice_llm.vehicle_intent import handle_vehicle_text


TEXT_INPUT_PROMPT = "按回车开始监听，或直接输入文字后回车。\n"
SYSTEM_PREFIX = "系统"
SYSTEM_PREFIX_SEPARATORS = " \t\r\n，。:：；;"

MEDIA_REPLY_KEYWORDS = ("音乐", "视频", "媒体", "音量", "播放", "暂停", "下一首", "上一首")
MEDIA_COMMAND_KEYWORDS = (
    "播放音乐",
    "播放视频",
    "放音乐",
    "放视频",
    "听歌",
    "看视频",
    "暂停音乐",
    "暂停视频",
    "停止播放",
    "下一首",
    "上一首",
    "音量",
)


def parse_system_prefix(text: str) -> str | None:
    text = text.strip()
    if not text.startswith(SYSTEM_PREFIX):
        return None
    return text[len(SYSTEM_PREFIX) :].lstrip(SYSTEM_PREFIX_SEPARATORS)


def should_skip_tts_reply(user_text: str, reply: str) -> bool:
    compact_text = "".join(user_text.strip().split())
    compact_reply = "".join(reply.strip().split())
    if any(word in compact_text for word in MEDIA_COMMAND_KEYWORDS):
        return True
    return compact_reply.startswith(("已为你", "已将")) and any(
        word in compact_reply for word in MEDIA_REPLY_KEYWORDS
    )


def run_once(
    asr: ChineseAsr,
    llm: ChatClient,
    tts: ChineseTts,
    config,
    timer: StepTimer | None = None,
    vehicle: VehicleClient | None = None,
    text_input_provider=None,
    continuous: bool = False,
) -> None:
    timer = StepTimer() if timer is None else timer

    user_text = ""
    if text_input_provider is not None:
        user_text = text_input_provider(TEXT_INPUT_PROMPT).strip()

    if not user_text:
        with timer.measure("录音"):
            if config.record_mode == "manual":
                record_until_enter(config.input_wav, config)
            elif continuous:
                record_with_vad(config.input_wav, config, wait_for_enter=False)
            else:
                record_with_vad(config.input_wav, config)

        with timer.measure("ASR"):
            user_text = asr.transcribe(config.input_wav)

    if not user_text:
        print("没有识别到有效中文，请重试。")
        timer.print_summary()
        return

    if continuous:
        command_text = parse_system_prefix(user_text)
        if command_text:
            user_text = command_text

    print(f"你：{user_text}")
    with timer.measure("LLM"):
        if config.vehicle_enabled:
            reply = handle_vehicle_text(user_text, vehicle, llm)
        else:
            reply = llm.chat(user_text)
    print(f"助手：{reply}")

    if config.vehicle_enabled and should_skip_tts_reply(user_text, reply):
        print("媒体控制已执行，跳过语音回复播放以避免占用音乐/视频声卡。")
        timer.print_summary()
        return

    with timer.measure("TTS"):
        tts.synthesize_to_file(reply, config.reply_wav)

    if config.play_audio:
        try:
            with timer.measure("播放"):
                play_wav(config.reply_wav, config.audio_output_device)
        except RuntimeError as exc:
            print(f"语音回复播放失败，继续监听：{exc}")
    else:
        print(f"已合成语音：{config.reply_wav}")

    timer.print_summary()


def create_vehicle_client(config) -> VehicleClient | None:
    if not config.vehicle_enabled:
        return None
    client = VehicleClient(config.vehicle_ws_url)
    try:
        client.connect()
    except (OSError, VehicleError) as exc:
        print(f"车机主控连接失败，已降级为普通对话：{exc}")
        return None
    print(f"车机主控已连接：{config.vehicle_ws_url}")
    return client


def main() -> int:
    parser = build_arg_parser()
    config = config_from_args(parser.parse_args())
    config.runtime_dir.mkdir(parents=True, exist_ok=True)

    try:
        asr = ChineseAsr(config)
        tts = ChineseTts(config)
        llm = create_llm_client(config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"启动失败：{exc}")
        return 2

    vehicle = create_vehicle_client(config)

    print("中文车机语音助手已启动。输入 Ctrl+C 退出。")
    while True:
        try:
            input_provider = None if config.continuous else input
            run_once(
                asr,
                llm,
                tts,
                config,
                vehicle=vehicle,
                text_input_provider=input_provider,
                continuous=config.continuous,
            )
        except KeyboardInterrupt:
            print("\n已退出。")
            return 0
        except LlmError as exc:
            print(f"LLM 调用失败：{exc}")
        except RuntimeError as exc:
            print(f"运行失败：{exc}")


if __name__ == "__main__":
    raise SystemExit(main())
