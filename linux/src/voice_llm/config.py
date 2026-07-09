from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


DEFAULT_SYSTEM_PROMPT = (
    "你是时空智驾车机，一个运行在迭代时空上的中文智能车机助手。"
    "回答不超过三句，优先 60 字以内，简洁自然。"
    "普通问题直接自然语言回答即可。"
)


@dataclass(frozen=True)
class AppConfig:
    llama_cli: Path = Path("/home/srtp/spacemit-llama.cpp.riscv64.0.0.4/bin/llama-cli")
    llama_lib_dir: Path = Path("/home/srtp/spacemit-llama.cpp.riscv64.0.0.4/lib")
    llama_server_url: str = "http://127.0.0.1:9090"
    llama_threads: int = 8
    llama_ctx_size: int = 256
    llm_max_tokens: int = 48
    llm_temperature: float = 0.1
    llm_gguf_model: Path = Path("/home/srtp/models/qwen2_5_0_5b_skydrive_v2_q4_0.gguf")
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    sample_rate: int = 16000
    record_sample_rate: int = 16000
    asr_model: Path = Path("models/asr/model.onnx")
    asr_tokens: Path = Path("models/asr/tokens.txt")
    tts_model: Path = Path("models/tts_fast/vits-icefall-zh-aishell3/model.onnx")
    tts_tokens: Path = Path("models/tts_fast/vits-icefall-zh-aishell3/tokens.txt")
    tts_lexicon: Path = Path("models/tts_fast/vits-icefall-zh-aishell3/lexicon.txt")
    tts_data_dir: Path | None = None
    tts_speaker: int = 0
    vad_model: Path = Path("models/vad/silero_vad.onnx")
    vad_threshold: float = 0.5
    vad_min_silence_duration: float = 0.5
    vad_min_speech_duration: float = 0.25
    vad_max_speech_duration: float = 20.0
    vad_start_timeout: float = 10.0
    record_mode: str = "vad"
    continuous: bool = False
    play_audio: bool = True
    audio_input_device: str | None = None
    audio_output_device: str | None = "plughw:CARD=Device_1,DEV=0"
    vehicle_enabled: bool = True
    vehicle_ws_url: str = "ws://127.0.0.1:8080"
    runtime_dir: Path = Path("runtime")

    @property
    def input_wav(self) -> Path:
        return self.runtime_dir / "input.wav"

    @property
    def reply_wav(self) -> Path:
        return self.runtime_dir / "reply.wav"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="中文车机语音助手 MVP")
    parser.add_argument("--llama-cli", type=Path, default=AppConfig.llama_cli)
    parser.add_argument("--llama-lib-dir", type=Path, default=AppConfig.llama_lib_dir)
    parser.add_argument("--llama-server-url", default=AppConfig.llama_server_url)
    parser.add_argument("--llama-threads", type=int, default=AppConfig.llama_threads)
    parser.add_argument("--llama-ctx-size", type=int, default=AppConfig.llama_ctx_size)
    parser.add_argument("--llm-max-tokens", type=int, default=AppConfig.llm_max_tokens)
    parser.add_argument("--llm-temperature", type=float, default=AppConfig.llm_temperature)
    parser.add_argument("--llm-gguf-model", type=Path, default=AppConfig.llm_gguf_model)
    parser.add_argument("--sample-rate", type=int, default=AppConfig.sample_rate)
    parser.add_argument("--record-sample-rate", type=int, default=AppConfig.record_sample_rate)
    parser.add_argument("--asr-model", type=Path, default=AppConfig.asr_model)
    parser.add_argument("--asr-tokens", type=Path, default=AppConfig.asr_tokens)
    parser.add_argument("--tts-model", type=Path, default=AppConfig.tts_model)
    parser.add_argument("--tts-tokens", type=Path, default=AppConfig.tts_tokens)
    parser.add_argument("--tts-lexicon", type=Path, default=AppConfig.tts_lexicon)
    parser.add_argument("--tts-data-dir", type=Path, default=None)
    parser.add_argument("--tts-speaker", type=int, default=AppConfig.tts_speaker)
    parser.add_argument("--vad-model", type=Path, default=AppConfig.vad_model)
    parser.add_argument("--vad-threshold", type=float, default=AppConfig.vad_threshold)
    parser.add_argument("--vad-min-silence-duration", type=float, default=AppConfig.vad_min_silence_duration)
    parser.add_argument("--vad-min-speech-duration", type=float, default=AppConfig.vad_min_speech_duration)
    parser.add_argument("--vad-max-speech-duration", type=float, default=AppConfig.vad_max_speech_duration)
    parser.add_argument("--vad-start-timeout", type=float, default=AppConfig.vad_start_timeout)
    parser.add_argument("--record-mode", choices=("vad", "manual"), default=AppConfig.record_mode)
    parser.add_argument("--continuous", action="store_true", default=AppConfig.continuous)
    parser.add_argument("--no-play", action="store_false", dest="play_audio")
    parser.set_defaults(play_audio=AppConfig.play_audio)
    parser.add_argument("--audio-input-device", default=AppConfig.audio_input_device)
    parser.add_argument("--audio-output-device", default=AppConfig.audio_output_device)
    parser.add_argument("--vehicle-ws-url", default=AppConfig.vehicle_ws_url)
    parser.add_argument("--no-vehicle", action="store_false", dest="vehicle_enabled")
    parser.set_defaults(vehicle_enabled=AppConfig.vehicle_enabled)
    parser.add_argument("--runtime-dir", type=Path, default=AppConfig.runtime_dir)
    return parser


def config_from_args(args: argparse.Namespace) -> AppConfig:
    return AppConfig(
        llama_cli=args.llama_cli,
        llama_lib_dir=args.llama_lib_dir,
        llama_server_url=args.llama_server_url,
        llama_threads=args.llama_threads,
        llama_ctx_size=args.llama_ctx_size,
        llm_max_tokens=args.llm_max_tokens,
        llm_temperature=args.llm_temperature,
        llm_gguf_model=args.llm_gguf_model,
        sample_rate=args.sample_rate,
        record_sample_rate=args.record_sample_rate,
        asr_model=args.asr_model,
        asr_tokens=args.asr_tokens,
        tts_model=args.tts_model,
        tts_tokens=args.tts_tokens,
        tts_lexicon=args.tts_lexicon,
        tts_data_dir=args.tts_data_dir,
        tts_speaker=args.tts_speaker,
        vad_model=args.vad_model,
        vad_threshold=args.vad_threshold,
        vad_min_silence_duration=args.vad_min_silence_duration,
        vad_min_speech_duration=args.vad_min_speech_duration,
        vad_max_speech_duration=args.vad_max_speech_duration,
        vad_start_timeout=args.vad_start_timeout,
        record_mode=args.record_mode,
        continuous=args.continuous,
        play_audio=args.play_audio,
        audio_input_device=args.audio_input_device,
        audio_output_device=args.audio_output_device,
        vehicle_enabled=args.vehicle_enabled,
        vehicle_ws_url=args.vehicle_ws_url,
        runtime_dir=args.runtime_dir,
    )
