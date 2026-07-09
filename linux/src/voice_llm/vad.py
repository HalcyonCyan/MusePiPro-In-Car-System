from __future__ import annotations

from voice_llm.config import AppConfig


def validate_vad_model(config: AppConfig) -> None:
    if not config.vad_model.is_file():
        raise FileNotFoundError(f"VAD 模型文件不存在：{config.vad_model}")


def create_vad_detector(config: AppConfig):
    validate_vad_model(config)

    import sherpa_onnx

    silero = sherpa_onnx.SileroVadModelConfig(
        model=str(config.vad_model),
        threshold=config.vad_threshold,
        min_silence_duration=config.vad_min_silence_duration,
        min_speech_duration=config.vad_min_speech_duration,
        max_speech_duration=config.vad_max_speech_duration,
        window_size=512,
    )
    model_config = sherpa_onnx.VadModelConfig(
        silero_vad=silero,
        sample_rate=config.sample_rate,
        num_threads=1,
        provider="cpu",
    )
    return sherpa_onnx.VoiceActivityDetector(
        model_config,
        buffer_size_in_seconds=max(60.0, config.vad_max_speech_duration + 5.0),
    )
