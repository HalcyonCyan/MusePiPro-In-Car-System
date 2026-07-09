from __future__ import annotations

from pathlib import Path

import numpy as np

from voice_llm.config import AppConfig


class ChineseAsr:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._require_file(config.asr_model, "ASR 模型文件不存在")
        self._require_file(config.asr_tokens, "ASR tokens 文件不存在")

        import sherpa_onnx

        self.recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
            paraformer=str(config.asr_model),
            tokens=str(config.asr_tokens),
            num_threads=2,
            sample_rate=config.sample_rate,
            feature_dim=80,
        )

    def transcribe(self, wav_path: Path) -> str:
        self._require_file(wav_path, "录音文件不存在")

        import soundfile as sf

        samples, sample_rate = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if sample_rate != self.config.sample_rate:
            raise ValueError(f"录音采样率应为 {self.config.sample_rate} Hz，实际为 {sample_rate} Hz")

        if samples.ndim > 1:
            samples = samples.mean(axis=1)

        stream = self.recognizer.create_stream()
        stream.accept_waveform(sample_rate, np.asarray(samples, dtype=np.float32))
        self.recognizer.decode_stream(stream)
        return stream.result.text.strip()

    @staticmethod
    def _require_file(path: Path, message: str) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"{message}：{path}")
