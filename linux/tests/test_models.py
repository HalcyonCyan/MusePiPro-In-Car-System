import unittest
from pathlib import Path

import tests._path  # noqa: F401
from voice_llm.asr import ChineseAsr
from voice_llm.config import AppConfig
from voice_llm.tts import ChineseTts


class ModelValidationTests(unittest.TestCase):
    def test_asr_reports_missing_model_files(self):
        root = Path("runtime/test-missing/asr")
        config = AppConfig(
            asr_model=root / "missing-model.onnx",
            asr_tokens=root / "missing-tokens.txt",
        )

        with self.assertRaisesRegex(FileNotFoundError, "ASR 模型文件不存在"):
            ChineseAsr(config)

    def test_tts_reports_missing_model_files(self):
        root = Path("runtime/test-missing/tts")
        config = AppConfig(
            tts_model=root / "missing-model.onnx",
            tts_tokens=root / "missing-tokens.txt",
            tts_lexicon=root / "missing-lexicon.txt",
        )

        with self.assertRaisesRegex(FileNotFoundError, "TTS 模型文件不存在"):
            ChineseTts(config)


if __name__ == "__main__":
    unittest.main()
