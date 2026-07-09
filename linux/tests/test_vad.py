import unittest
from pathlib import Path

import tests._path  # noqa: F401
from voice_llm.config import AppConfig
from voice_llm.vad import validate_vad_model


class VadTests(unittest.TestCase):
    def test_validate_vad_model_reports_missing_file(self):
        config = AppConfig(vad_model=Path("runtime/test-missing/vad/silero_vad.onnx"))

        with self.assertRaisesRegex(FileNotFoundError, "VAD"):
            validate_vad_model(config)


if __name__ == "__main__":
    unittest.main()
