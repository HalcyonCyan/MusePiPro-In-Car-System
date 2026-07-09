import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import tests._path  # noqa: F401
from voice_llm.config import AppConfig
from voice_llm.verify import missing_llama_runtime_paths, missing_llm_model_files


class VerifyTests(unittest.TestCase):
    def test_missing_llm_model_files_reports_configured_gguf(self):
        config = AppConfig(llm_gguf_model=Path("runtime/test-missing/model.gguf"))

        self.assertEqual(missing_llm_model_files(config), ["runtime/test-missing/model.gguf"])

    def test_missing_llama_runtime_paths_reports_cli_and_lib_dir(self):
        config = AppConfig(
            llama_cli=Path("runtime/test-missing/llama-cli"),
            llama_lib_dir=Path("runtime/test-missing/lib"),
        )

        self.assertEqual(
            missing_llama_runtime_paths(config),
            ["runtime/test-missing/llama-cli", "runtime/test-missing/lib"],
        )

    def test_missing_llama_runtime_paths_accepts_existing_paths(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cli = root / "llama-cli"
            lib = root / "lib"
            cli.write_text("", encoding="utf-8")
            lib.mkdir()

            self.assertEqual(missing_llama_runtime_paths(AppConfig(llama_cli=cli, llama_lib_dir=lib)), [])


if __name__ == "__main__":
    unittest.main()
