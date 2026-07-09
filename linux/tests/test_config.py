import unittest
from pathlib import Path

import tests._path  # noqa: F401
from voice_llm.config import AppConfig, build_arg_parser, config_from_args


class ConfigTests(unittest.TestCase):
    def test_defaults_match_local_mvp(self):
        parser = build_arg_parser()
        config = config_from_args(parser.parse_args([]))

        self.assertEqual(config.llama_cli, Path("/home/srtp/spacemit-llama.cpp.riscv64.0.0.4/bin/llama-cli"))
        self.assertEqual(config.llama_lib_dir, Path("/home/srtp/spacemit-llama.cpp.riscv64.0.0.4/lib"))
        self.assertEqual(config.llama_threads, 4)
        self.assertEqual(config.llama_ctx_size, 1024)
        self.assertEqual(config.llm_max_tokens, 96)
        self.assertEqual(config.llm_temperature, 0.3)
        self.assertEqual(config.llm_gguf_model, Path("/home/srtp/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"))
        self.assertEqual(config.sample_rate, 16000)
        self.assertEqual(config.asr_model, Path("models/asr/model.onnx"))
        self.assertEqual(config.tts_model, Path("models/tts/model.onnx"))
        self.assertEqual(config.vad_model, Path("models/vad/silero_vad.onnx"))
        self.assertEqual(config.record_mode, "vad")
        self.assertEqual(config.vad_threshold, 0.5)
        self.assertEqual(config.vad_min_silence_duration, 0.5)
        self.assertEqual(config.vad_min_speech_duration, 0.25)
        self.assertEqual(config.vad_max_speech_duration, 20.0)

    def test_cli_overrides_model_paths_and_voice(self):
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--asr-model",
                "custom/asr.onnx",
                "--asr-tokens",
                "custom/tokens.txt",
                "--tts-model",
                "custom/tts.onnx",
                "--tts-tokens",
                "custom/tts-tokens.txt",
                "--tts-lexicon",
                "custom/lexicon.txt",
                "--tts-speaker",
                "2",
                "--vad-model",
                "custom/silero_vad.onnx",
                "--record-mode",
                "manual",
                "--vad-threshold",
                "0.3",
                "--llama-cli",
                "/custom/llama-cli",
                "--llama-lib-dir",
                "/custom/lib",
                "--llama-threads",
                "2",
                "--llama-ctx-size",
                "512",
                "--llm-max-tokens",
                "64",
                "--llm-temperature",
                "0.1",
                "--llm-gguf-model",
                "models/llm/test.gguf",
            ]
        )

        config = config_from_args(args)

        self.assertEqual(config.asr_model, Path("custom/asr.onnx"))
        self.assertEqual(config.asr_tokens, Path("custom/tokens.txt"))
        self.assertEqual(config.tts_model, Path("custom/tts.onnx"))
        self.assertEqual(config.tts_tokens, Path("custom/tts-tokens.txt"))
        self.assertEqual(config.tts_lexicon, Path("custom/lexicon.txt"))
        self.assertEqual(config.tts_speaker, 2)
        self.assertEqual(config.vad_model, Path("custom/silero_vad.onnx"))
        self.assertEqual(config.record_mode, "manual")
        self.assertEqual(config.vad_threshold, 0.3)
        self.assertEqual(config.llama_cli, Path("/custom/llama-cli"))
        self.assertEqual(config.llama_lib_dir, Path("/custom/lib"))
        self.assertEqual(config.llama_threads, 2)
        self.assertEqual(config.llama_ctx_size, 512)
        self.assertEqual(config.llm_max_tokens, 64)
        self.assertEqual(config.llm_temperature, 0.1)
        self.assertEqual(config.llm_gguf_model, Path("models/llm/test.gguf"))

    def test_runtime_paths_are_created_under_runtime_directory(self):
        config = AppConfig(runtime_dir=Path("runtime-test"))

        self.assertEqual(config.input_wav, Path("runtime-test/input.wav"))
        self.assertEqual(config.reply_wav, Path("runtime-test/reply.wav"))


if __name__ == "__main__":
    unittest.main()
