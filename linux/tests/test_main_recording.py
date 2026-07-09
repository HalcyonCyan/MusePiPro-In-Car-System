import unittest
from pathlib import Path
from contextlib import redirect_stdout
import io

import tests._path  # noqa: F401
import voice_llm.main as main_module
from voice_llm.config import AppConfig


class FakeAsr:
    def transcribe(self, wav_path):
        self.wav_path = wav_path
        return "hello"


class FakeLlm:
    def chat(self, text):
        self.text = text
        return "reply"


class FakeTts:
    def synthesize_to_file(self, text, wav_path):
        self.text = text
        self.wav_path = wav_path
        return wav_path


class RecordingRoutingTests(unittest.TestCase):
    def setUp(self):
        self.original_manual = main_module.record_until_enter
        self.original_vad = getattr(main_module, "record_with_vad", None)
        self.original_play = main_module.play_wav

    def tearDown(self):
        main_module.record_until_enter = self.original_manual
        if self.original_vad is not None:
            main_module.record_with_vad = self.original_vad
        main_module.play_wav = self.original_play

    def test_vad_mode_uses_vad_recorder(self):
        calls = []

        def fake_vad(wav_path, config):
            calls.append(("vad", wav_path, config.record_mode))
            return wav_path

        def fake_manual(wav_path, sample_rate):
            calls.append(("manual", wav_path, sample_rate))
            return wav_path

        main_module.record_with_vad = fake_vad
        main_module.record_until_enter = fake_manual
        main_module.play_wav = lambda wav_path: None

        config = AppConfig(record_mode="vad", runtime_dir=Path("runtime/test"))
        with redirect_stdout(io.StringIO()):
            main_module.run_once(FakeAsr(), FakeLlm(), FakeTts(), config)

        self.assertEqual(calls, [("vad", Path("runtime/test/input.wav"), "vad")])

    def test_manual_mode_uses_enter_recorder(self):
        calls = []

        def fake_vad(wav_path, config):
            calls.append(("vad", wav_path, config.record_mode))
            return wav_path

        def fake_manual(wav_path, sample_rate):
            calls.append(("manual", wav_path, sample_rate))
            return wav_path

        main_module.record_with_vad = fake_vad
        main_module.record_until_enter = fake_manual
        main_module.play_wav = lambda wav_path: None

        config = AppConfig(record_mode="manual", runtime_dir=Path("runtime/test"))
        with redirect_stdout(io.StringIO()):
            main_module.run_once(FakeAsr(), FakeLlm(), FakeTts(), config)

        self.assertEqual(calls, [("manual", Path("runtime/test/input.wav"), 16000)])

    def test_run_once_prints_timing_summary(self):
        main_module.record_with_vad = lambda wav_path, config: wav_path
        main_module.play_wav = lambda wav_path: None

        class FakeTimer:
            def __init__(self):
                self.names = []
                self.printed = False

            def measure(self, name):
                self.names.append(name)
                return self

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def print_summary(self):
                self.printed = True

        timer = FakeTimer()
        config = AppConfig(record_mode="vad", runtime_dir=Path("runtime/test"))

        with redirect_stdout(io.StringIO()):
            main_module.run_once(FakeAsr(), FakeLlm(), FakeTts(), config, timer=timer)

        self.assertEqual(timer.names, ["录音", "ASR", "LLM", "TTS", "播放"])
        self.assertTrue(timer.printed)


if __name__ == "__main__":
    unittest.main()
