import unittest

import tests._path  # noqa: F401
from voice_llm.bench import BenchmarkResult, benchmark_client


class FakeClock:
    def __init__(self, values):
        self.values = list(values)

    def __call__(self):
        return self.values.pop(0)


class FakeClient:
    def chat(self, prompt):
        self.prompt = prompt
        return "好的，已收到。"


class FakeStreamClient:
    def stream_chat(self, prompt):
        self.prompt = prompt
        yield "好的"
        yield "，已收到。"


class BenchTests(unittest.TestCase):
    def test_benchmark_result_includes_required_metrics(self):
        result = benchmark_client(
            backend="llama-cli",
            model="qwen-test",
            client=FakeClient(),
            prompt="打开空调",
            clock=FakeClock([1.0, 3.0]),
        )

        self.assertIsInstance(result, BenchmarkResult)
        self.assertEqual(result.backend, "llama-cli")
        self.assertEqual(result.model, "qwen-test")
        self.assertEqual(result.total_seconds, 2.0)
        self.assertEqual(result.first_token_seconds, 2.0)
        self.assertGreater(result.tokens_per_second, 0)
        self.assertGreater(result.reply_chars, 0)

    def test_benchmark_measures_first_token_from_stream(self):
        result = benchmark_client(
            backend="llama-cli",
            model="qwen-test",
            client=FakeStreamClient(),
            prompt="打开空调",
            clock=FakeClock([1.0, 1.25, 2.0]),
        )

        self.assertEqual(result.reply, "好的，已收到。")
        self.assertEqual(result.first_token_seconds, 0.25)
        self.assertEqual(result.total_seconds, 1.0)


if __name__ == "__main__":
    unittest.main()
