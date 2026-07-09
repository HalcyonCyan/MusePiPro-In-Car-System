import io
import unittest
from contextlib import redirect_stdout

import tests._path  # noqa: F401
from voice_llm.timing import StepTimer


class FakeClock:
    def __init__(self, values):
        self.values = list(values)

    def __call__(self):
        return self.values.pop(0)


class TimingTests(unittest.TestCase):
    def test_step_timer_records_named_stage_durations(self):
        timer = StepTimer(clock=FakeClock([1.0, 1.2, 2.0, 2.5]))

        with timer.measure("ASR"):
            pass
        with timer.measure("LLM"):
            pass

        self.assertEqual([name for name, _ in timer.steps], ["ASR", "LLM"])
        self.assertAlmostEqual(timer.steps[0][1], 0.2)
        self.assertAlmostEqual(timer.steps[1][1], 0.5)
        self.assertAlmostEqual(timer.total_seconds, 0.7)

    def test_print_summary_reports_each_stage_and_total(self):
        timer = StepTimer(clock=FakeClock([0.0, 0.1234]))
        with timer.measure("录音"):
            pass

        output = io.StringIO()
        with redirect_stdout(output):
            timer.print_summary()

        text = output.getvalue()
        self.assertIn("耗时统计", text)
        self.assertIn("录音: 0.123s", text)
        self.assertIn("合计: 0.123s", text)


if __name__ == "__main__":
    unittest.main()
