from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager


class StepTimer:
    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self.clock = time.perf_counter if clock is None else clock
        self.steps: list[tuple[str, float]] = []

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        started_at = self.clock()
        try:
            yield
        finally:
            self.steps.append((name, self.clock() - started_at))

    @property
    def total_seconds(self) -> float:
        return sum(seconds for _, seconds in self.steps)

    def print_summary(self) -> None:
        print("耗时统计：")
        for name, seconds in self.steps:
            print(f"- {name}: {seconds:.3f}s")
        print(f"- 合计: {self.total_seconds:.3f}s")
