"""Clock-local observation windows and bounded, synchronous throughput probes.

No adapter calls, sleeps, hardware identifiers or statistical admission decisions.
All public durations are seconds. Integer counter values are differenced before
conversion, so a large epoch does not erase a small interval.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from statistics import median
from typing import Callable, Sequence

SAMPLES = 5


class UnresolvedTiming(ValueError):
    """The clock or the bounded workload could not establish a useful scale."""


def stable_median(samples: Sequence[float], window_s: float) -> float | None:
    """Require a full window, adequate signal, and a compact middle three."""
    if len(samples) != SAMPLES or not all(math.isfinite(x) and x >= window_s for x in samples):
        return None
    _, low, mid, high, _ = sorted(samples)
    return mid if high - low <= 0.20 * mid else None


def format_duration(seconds: float) -> str:
    """Presentation only: units do not set the clock resolution or the cadence."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("expected a finite positive duration")
    for scale, unit in ((1., "s"), (1e-3, "ms"), (1e-6, "us"), (1e-9, "ns"), (1e-12, "ps"), (1e-15, "fs")):
        if seconds >= scale:
            return f"{seconds / scale:.3g} {unit}"
    return f"{seconds:.3g} s"


@dataclass(frozen=True)
class BatchTiming:
    operations: int
    samples_s: tuple[float, ...]
    window_s: float
    batch_s: float

    @property
    def per_op_s(self) -> float:
        return self.batch_s / self.operations

    def to_dict(self) -> dict:
        return {**asdict(self), "per_op_s": self.per_op_s, "per_op": format_duration(self.per_op_s),
                "kind": "amortized" if self.operations > 1 else "direct"}


class BatchTimer:
    """Probe the supplied counter, then measure only explicitly repeatable work.

    ``tick_s`` converts one integer counter unit to seconds, not a claim that
    the counter advances by one unit. Use a synchronous, monotonic clock.
    """

    def __init__(self, clock: Callable[[], int] = time.perf_counter_ns, *, tick_s: float = 1e-9):
        if isinstance(tick_s, bool) or not math.isfinite(tick_s) or tick_s <= 0:
            raise ValueError("invalid counter unit")
        self.clock, self.tick_s = clock, tick_s
        reads = [clock() for _ in range(4097)]
        if not all(type(t) is int for t in reads):
            raise UnresolvedTiming("clock must return integer ticks")
        deltas = [b - a for a, b in zip(reads, reads[1:])]
        if min(deltas) < 0:
            raise UnresolvedTiming("clock went backwards")
        positive = [d for d in deltas if d > 0]
        if len(positive) < 3:
            raise UnresolvedTiming("insufficient clock movement")
        self.step_s = min(positive) * tick_s
        self.read_s = median(deltas) * tick_s
        # A heuristic signal floor, not a bound on uncertainty. Do not subtract overhead.
        self.window_s = (100 * max(min(positive), median(deltas))) * tick_s
        if not math.isfinite(self.window_s) or self.window_s <= 0:
            raise UnresolvedTiming("counter scale out of range")
        self._epoch = self._last = reads[-1]

    def _read(self) -> int:
        t = self.clock()
        if type(t) is not int or t < self._last:
            raise UnresolvedTiming("invalid or decreasing clock")
        self._last = t
        return t

    def now(self) -> float:
        return (self._read() - self._epoch) * self.tick_s

    def profile(self) -> dict:
        return {"tick_s": self.tick_s, "step_s": self.step_s, "read_s": self.read_s, "window_s": self.window_s}

    def measure(self, run_batch: Callable[[int], object], *, max_ops: int, start_ops: int = 1,
                sync: Callable[[], object] | None = None) -> BatchTiming:
        """Double the batch up to max_ops per call, never invent sub-tick timestamps.

        Caller owns correctness, warmup and counting. For async work, pass a
        completion fence; pre-drain is excluded and the final fence is timed.
        """
        if type(start_ops) is not int or type(max_ops) is not int or not 1 <= start_ops <= max_ops:
            raise ValueError("need positive integral start_ops <= max_ops")
        n = start_ops
        while True:
            samples = []
            for _ in range(SAMPLES):
                if sync is not None:
                    sync()
                start = self._read()
                run_batch(n)
                if sync is not None:
                    sync()
                elapsed = (self._read() - start) * self.tick_s
                if not math.isfinite(elapsed):
                    raise UnresolvedTiming("elapsed time out of range")
                samples.append(elapsed)
            center = stable_median(samples, self.window_s)
            if center is not None:
                return BatchTiming(n, tuple(samples), self.window_s, center)
            if n == max_ops:
                raise UnresolvedTiming("short or unstable batches at operation cap")
            n = min(2 * n, max_ops)
