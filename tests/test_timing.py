"""Counter, batch and runtime adaptation contracts; never assert host speed."""
import json
import math
import tempfile
import unittest
from typing import cast
from unittest.mock import patch

from octave import (DEFAULT_LADDER, BatchTimer, InMemoryTargetAdapter, Ladder, OctaveEngine,
                    Scheduler, TargetAdapter, UnresolvedTiming, format_duration)


class Counter:
    def __init__(self, step=1):
        self.t, self.step = 2**60, step

    def __call__(self):
        self.t += self.step
        return self.t

    def advance(self, ticks):
        self.t += ticks


class TestTiming(unittest.TestCase):
    def test_integer_clock_and_subtick_throughput(self):
        clock = Counter(100)
        timer = BatchTimer(clock, tick_s=1e-12)
        sched = Scheduler(timer=timer)
        result = sched.measure("O0_NANO", clock.advance, max_ops=20000)
        self.assertEqual(result.operations, 16384)
        self.assertEqual(result.batch_s, (100 + result.operations) * timer.tick_s)
        self.assertLess(result.per_op_s, timer.step_s)
        self.assertEqual(result.to_dict()["kind"], "amortized")
        self.assertEqual(result.to_dict()["per_op"], "1.01 ps")
        self.assertEqual(sched.ladder.get("O0_NANO").period_s, result.batch_s)
        self.assertEqual(format_duration(5e-15), "5 fs")
        self.assertEqual(format_duration(1e-6), "1 us")
        self.assertEqual(format_duration(1e-9), "1 ns")

    def test_direct_completion_fence(self):
        clock = Counter()
        calls = []

        def fence():
            calls.append("sync")
            clock.advance(500)

        t = BatchTimer(clock).measure(calls.append, max_ops=1, sync=fence)
        self.assertEqual(calls, ["sync", 1, "sync"] * 5)
        self.assertEqual(t.batch_s, 501 * 1e-9)
        self.assertEqual(t.to_dict()["kind"], "direct")

    def test_bad_clocks(self):
        for bad in (Counter(0), Counter(-1), lambda: True, lambda: math.nan):
            with self.assertRaises(UnresolvedTiming):
                BatchTimer(bad)  # type: ignore[arg-type]  # deliberately invalid clock
        for unit in (0, -1, math.inf, math.nan, True):
            with self.assertRaises(ValueError):
                BatchTimer(Counter(), tick_s=unit)
        c = Counter()
        t = BatchTimer(c)
        c.step = -1
        with self.assertRaises(UnresolvedTiming):
            t.measure(c.advance, max_ops=1)

    def test_unresolved_short_or_unstable_at_cap(self):
        calls = []
        c = Counter()
        t = BatchTimer(c)
        with self.assertRaises(UnresolvedTiming):
            t.measure(calls.append, start_ops=2, max_ops=7)
        self.assertEqual(calls, [2]*5 + [4]*5 + [7]*5)
        noisy = iter([200, 900, 200, 900, 200])
        with self.assertRaises(UnresolvedTiming):
            t.measure(lambda n: c.advance(next(noisy)), max_ops=1)
        for cap in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                t.measure(calls.append, max_ops=cap)  # type: ignore[arg-type]  # invalid counts

    def test_cadence_tracks_counter_and_work_not_ids(self):
        for ticks in (1, 1000):
            c = Counter(ticks)
            s = Scheduler(timer=BatchTimer(c))
            self.assertEqual(s.ladder.get("O0_NANO").period_s, (100*ticks)*1e-9)
            role = "O1_MICRO"
            s.begin_cycle(role)
            s.record(role, False)
            s.charge(role, 0.01)
            for _ in range(5):
                s.observe(role, ticks*1e-6)
            self.assertEqual(s.ladder.get(role).period_s, ticks*1e-6)
            self.assertNotIn(role, [o.name for o in s.due()])
            c.advance(1000*ticks)
            self.assertIn(role, [o.name for o in s.due()])
            self.assertEqual(s.stats(role)["spent_s"], 0.01)
            self.assertEqual(s.misses(role), 1)
            self.assertEqual(s.ladder.get(role).budget_s, DEFAULT_LADDER.get(role).budget_s)
            s.observe(role, 0)
            self.assertEqual(s.timing()["bands"][role]["source"], "last_stable")
            for _ in range(5):
                s.observe(role, 2*ticks*1e-6)
            self.assertEqual(s.ladder.get(role).period_s, 2*ticks*1e-6)
            json.dumps(s.timing(), allow_nan=False)

    def test_reversed_work_cannot_reorder_roles(self):
        s = Scheduler(timer=BatchTimer(Counter()))
        for _ in range(5):
            s.observe("O2_MESO", 1e-5)
        self.assertLess(s.ladder.get("O1_MICRO").period_s, 1e-5)
        for _ in range(5):
            s.observe("O1_MICRO", 0.1)
        for o in s.ladder:
            self.assertEqual(s.ladder.octave_for(o.period_s), o)
        self.assertEqual(s.timing()["bands"]["O2_MESO"]["median_s"], 1e-5)
        self.assertEqual(s.ladder.get("O2_MESO").period_s, 0.2)
        for bad in (-1, True, math.inf, math.nan, 1e308):
            with self.assertRaises(ValueError):
                s.observe("O1_MICRO", bad)

    def test_explicit_policy_and_probe_failure(self):
        with patch("octave.timescales.BatchTimer", side_effect=UnresolvedTiming):
            for s in (Scheduler(DEFAULT_LADDER), Scheduler(clock=lambda: 0), Scheduler(Ladder.logarithmic(3))):
                self.assertEqual(s.timing()["mode"], "pinned")
            cold = Scheduler()
            self.assertEqual(cold.timing()["mode"], "unresolved")
            self.assertIs(cold.ladder, DEFAULT_LADDER)
            with self.assertRaises(UnresolvedTiming):
                cold.measure("O0_NANO", self.fail, max_ops=1)
        with self.assertRaises(ValueError):
            Scheduler(DEFAULT_LADDER, timer=BatchTimer(Counter()))

    def test_interval_precision_and_pinned_charge_clock(self):
        c = Counter()
        sched = Scheduler(timer=BatchTimer(c, tick_s=1e-15))
        c.advance(2**64)
        elapsed = sched.start_interval()
        c.advance(4)
        self.assertAlmostEqual(elapsed(), 5e-15, delta=math.ulp(5e-15))
        pinned = Scheduler(clock=lambda: 0.)
        with patch("octave.timescales.time.monotonic_ns", side_effect=[100, 5100]):
            elapsed = pinned.start_interval()
            self.assertEqual(elapsed(), 5000 * 1e-9)

    def test_engine_uses_existing_evaluations(self):
        c = Counter()

        class Target(InMemoryTargetAdapter):
            def eval_tier_s(self, artifact):
                c.advance(1000)
                return super().eval_tier_s(artifact)

            def eval_tier_b(self, artifact, seed):
                c.advance(2000)
                return super().eval_tier_b(artifact, seed)

        def run(sched):
            adapter = Target(noise=0, own_noise=0)
            with tempfile.TemporaryDirectory() as d, OctaveEngine(cast(TargetAdapter, adapter), d, scheduler=sched) as e:
                e.start(adapter.encode([0]))
                results = [e.step(adapter.encode([i/2])).verdict for i in range(1, 6)]
                self.assertIs(e.ladder, sched.ladder)
                return results, adapter.calls, e.status()["timescales"]

        with patch("octave.timescales.BatchTimer", return_value=BatchTimer(c)):
            adaptive = run(Scheduler())
        pinned = run(Scheduler(DEFAULT_LADDER))
        self.assertEqual(adaptive[:2], pinned[:2])
        self.assertGreater(adaptive[1], 0)
        bands = adaptive[2]["bands"]
        self.assertEqual(bands["O1_MICRO"]["source"], "measured")
        self.assertEqual(bands["O2_MESO"]["source"], "measured")
        self.assertEqual(bands["O4_META"]["source"], "policy")
