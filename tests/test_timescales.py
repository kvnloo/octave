import unittest

from octave.timescales import DEFAULT_LADDER, Ladder, Octave, Scheduler, octave_names


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class LadderTests(unittest.TestCase):
    def test_default_names_and_order(self):
        self.assertEqual(list(octave_names()), ["O0_NANO", "O1_MICRO", "O2_MESO", "O3_MACRO", "O4_META"])
        self.assertEqual([o.index for o in DEFAULT_LADDER], [0, 1, 2, 3, 4])

    def test_octave_for_picks_the_band(self):
        self.assertEqual(DEFAULT_LADDER.octave_for(1e-8).name, "O0_NANO")
        self.assertEqual(DEFAULT_LADDER.octave_for(5.0).name, "O1_MICRO")
        self.assertEqual(DEFAULT_LADDER.octave_for(600.0).name, "O2_MESO")
        self.assertEqual(DEFAULT_LADDER.octave_for(1e9).name, "O4_META")

    def test_custom_logarithmic_ladder(self):
        lad = Ladder.logarithmic(4, start_s=0.01, ratio=100.0, prefix="L")
        self.assertEqual([o.name for o in lad], ["L0", "L1", "L2", "L3"])
        self.assertAlmostEqual(lad.get("L1").min_s / lad.get("L0").min_s, 100.0)
        self.assertEqual(lad.slower("L3"), None)
        self.assertEqual(lad.faster("L0"), None)
        self.assertEqual(lad.slower("L0").name, "L1")

    def test_bad_ladders_rejected(self):
        with self.assertRaises(ValueError):
            Ladder.logarithmic(0)
        with self.assertRaises(ValueError):
            Ladder.logarithmic(3, ratio=1.0)
        with self.assertRaises(ValueError):
            Octave("x", 0, 2.0, 1.0, 1.0, 1.0)
        with self.assertRaises(KeyError):
            DEFAULT_LADDER.get("nope")


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.s = Scheduler(DEFAULT_LADDER, clock=self.clock)

    def test_cadence_slowest_first(self):
        self.assertEqual(self.s.due()[0].name, "O4_META")
        for o in DEFAULT_LADDER:
            self.s.begin_cycle(o.name)
        self.assertEqual(self.s.due(), [])
        self.clock.t += 2.0  # past O1 (1s) and O0 (1e-7s) periods only
        self.assertEqual([o.name for o in self.s.due()], ["O1_MICRO", "O0_NANO"])

    def test_budget_exhaustion_is_reported(self):
        self.s.begin_cycle("O1_MICRO")
        self.assertTrue(self.s.charge("O1_MICRO", 4.0))
        self.assertAlmostEqual(self.s.budget_left("O1_MICRO"), 6.0)
        self.assertFalse(self.s.charge("O1_MICRO", 7.0))
        self.assertEqual(self.s.budget_left("O1_MICRO"), 0.0)
        self.assertEqual(self.s.events[-1].kind, "over_budget")
        with self.assertRaises(ValueError):
            self.s.charge("O1_MICRO", -1.0)

    def test_escalates_after_stall_and_win_resets(self):
        n = DEFAULT_LADDER.get("O1_MICRO").stall_after
        for _ in range(n - 1):
            self.assertIsNone(self.s.record("O1_MICRO", False))
        self.assertEqual(self.s.misses("O1_MICRO"), n - 1)
        self.assertIsNone(self.s.record("O1_MICRO", True))
        self.assertEqual(self.s.misses("O1_MICRO"), 0)
        for _ in range(n - 1):
            self.s.record("O1_MICRO", False)
        up = self.s.record("O1_MICRO", False)
        self.assertEqual(up.name, "O2_MESO")
        self.assertEqual(self.s.misses("O1_MICRO"), 0)
        self.assertEqual(self.s.events[-1].kind, "escalate")

    def test_top_octave_cannot_escalate(self):
        n = DEFAULT_LADDER.get("O4_META").stall_after
        res = [self.s.record("O4_META", False) for _ in range(n)]
        self.assertTrue(all(r is None for r in res))

    def test_write_back_flows_down_only(self):
        sha = "a" * 64
        wb = self.s.write_back("O3_MACRO", "O1_MICRO", sha, "champion_baseline", "r1")
        self.assertEqual(self.s.pending_write_backs("O1_MICRO"), [wb])
        self.s.ack(wb)
        self.assertEqual(self.s.pending_write_backs("O1_MICRO"), [])
        with self.assertRaises(ValueError):
            self.s.write_back("O1_MICRO", "O3_MACRO", sha, "x")  # upward
        with self.assertRaises(ValueError):
            self.s.write_back("O2_MESO", "O2_MESO", sha, "x")    # same octave
        with self.assertRaises(ValueError):
            self.s.write_back("O2_MESO", "O1_MICRO", "nothex", "x")


if __name__ == "__main__":
    unittest.main()
