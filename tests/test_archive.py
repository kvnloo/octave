import tempfile
import unittest
from pathlib import Path

from octave.archive import Axis, Funnel, FunnelConfig, MapElitesArchive, holdout_seeds, tier_s_passes
from octave.evidence import INCONCLUSIVE, KEEP, REJECT


def sha(c):
    return c * 64


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.a = MapElitesArchive([Axis.numeric("size", [10, 100]), Axis.categorical("kind")])

    def d(self, size, kind="x"):
        return {"size": size, "kind": kind}

    def test_buckets(self):
        ax = Axis.numeric("s", [1, 10])
        self.assertEqual([ax.bucket(v) for v in (0, 1, 9.9, 10, 500)], ["s:0", "s:1", "s:1", "s:2", "s:2"])
        with self.assertRaises(ValueError):
            ax.bucket(float("nan"))
        with self.assertRaises(ValueError):
            Axis.numeric("s", [5, 1])

    def test_first_is_elite_better_replaces_worse_dominated(self):
        self.assertEqual(self.a.insert(sha("1"), 1.0, self.d(5)), "elite")
        self.assertEqual(self.a.insert(sha("2"), 2.0, self.d(6)), "replaced")
        self.assertEqual(self.a.elite(self.d(7))["sha256"], sha("2"))
        self.assertEqual(self.a.insert(sha("3"), 0.5, self.d(6)), "dominated")
        self.assertEqual(self.a.elite(self.d(6))["sha256"], sha("2"))

    def test_close_runner_up_is_a_rival(self):
        self.a.insert(sha("1"), 1.0, self.d(5))
        self.assertEqual(self.a.insert(sha("2"), 0.99, self.d(5)), "rival")
        self.assertEqual([r["sha256"] for r in self.a.rivals(self.d(5))], [sha("2")])
        self.assertEqual(self.a.elite(self.d(5))["sha256"], sha("1"))

    def test_displaced_elite_becomes_rival_and_rivals_are_capped(self):
        a = MapElitesArchive([Axis.categorical("k")], max_rivals=2)
        for i, f in enumerate([1.0, 2.0, 3.0, 4.0, 5.0]):
            a.insert(sha(str(i)), f, {"k": "z"})
        self.assertEqual(len(a.rivals({"k": "z"})), 2)
        self.assertEqual(a.elite({"k": "z"})["fitness"], 5.0)

    def test_cells_are_independent_and_coverage_counts(self):
        self.a.insert(sha("1"), 1.0, self.d(5, "x"))
        self.a.insert(sha("2"), 0.1, self.d(500, "x"))
        self.a.insert(sha("3"), 0.1, self.d(5, "y"))
        self.assertEqual(self.a.coverage(), 3)
        self.assertEqual(self.a.best()["sha256"], sha("1"))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            self.a.insert(sha("1"), float("nan"), self.d(1))
        with self.assertRaises(ValueError):
            self.a.insert(sha("1"), 1.0, {"size": 1})  # missing axis
        with self.assertRaises(ValueError):
            MapElitesArchive([])
        with self.assertRaises(ValueError):
            MapElitesArchive([Axis.categorical("a"), Axis.categorical("a")])

    def test_persistence_roundtrip(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t, "a.json")
            a = MapElitesArchive([Axis.categorical("k")], path=p)
            a.insert(sha("1"), 1.0, {"k": "z"})
            b = MapElitesArchive([Axis.categorical("k")], path=p)
            self.assertEqual(b.elite({"k": "z"})["sha256"], sha("1"))


class FunnelTests(unittest.TestCase):
    def test_holdout_seeds_are_disjoint_deterministic_and_unique(self):
        tune = [0, 1, 2, 3]
        h = holdout_seeds(7, 20, tune)
        self.assertEqual(h, holdout_seeds(7, 20, tune))
        self.assertEqual(len(set(h)), 20)
        self.assertFalse(set(h) & set(tune))
        self.assertNotEqual(h, holdout_seeds(8, 20, tune))
        taken = set(h[:5])
        self.assertFalse(set(holdout_seeds(7, 20, taken)) & taken)
        self.assertFalse(set(holdout_seeds(7, 20, tune, test=1)) & set(h))  # every test gets fresh seeds

    def test_screen_direction_and_margin(self):
        self.assertTrue(tier_s_passes(10.0, 9.0, True, 0.0))
        self.assertFalse(tier_s_passes(10.0, 10.0, True, 0.05))
        self.assertTrue(tier_s_passes(10.0, 9.4, True, 0.05))
        self.assertTrue(tier_s_passes(10.0, 11.0, False, 0.0))
        self.assertFalse(tier_s_passes(10.0, float("nan"), True, 0.0))
        self.assertFalse(tier_s_passes(10.0, float("inf"), False, 0.0))

    def crn(self, base, scale, noise=0.05):
        import random

        def run(seed):
            return base * scale + random.Random(f"s{seed}").gauss(0, noise)
        return run

    def test_certify_keep_reject_inconclusive(self):
        f = Funnel(FunnelConfig(n_blocks=12, master_seed=3, relative=False), lower_is_better=True)
        self.assertEqual(f.certify(self.crn(10, 1.0), self.crn(10, 0.9)).verdict, KEEP)
        self.assertEqual(f.certify(self.crn(10, 1.0), self.crn(10, 1.1)).verdict, REJECT)
        r = f.certify(self.crn(10, 1.0), self.crn(10, 1.0))
        self.assertNotEqual(r.verdict, KEEP)

    def test_certify_never_uses_tuning_seeds(self):
        seen = set()
        f = Funnel(FunnelConfig(n_blocks=8, master_seed=1))
        f.certify(lambda s: seen.add(s) or 1.0, lambda s: seen.add(s) or 0.9, exclude_seeds=[0, 1, 2])
        self.assertFalse(seen & {0, 1, 2})
        self.assertEqual(len(seen), 8)

    def test_fitness_is_higher_better_for_both_directions(self):
        lo = Funnel(FunnelConfig(n_blocks=8, relative=False), True).certify(lambda s: 10.0, lambda s: 9.0)
        hi = Funnel(FunnelConfig(n_blocks=8, relative=False), False).certify(lambda s: 10.0, lambda s: 11.0)
        self.assertAlmostEqual(lo.fitness, -9.0)
        self.assertAlmostEqual(hi.fitness, 11.0)

    def sequential(self, **kw):
        return Funnel(FunnelConfig(rule="sequential", min_effect=0.01, target_effect=0.02, sigma=0.005, **kw))

    def test_sequential_rule_stops_early_and_uses_fresh_seeds(self):
        f = self.sequential(budget=20)
        win = f.certify(self.crn(10, 1.0), self.crn(10, 0.9), test=3)
        self.assertEqual(win.verdict, KEEP)
        self.assertLess(win.decision.n, 20)
        self.assertEqual(f.certify(self.crn(10, 1.0), self.crn(10, 1.0), test=4).verdict, REJECT)
        self.assertFalse(set(win.seeds) & set(f.certify(self.crn(10, 1.0), self.crn(10, 0.9), test=5).seeds))

    def test_sequential_rule_refuses_when_the_error_budget_is_spent(self):
        with self.assertRaisesRegex(ValueError, "error budget"):
            self.sequential(budget=2).certify(lambda s: 1.0, lambda s: 0.5, test=2)
        with self.assertRaises(ValueError):
            Funnel(FunnelConfig(rule="hopeful")).certify(lambda s: 1.0, lambda s: 0.5)

    def test_sequential_rule_never_keeps_on_a_zero_or_broken_champion(self):
        self.assertEqual(self.sequential().certify(lambda s: 0.0, lambda s: 0.0).verdict, REJECT)
        self.assertEqual(self.sequential().certify(lambda s: 1.0, lambda s: float("nan")).verdict, REJECT)

    def test_too_few_blocks_cannot_keep(self):
        f = Funnel(FunnelConfig(n_blocks=3, relative=False))
        self.assertEqual(f.certify(lambda s: 10.0, lambda s: 5.0).verdict, INCONCLUSIVE)


if __name__ == "__main__":
    unittest.main()
