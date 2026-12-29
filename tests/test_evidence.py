import random
import sqlite3
import tempfile
import unittest
from pathlib import Path

from octave.evidence import (INCONCLUSIVE, KEEP, REJECT, DecisionTSV, EvidenceLedger, LedgerConflict, abba_schedule,
                             decide, decide_sequential, interleaved_run, paired_bootstrap_ci, paired_diffs, permutation_pvalue,
                             sign_test_pvalue)

H = "a" * 64
H2 = "b" * 64


class SequentialTests(unittest.TestCase):
    KW = dict(alpha=0.01, min_effect=0.01, target_effect=0.02, sigma=0.01, n_boot=50)

    def verdicts(self, mean, trials, seed):
        rng = random.Random(seed)
        return [decide_sequential(lambda: rng.gauss(mean, 0.01), **self.KW).verdict for _ in range(trials)]

    def test_false_keeps_stay_under_alpha_and_real_gains_are_kept(self):
        self.assertLessEqual(self.verdicts(0.01, 400, 1).count(KEEP), 8)   # exactly at the bar: 1% allowed, 2% ceiling
        self.assertEqual(self.verdicts(0.0, 300, 2).count(KEEP), 0)
        self.assertGreater(self.verdicts(0.03, 100, 3).count(KEEP), 95)

    def test_unclear_and_broken_evidence_is_never_kept(self):
        flip = iter(range(10 ** 6))
        d = decide_sequential(lambda: 0.05 if next(flip) % 2 else -0.05, **self.KW, max_pairs=10)
        self.assertEqual((d.verdict, d.n), (INCONCLUSIVE, 10))
        self.assertEqual(decide_sequential(lambda: float("inf"), **self.KW).verdict, REJECT)

    def test_bad_settings_are_refused(self):
        for bad in ({"alpha": 0}, {"target_effect": 0.01}, {"sigma": -1}, {"sigma": float("nan")}, {"max_pairs": 0}):
            with self.assertRaises(ValueError):
                decide_sequential(lambda: 1.0, **{**self.KW, **bad})


class InterleavingTests(unittest.TestCase):
    def test_schedules(self):
        self.assertEqual([a for _, a in abba_schedule(2, "ABBA")], list("ABBAABBA"))
        self.assertEqual([a for _, a in abba_schedule(2, "ABAB")], list("ABABABAB"))
        with self.assertRaises(ValueError):
            abba_schedule(2, "AABB")
        with self.assertRaises(ValueError):
            abba_schedule(0)

    def test_call_order_and_common_seed_per_block(self):
        calls = []
        interleaved_run(lambda s: calls.append(("A", s)) or 1.0, lambda s: calls.append(("B", s)) or 1.0, [10, 20])
        self.assertEqual([c[0] for c in calls], list("ABBAABBA"))
        self.assertEqual([c[1] for c in calls], [10] * 4 + [20] * 4)

    def test_linear_drift_cancels_under_abba(self):
        t = {"n": 0}

        def timed(base):
            def run(seed):
                t["n"] += 1
                return base + 0.5 * t["n"]  # strong linear drift
            return run
        obs = interleaved_run(timed(10.0), timed(10.0), list(range(12)), "ABBA")  # identical arms
        diffs = paired_diffs(obs)
        self.assertLess(abs(sum(diffs) / len(diffs)), 1e-9)
        # sequential A-then-B on the same drifting clock would show a large fake gap
        t["n"] = 0
        seq_a = [timed(10.0)(s) for s in range(12)]
        seq_b = [timed(10.0)(s) for s in range(12)]
        self.assertGreater(abs(sum(seq_a) / 12 - sum(seq_b) / 12), 5.0)

    def test_paired_diffs_direction_and_relative(self):
        obs = interleaved_run(lambda s: 10.0, lambda s: 8.0, [1, 2, 3])
        self.assertEqual(set(paired_diffs(obs, lower_is_better=True)), {2.0})
        self.assertEqual(set(paired_diffs(obs, lower_is_better=False)), {-2.0})
        self.assertEqual(set(round(d, 9) for d in paired_diffs(obs, True, relative=True)), {0.2})


class StatsTests(unittest.TestCase):
    def test_bootstrap_is_deterministic_and_brackets_mean(self):
        d = [0.1, 0.2, 0.15, 0.3, 0.05, 0.12, 0.22, 0.18]
        a = paired_bootstrap_ci(d, seed=3)
        self.assertEqual(a, paired_bootstrap_ci(d, seed=3))
        mean = sum(d) / len(d)
        self.assertLess(a[0], mean)
        self.assertGreater(a[1], mean)
        self.assertGreater(a[0], 0)

    def test_bootstrap_rejects_bad_input(self):
        for bad in ([], [float("nan")], [1.0, float("inf")]):
            with self.assertRaises(ValueError):
                paired_bootstrap_ci(bad)
        with self.assertRaises(ValueError):
            paired_bootstrap_ci([1.0], alpha=1.5)

    def test_sign_test_exact(self):
        self.assertAlmostEqual(sign_test_pvalue([1.0] * 10), 0.5 ** 10)
        self.assertAlmostEqual(sign_test_pvalue([1.0, -1.0] * 5), 0.623046875, places=6)
        self.assertEqual(sign_test_pvalue([0.0, 0.0]), 1.0)  # all ties: no evidence
        self.assertAlmostEqual(sign_test_pvalue([-1.0] * 10, "less"), 0.5 ** 10)

    def test_permutation_pvalue(self):
        self.assertLess(permutation_pvalue([1.0] * 12, n_mc=4000, seed=1), 0.01)
        self.assertGreater(permutation_pvalue([1.0, -1.0] * 6, n_mc=4000, seed=1), 0.3)


class GateTests(unittest.TestCase):
    def rng_diffs(self, mu, sd, n=24, seed=7):
        r = random.Random(seed)
        return [r.gauss(mu, sd) for _ in range(n)]

    def test_clear_win_is_keep(self):
        d = decide(self.rng_diffs(0.1, 0.02))
        self.assertEqual(d.verdict, KEEP)
        self.assertGreater(d.ci_low, 0)

    def test_regression_is_reject(self):
        d = decide(self.rng_diffs(-0.1, 0.02))
        self.assertEqual(d.verdict, REJECT)

    def test_noisy_is_inconclusive_never_keep(self):
        d = decide(self.rng_diffs(0.01, 0.2, n=12))
        self.assertEqual(d.verdict, INCONCLUSIVE)

    def test_too_few_pairs_fail_closed(self):
        d = decide([0.5, 0.6, 0.7])
        self.assertEqual(d.verdict, INCONCLUSIVE)
        self.assertIn("min_pairs", d.reasons[0])

    def test_empty_and_nonfinite_fail_closed(self):
        self.assertEqual(decide([]).verdict, INCONCLUSIVE)
        self.assertEqual(decide([0.1] * 10 + [float("nan")]).verdict, INCONCLUSIVE)

    def test_min_effect_must_be_cleared(self):
        d = decide([0.01] * 12 + [0.012] * 12, min_effect=0.05)
        self.assertNotEqual(d.verdict, KEEP)

    def test_all_ties_not_keep(self):
        self.assertNotEqual(decide([0.0] * 20).verdict, KEEP)

    def test_95_percent_ci_is_two_sided(self):
        d = [0.2, 0.0, 0.4, 0.1, 0.3, -0.1, 0.5, 0.2, 0.25, 0.15]
        lo95, hi95 = paired_bootstrap_ci(d, alpha=0.05, seed=1)
        lo50, hi50 = paired_bootstrap_ci(d, alpha=0.5, seed=1)
        self.assertLessEqual(lo95, lo50)
        self.assertGreaterEqual(hi95, hi50)


class LedgerTests(unittest.TestCase):
    def row(self, **kw):
        base = dict(candidate_sha256=H, baseline_sha256=H2, octave="O2_MESO", split="tier_b", seed=1,
                    metric="m", verdict=KEEP, receipt={"x": 1}, ci_low=0.1, ci_high=0.3)
        base.update(kw)
        return base

    def test_record_is_idempotent_and_conflicts_loudly(self):
        led = EvidenceLedger()
        self.addCleanup(led.close)
        a = led.record(**self.row())
        self.assertEqual(a, led.record(**self.row()))
        self.assertEqual(led.count(), 1)
        with self.assertRaises(LedgerConflict):
            led.record(**self.row(receipt={"x": 2}))
        self.assertTrue(led.has_keep(H))
        self.assertTrue(led.has_keep(H, H2))
        self.assertFalse(led.has_keep(H, "c" * 64))
        self.assertEqual(led.verdict_counts(), {KEEP: 1})

    def test_rows_are_immutable(self):
        led = EvidenceLedger()
        self.addCleanup(led.close)
        led.record(**self.row())
        with self.assertRaises(sqlite3.DatabaseError):
            led.conn.execute("UPDATE evidence SET verdict='REJECT'")
        with self.assertRaises(sqlite3.DatabaseError):
            led.conn.execute("DELETE FROM evidence")
        self.assertEqual(led.rows()[0]["verdict"], KEEP)

    def test_validation(self):
        led = EvidenceLedger()
        self.addCleanup(led.close)
        with self.assertRaises(ValueError):
            led.record(**self.row(verdict="MAYBE"))
        with self.assertRaises(ValueError):
            led.record(**self.row(candidate_sha256="short"))
        with self.assertRaises(ValueError):
            led.record(**self.row(receipt={"x": float("nan")}))

    def test_persistent_wal_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "e.db")
            led = EvidenceLedger(p)
            led.record(**self.row())
            mode = led.conn.execute("PRAGMA journal_mode").fetchone()[0]
            led.close()
            self.assertEqual(mode.lower(), "wal")
            with EvidenceLedger(p) as again:
                self.assertEqual(again.count(), 1)


class TSVTests(unittest.TestCase):
    def test_append_only_with_header(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "decision.tsv")
            t = DecisionTSV(p)
            t.append(candidate_sha256=H, verdict=KEEP, reason="a\tb\nc")
            DecisionTSV(p).append(candidate_sha256=H2, verdict=REJECT)  # reopen: no second header
            lines = p.read_text().splitlines()
            self.assertEqual(len(lines), 3)
            self.assertTrue(lines[0].startswith("ts\tcandidate_sha256"))
            self.assertEqual(len(lines[1].split("\t")), len(lines[0].split("\t")))
            self.assertEqual(len(t.rows()), 2)
            with self.assertRaises(ValueError):
                t.append(bogus=1)


if __name__ == "__main__":
    unittest.main()
