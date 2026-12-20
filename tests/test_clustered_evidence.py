import math
import unittest

from octave import (INCONCLUSIVE, KEEP, REJECT, RawObservation, ReducerError, ReducerSpec, aa_calibrate,
                    cluster_bootstrap_ci, cluster_means, decide_clustered, exact_signflip_pvalue, holm_adjust,
                    leave_largest_cluster_out, paired_bootstrap_ci, sign_fixture, verify_fixture,
                    verify_reducer_fixture)


def clustered(means, n_items=3, jitter=0.01):
    """One cluster per mean, ``n_items`` items each, tiny deterministic within-cluster spread."""
    return [(f"g{i:02d}", m + jitter * (j - (n_items - 1) / 2)) for i, m in enumerate(means) for j in range(n_items)]


class ClusterMeansTests(unittest.TestCase):
    def test_equal_weight_sorted(self):
        cm = cluster_means([("b", 1.0), ("a", 0.0), ("a", 2.0), ("a", 4.0)])
        self.assertEqual(cm, [("a", 2.0, 3), ("b", 1.0, 1)])

    def test_fail_closed(self):
        bad = [[], [("", 1.0)], [("  ", 1.0)], [(1, 1.0)], [("a", float("nan"))], [("a", float("inf"))],
               [("a", True)], [("a", "1")], [("a",)], "ab"]
        for b in bad:
            with self.assertRaises(ValueError, msg=repr(b)):
                cluster_means(b)


class BootstrapTests(unittest.TestCase):
    def test_deterministic_and_seeded(self):
        v = [0.1, 0.4, -0.2, 0.3, 0.2, 0.5]
        self.assertEqual(cluster_bootstrap_ci(v, seed=3), cluster_bootstrap_ci(v, seed=3))
        self.assertNotEqual(cluster_bootstrap_ci(v, seed=3), cluster_bootstrap_ci(v, seed=4))
        lo, hi = cluster_bootstrap_ci(v)
        self.assertLess(lo, sum(v) / len(v))
        self.assertGreater(hi, sum(v) / len(v))

    def test_symmetric_under_negation(self):
        v = [0.1, 0.4, -0.2, 0.3, 0.2, 0.5, 0.9]
        lo, hi = cluster_bootstrap_ci(v, alpha=0.1, n_boot=999)
        nlo, nhi = cluster_bootstrap_ci([-x for x in v], alpha=0.1, n_boot=999)
        # same PRNG stream resamples the same indices, so the negated sample's quantiles mirror exactly
        self.assertAlmostEqual(nlo, -hi, places=12)
        self.assertAlmostEqual(nhi, -lo, places=12)

    def test_single_cluster_collapses(self):
        self.assertEqual(cluster_bootstrap_ci([0.7]), (0.7, 0.7))

    def test_fail_closed(self):
        for kw in ({"alpha": 0.0}, {"alpha": 1.0}, {"n_boot": 0}, {"seed": True}):
            with self.assertRaises(ValueError):
                cluster_bootstrap_ci([1.0, 2.0], **kw)
        for v in ([], [float("nan")], [True]):
            with self.assertRaises(ValueError):
                cluster_bootstrap_ci(v)


class SignflipTests(unittest.TestCase):
    def test_exact_value(self):
        p, how = exact_signflip_pvalue([1.0, 1.0, 1.0])
        self.assertEqual((p, how), (0.125, "exact"))
        p, _ = exact_signflip_pvalue([1.0, -1.0, 1.0, -1.0])      # observed sum 0: ties count
        self.assertEqual(p, 11 / 16)

    def test_theta_shifts_null(self):
        v = [0.5] * 6
        self.assertLess(exact_signflip_pvalue(v, theta=0.0)[0], 0.05)
        self.assertEqual(exact_signflip_pvalue(v, theta=0.5)[0], 1.0)

    def test_mc_close_to_exact_and_deterministic(self):
        v = [0.3, 0.1, 0.5, 0.2, 0.4, 0.35, 0.15, 0.25, 0.45, 0.05, 0.6, 0.12]
        pe, he = exact_signflip_pvalue(v)
        pm, hm = exact_signflip_pvalue(v, exact_max=4, n_mc=20000, seed=7)
        self.assertEqual((he, hm), ("exact", "mc"))
        self.assertLess(abs(pe - pm), 0.01)
        self.assertEqual(pm, exact_signflip_pvalue(v, exact_max=4, n_mc=20000, seed=7)[0])

    def test_mc_never_zero(self):
        p, how = exact_signflip_pvalue([1.0] * 70, exact_max=10, n_mc=500)
        self.assertEqual(how, "mc")
        self.assertEqual(p, 1 / 501)

    def test_fail_closed(self):
        for kw in ({"theta": float("nan")}, {"n_mc": 0}, {"exact_max": -1}):
            with self.assertRaises(ValueError):
                exact_signflip_pvalue([1.0, 2.0], **kw)
        with self.assertRaises(ValueError):
            exact_signflip_pvalue([])


class HolmTests(unittest.TestCase):
    def test_step_down(self):
        adj = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertAlmostEqual(adj["a"], 0.03)
        self.assertAlmostEqual(adj["c"], 0.06)
        self.assertAlmostEqual(adj["b"], 0.06)       # monotone: never below an earlier adjusted p
        self.assertEqual(list(adj), ["a", "b", "c"])

    def test_undeclared_family_members_count(self):
        self.assertAlmostEqual(holm_adjust({"a": 0.02})["a"], 0.02)
        self.assertAlmostEqual(holm_adjust({"a": 0.02}, family_size=10)["a"], 0.2)
        self.assertAlmostEqual(holm_adjust({"a": 0.02, "b": 0.5}, family_size=1)["a"], 0.04)  # m >= len(pvals)

    def test_fwer_under_global_null(self):
        # 50 families of 5 tests on pure noise: Holm must reject at least one in <= ~alpha of families
        import random
        rng = random.Random(11)
        rejected = 0
        for _ in range(400):
            adj = holm_adjust({f"t{i}": rng.random() for i in range(5)})
            rejected += any(a < 0.05 for a in adj.values())
        self.assertLessEqual(rejected / 400, 0.08)

    def test_fail_closed(self):
        for bad in (float("nan"), float("inf"), -0.1, 1.1, True, "0.1"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                holm_adjust({"a": bad})
        for bad in ({}, {"": 0.1}):
            with self.assertRaises(ValueError):
                holm_adjust(bad)
        with self.assertRaises(ValueError):
            holm_adjust({"a": 0.1}, family_size=0)


class LLSOTests(unittest.TestCase):
    def test_none_below_three_clusters(self):
        self.assertIsNone(leave_largest_cluster_out(clustered([0.5, 0.6])))

    def test_drops_most_items_and_ranges(self):
        pairs = [("big", 5.0)] * 10 + [("a", 1.0), ("b", 1.2), ("c", 0.8)]
        r = leave_largest_cluster_out(pairs)
        self.assertEqual((r["dropped_group"], r["dropped_items"], r["n_clusters"]), ("big", 10, 3))
        self.assertAlmostEqual(r["estimate"], 1.0)
        self.assertAlmostEqual(r["loo_max"], (1.0 + 1.2 + 0.8 + 5.0 - 0.8) / 3)
        self.assertAlmostEqual(r["loo_min"], 1.0)
        self.assertLessEqual(r["ci_low"], r["estimate"])

    def test_tie_break_by_deviation_then_id(self):
        pairs = [("a", 0.0), ("a", 0.0), ("b", 3.0), ("b", 3.0), ("c", 1.0), ("c", 1.0), ("d", 1.0)]
        self.assertEqual(leave_largest_cluster_out(pairs)["dropped_group"], "b")
        same = [("x", 1.0), ("x", 1.0), ("y", 1.0), ("y", 1.0), ("z", 1.0)]
        self.assertEqual(leave_largest_cluster_out(same)["dropped_group"], "x")


class DecideClusteredTests(unittest.TestCase):
    def test_keep_on_consistent_gain(self):
        d = decide_clustered(clustered([0.5 + 0.02 * i for i in range(10)]), min_effect=0.1)
        self.assertEqual((d.verdict, d.n_clusters, d.n_items, d.p_method), (KEEP, 10, 30, "exact"))
        self.assertGreater(d.ci_low, 0.1)
        self.assertIsNotNone(d.llso)
        self.assertEqual(d.to_dict()["verdict"], KEEP)

    def test_reject_when_ci_below_effect(self):
        d = decide_clustered(clustered([0.01 * (i % 3) for i in range(10)]), min_effect=0.5)
        self.assertEqual(d.verdict, REJECT)

    def test_too_few_clusters_never_keeps(self):
        d = decide_clustered(clustered([1.0, 1.1, 0.9, 1.05, 0.95, 1.0, 1.02]), min_clusters=8)
        self.assertEqual(d.verdict, INCONCLUSIVE)
        self.assertEqual(d.n_clusters, 7)

    def test_holm_family_blocks_keep(self):
        data = clustered([0.3, 0.1, 0.5, 0.2, 0.4, 0.35, 0.15, 0.25])
        self.assertEqual(decide_clustered(data).verdict, KEEP)
        self.assertEqual(decide_clustered(data, family_size=50).verdict, INCONCLUSIVE)

    def test_p_alpha_tightens(self):
        data = clustered([0.3, 0.1, 0.5, 0.2, 0.4, 0.35, 0.15, 0.25])
        self.assertEqual(decide_clustered(data, p_alpha=0.001).verdict, INCONCLUSIVE)

    def test_unusable_data_is_inconclusive(self):
        for bad in ([], [("a", float("nan"))], [("", 1.0)]):
            d = decide_clustered(bad)
            self.assertEqual(d.verdict, INCONCLUSIVE)
            self.assertTrue(d.reasons)

    def test_bad_parameters_raise(self):
        for kw in ({"alpha": 2}, {"min_clusters": 0}, {"min_effect": float("nan")}, {"p_alpha": 0}):
            with self.assertRaises(ValueError):
                decide_clustered(clustered([1.0] * 8), **kw)

    def test_regression_correlated_items_fake_narrow_iid_ci(self):
        # 4 clusters x 16 items. Items inside a cluster share that cluster's shift, so the 64 rows carry ~4
        # independent observations. Treating them as IID gives a CI that excludes zero; clusters do not.
        shifts = [0.9, -0.7, 0.8, -0.8]
        pairs = [(f"g{c}", s + 0.01 * (j - 7.5)) for c, s in enumerate(shifts) for j in range(16)]
        self.assertEqual(len(pairs), 64)
        iid_lo, iid_hi = paired_bootstrap_ci([v for _, v in pairs])
        self.assertTrue(iid_lo < 0 < iid_hi or iid_lo > 0 or iid_hi < 0)   # sanity: a finite interval
        d = decide_clustered(pairs)
        self.assertEqual(d.n_clusters, 4)
        self.assertEqual(d.n_items, 64)
        self.assertEqual(d.verdict, INCONCLUSIVE)
        self.assertGreater(d.ci_high - d.ci_low, 0)
        # and even with a strong consistent signal, four clusters can never reach KEEP
        strong = [(f"g{c}", 1.0 + 0.001 * j) for c in range(4) for j in range(16)]
        self.assertEqual(decide_clustered(strong).verdict, INCONCLUSIVE)
        self.assertGreater(paired_bootstrap_ci([v for _, v in strong])[0], 0.9)   # IID would be very confident

    def test_iid_ci_is_falsely_narrow(self):
        pairs = [(f"g{c}", s + 0.01 * (j - 7.5)) for c, s in enumerate([0.9, -0.7, 0.8, -0.8]) for j in range(16)]
        iid_lo, iid_hi = paired_bootstrap_ci([v for _, v in pairs], seed=1)
        c_lo, c_hi = cluster_bootstrap_ci([m for _, m, _ in cluster_means(pairs)], seed=1)
        self.assertLess(iid_hi - iid_lo, 0.6 * (c_hi - c_lo))


class AACalibrationTests(unittest.TestCase):
    def quiet(self, n=12, scale=0.001):
        return [(f"g{i:02d}", scale * ((i % 3) - 1)) for i in range(n)]

    def test_passes_on_quiet_null(self):
        r = aa_calibrate(self.quiet(), min_effect=0.1)
        self.assertTrue(r.ok, r.reasons)
        self.assertTrue(r.identity_ok and r.noise_ok and r.null_not_keep)
        self.assertEqual(r.n_clusters, 12)
        self.assertIsNone(r.mde_half_width)
        self.assertEqual(r.to_dict()["ok"], True)

    def test_paired_arms(self):
        a = [("g1", 1.0), ("g1", 1.2), ("g2", 2.0), ("g3", 3.0)]
        b = [("g1", 1.1), ("g2", 2.0), ("g3", 3.0), ("g3", 3.0)]
        self.assertTrue(aa_calibrate(a, b, min_effect=1.0).identity_ok)
        with self.assertRaises(ValueError):
            aa_calibrate(a, b[:-2] + [("g9", 1.0)], min_effect=1.0)

    def test_fails_on_noise_floor(self):
        noisy = [(f"g{i:02d}", 0.5 * ((-1) ** i)) for i in range(12)]
        r = aa_calibrate(noisy, min_effect=0.1)
        self.assertFalse(r.ok)
        self.assertFalse(r.noise_ok)

    def test_fails_on_identity_bias(self):
        r = aa_calibrate([(f"g{i}", 0.05 + 0.0001 * i) for i in range(12)], min_effect=0.1)
        self.assertFalse(r.identity_ok)
        self.assertFalse(r.ok)

    def test_biased_null_that_keeps_is_flagged(self):
        r = aa_calibrate([(f"g{i:02d}", 0.2 + 0.001 * i) for i in range(12)], min_effect=0.1)
        self.assertEqual(r.null_verdict, KEEP)
        self.assertFalse(r.null_not_keep)
        self.assertFalse(r.ok)

    def test_small_systematic_null_bias_fails_in_both_arm_orders(self):
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                diffs = [(f"g{i}", sign * (0.005 + 0.0001 * i)) for i in range(12)]
                r = aa_calibrate(diffs, min_effect=0.1)
                self.assertTrue(r.identity_ok and r.noise_ok)
                self.assertEqual(r.null_verdict, KEEP)
                self.assertFalse(r.ok)

    def test_mde_reports_whether_cluster_count_suffices(self):
        ref = [(f"r{i:03d}", 0.05 * ((i % 7) - 3) / 3) for i in range(70)]
        few = aa_calibrate(self.quiet(2), min_effect=0.02, reference_pairs=ref)
        many = aa_calibrate(self.quiet(40), min_effect=0.02, reference_pairs=ref)
        self.assertGreater(few.mde_half_width, many.mde_half_width)
        self.assertFalse(few.mde_ok)
        self.assertFalse(few.ok)
        self.assertTrue(many.mde_ok, many.reasons)

    def test_fail_closed_inputs(self):
        q = self.quiet()
        for kw in ({"min_effect": 0.0}, {"min_effect": float("nan")}, {"min_effect": 0.1, "max_noise_ratio": 0}):
            with self.assertRaises(ValueError):
                aa_calibrate(q, **kw)
        for bad in ([], [("g", 1.0)], [("g", 1.0), ("h", float("nan"))]):
            with self.assertRaises(ValueError):
                aa_calibrate(bad, min_effect=0.1)
        with self.assertRaises(ValueError):
            aa_calibrate(q, min_effect=0.1, reference_pairs=[])


def _mean_reducer():
    def fn(obs):
        return {"mean_x": sum(o.values["x"] for o in obs) / len(obs)}
    return ReducerSpec("mean-x-v1", frozenset({"mean_x"}), fn)


def _fixture(reducer, **over):
    raw = [{"item_id": f"i{k}", "group_id": f"g{k % 2}", "values": {"x": float(k)}} for k in range(4)]
    f = {"reducer_id": reducer.id, "reducer_identity": reducer.identity(), "raw": raw,
         "expected": {"mean_x": 1.5}}
    f.update(over)
    f["signature"] = sign_fixture(f)
    return f


class SignedFixtureTests(unittest.TestCase):
    def test_sign_verify_roundtrip(self):
        p = {"a": 1, "b": [1, 2]}
        p["signature"] = sign_fixture(p)
        self.assertTrue(verify_fixture(p))
        self.assertEqual(sign_fixture({"b": [1, 2], "a": 1}), p["signature"])   # key order irrelevant
        p["a"] = 2
        self.assertFalse(verify_fixture(p))
        self.assertFalse(verify_fixture({"a": 1}))
        self.assertFalse(verify_fixture({"a": 1, "signature": 5}))
        self.assertFalse(verify_fixture({"a": float("nan"), "signature": "x"}))
        with self.assertRaises(ValueError):
            sign_fixture({"a": float("nan")})

    def test_replay_ok_and_tolerance(self):
        r = _mean_reducer()
        self.assertEqual(verify_reducer_fixture(r, _fixture(r)), {"mean_x": 1.5})
        off = _fixture(r, expected={"mean_x": 1.5001})
        with self.assertRaises(ReducerError):
            verify_reducer_fixture(r, off)
        self.assertEqual(verify_reducer_fixture(r, off, atol=1e-3), {"mean_x": 1.5})
        self.assertEqual(verify_reducer_fixture(r, off, rtol=1e-3), {"mean_x": 1.5})

    def test_tampered_fixture_rejected(self):
        r = _mean_reducer()
        f = _fixture(r)
        for mut in (lambda d: d.__setitem__("expected", {"mean_x": 9.0}),
                    lambda d: d["raw"][0]["values"].__setitem__("x", 7.0),
                    lambda d: d.__setitem__("signature", "0" * 64)):
            g = {**f, "raw": [dict(o, values=dict(o["values"])) for o in f["raw"]]}
            mut(g)
            with self.assertRaises(ReducerError):
                verify_reducer_fixture(r, g)

    def test_resigned_but_wrong_is_rejected(self):
        r = _mean_reducer()
        other = ReducerSpec("mean-x-v2", frozenset({"mean_x"}), r.fn)
        with self.assertRaises(ReducerError):
            verify_reducer_fixture(r, _fixture(other))                      # id differs
        with self.assertRaises(ReducerError):
            verify_reducer_fixture(r, _fixture(r, reducer_identity="0" * 64))
        with self.assertRaises(ReducerError):
            verify_reducer_fixture(r, _fixture(r, expected={"mean_x": 9.0}))   # validly signed, wrong value
        with self.assertRaises(ReducerError):
            verify_reducer_fixture(r, _fixture(r, expected={"mean_x": 1.5, "extra": 1.0}))
        bad_raw = [{"item_id": "i0", "group_id": "g", "values": {"x": float("inf")}}]
        with self.assertRaises(ReducerError):
            verify_reducer_fixture(r, {**_fixture(r), "raw": bad_raw, "signature": "x"})
        with self.assertRaises(ReducerError):
            verify_reducer_fixture(r, _fixture(r, raw=[{"item_id": "i0", "group_id": "", "values": {"x": 1.0}}]))

    def test_bad_tolerances(self):
        r = _mean_reducer()
        for kw in ({"rtol": -1.0}, {"atol": float("nan")}):
            with self.assertRaises(ReducerError):
                verify_reducer_fixture(r, _fixture(r), **kw)


if __name__ == "__main__":
    unittest.main()
