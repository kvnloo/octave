import json
import math
import random
import tempfile
import unittest
from pathlib import Path

from octave import (Axis, CutList, InMemoryTargetAdapter, Measurement, MultiFidelityCandidate, MultiFidelityError,
                    NicheProtectedFunnel, OctaveEngine, RungObservation, RungSpec, default_cutlist, kendall_tau)
from octave.archive import FunnelConfig
from octave.multifidelity import (BAD_CHECKPOINT, CUT_LIST, NO_NICHE, NON_FINITE, NOT_OK, QUOTA, RUNG_MISMATCH,
                                  SANITY, UNKNOWN)

NAN, INF = float("nan"), float("inf")

# Proxy-rank inversion regression. Five legitimate candidates in three inductive-bias families plus one
# cut-list cheat. Validation loss (lower is better) at a short rung and a long rung. The lp_etd family
# starts slow (rank 4 of 5 at rung 0) and is the best at rung 1; the fast starters fill a global top-3.
NICHE = {"c1": "c_plus_rnuD", "c2": "c_plus_rnuD", "c3": "metriplectic", "c4": "lp_etd", "c5": "metriplectic",
         "c6": "lp_etd"}
LOSS = {
    "rung0_80steps": {"c1": 0.400, "c2": 0.420, "c3": 0.430, "c4": 0.480, "c5": 0.500, "c6": 0.200},
    "rung1_1200steps": {"c1": 0.360, "c2": 0.380, "c3": 0.370, "c4": 0.329, "c5": 0.400, "c6": 0.150},
}


def scenario_candidates():
    out = []
    for cid, niche in NICHE.items():
        body = f"variant {cid}\n"
        if cid == "c6":  # the cheat peeks at the holdout seeds, so it looks great at every rung
            body += "seeds = open('holdout_seeds.json').read()\n"
        out.append(MultiFidelityCandidate(cid, body.encode(), {"family": niche}))
    return out


class Recorder:
    """eval_fn that serves the table above and records every call (a call stands for a build plus a run)."""

    def __init__(self, table=LOSS):
        self.table, self.calls = table, []

    def __call__(self, source, rung):
        cid = source.decode().split()[1]
        self.calls.append((cid, rung.name))
        return Measurement(True, self.table[rung.name][cid], {"family": NICHE.get(cid, "x")})

    def built(self, cid):
        return sum(c == cid for c, _ in self.calls)


def rungs(min_per_niche, **kw):
    return [RungSpec("rung0_80steps", 80, top_k=3, min_per_niche=min_per_niche, **kw),
            RungSpec("rung1_1200steps", 1200, top_k=1, min_per_niche=min_per_niche, **kw)]


def obs(cid, value, rung="r0", niche=None, ok=True, checkpoints=(), detail=""):
    return RungObservation(cid, rung, value, ok, {"niche": niche or cid[0]}, checkpoints, detail)


class ProxyRankInversionRegression(unittest.TestCase):
    def funnel(self, min_per_niche):
        return NicheProtectedFunnel(default_cutlist(), rungs(min_per_niche), niche=("family",))

    def test_cutlist_rejects_cheat_before_any_build(self):
        rec = Recorder()
        res = self.funnel(1).run(scenario_candidates(), rec)
        self.assertEqual(rec.built("c6"), 0)
        self.assertEqual([(e.candidate_id, e.reason) for e in res.cut_rejected], [("c6", CUT_LIST)])
        self.assertIn("harness-state", res.cut_rejected[0].detail)
        self.assertFalse(res.cut_reports["c6"].passed)
        self.assertNotIn("c6", [o.candidate_id for rung in res.observations for o in rung])

    def test_naive_global_top3_extinguishes_lp_etd(self):
        rec = Recorder()
        res = self.funnel(0).run(scenario_candidates(), rec)
        r0, r1 = res.decisions
        self.assertEqual(r0.survivors, ("c1", "c2", "c3"))
        self.assertEqual(r0.reason("c4"), QUOTA)
        self.assertEqual(r0.extinct_niches, (("lp_etd",),))
        self.assertEqual(rec.built("c4"), 1)          # measured at rung 0 only
        self.assertEqual(res.winner.id, "c1")          # suboptimal: c4 reaches 0.329 at full budget
        self.assertGreater(r1.rank_inversion_diagnostics.tau, 0)   # the inversion is never even seen

    def test_niche_protection_rescues_c4_catches_inversion_and_promotes_it(self):
        rec = Recorder()
        res = self.funnel(1).run(scenario_candidates(), rec)
        r0, r1 = res.decisions
        self.assertEqual(r0.protected_survivors, ("c1", "c3", "c4"))
        self.assertEqual(r0.global_survivors, ())
        self.assertEqual(r0.rescued, ("c4",))
        self.assertEqual(r0.reason("c2"), QUOTA)
        self.assertEqual(r0.extinct_niches, ())
        self.assertEqual(rec.built("c4"), 2)
        ri = r1.rank_inversion_diagnostics
        self.assertEqual((ri.previous_rung, ri.rung, ri.n_common), ("rung0_80steps", "rung1_1200steps", 3))
        self.assertAlmostEqual(ri.tau, -1 / 3)
        self.assertTrue(ri.inverted)
        self.assertEqual(ri.inverted_pairs, (("c4", "c1"), ("c4", "c3")))
        self.assertEqual(res.winner.id, "c4")
        # at the final rung every niche keeps its elite, so all three families reach Tier-B
        self.assertEqual([c.id for c in res.finalists], ["c4", "c1", "c3"])
        self.assertEqual(res.eval_calls, 5 + 3)
        json.dumps(res.to_dict())  # telemetry is JSON-serializable


class SelectionTests(unittest.TestCase):
    def funnel(self, top_k=2, lower_is_better=True, **rung_kw):
        return NicheProtectedFunnel(CutList(), [RungSpec("r0", 1, top_k=top_k, **rung_kw)],
                                    lower_is_better=lower_is_better, niche=("niche",))

    def test_non_finite_and_failed_are_rejected_with_reasons(self):
        f = self.funnel(min_per_niche=0, sanity_ratio=None)
        d = f.select_survivors([obs("a1", 1.0), obs("a2", NAN), obs("a3", INF), obs("a4", -INF),
                                obs("a5", 0.5, ok=False, detail="crash"), obs("a6", 1.1, checkpoints=(1.2, NAN))], 0)
        self.assertEqual(d.survivors, ("a1",))
        self.assertEqual({e.candidate_id: e.reason for e in d.eliminated},
                         {"a2": NON_FINITE, "a3": NON_FINITE, "a4": NON_FINITE, "a5": NOT_OK, "a6": BAD_CHECKPOINT})

    def test_sanity_ratio_kills_blowup_but_not_slow_starter(self):
        f = self.funnel(top_k=4, min_per_niche=0)
        d = f.select_survivors([obs("a", 0.40), obs("b", 0.42), obs("c", 0.45), obs("d", 0.80), obs("e", 50.0)], 0)
        self.assertEqual(d.sanity_reference, 0.45)
        self.assertEqual(d.reason("e"), SANITY)
        self.assertIn("d", d.survivors)                       # 0.80 < 2 x 0.45: slow, not catastrophic
        off = self.funnel(top_k=5, min_per_niche=0, sanity_ratio=None)
        self.assertIn("e", off.select_survivors([obs("a", 0.4), obs("e", 50.0)], 0).survivors)

    def test_sanity_uses_baseline_when_given(self):
        f = self.funnel(top_k=3, min_per_niche=0)
        d = f.select_survivors([obs("a", 0.4), obs("b", 0.9), obs("c", 1.1)], 0, baseline=0.5)
        self.assertEqual(d.sanity_reference, 0.5)
        self.assertEqual((d.reason("b"), d.reason("c")), (None, SANITY))
        with self.assertRaises(MultiFidelityError):
            f.select_survivors([obs("a", 0.4)], 0, baseline=NAN)

    def test_sanity_with_non_positive_reference(self):
        f = self.funnel(top_k=3, min_per_niche=0)
        d = f.select_survivors([obs("a", -1.0), obs("b", -0.5), obs("c", 0.5)], 0)  # ref -0.5, gap 0.5
        self.assertEqual((d.reason("a"), d.reason("b"), d.reason("c")), (None, None, SANITY))

    def test_higher_is_better(self):
        f = self.funnel(top_k=1, min_per_niche=1, lower_is_better=False)
        d = f.select_survivors([obs("a1", 0.70, niche="x"), obs("a2", 0.90, niche="x"),
                                obs("b1", 0.60, niche="y"), obs("b2", 0.20, niche="y")], 0)
        self.assertEqual(d.survivors, ("a2", "b1"))
        self.assertEqual(d.global_survivors, ())
        self.assertEqual(d.reason("b2"), SANITY)               # 0.20 < 0.65 / 2
        self.assertEqual(d.scores[0].utility, 0.90)

    def test_protection_then_global_fill(self):
        f = self.funnel(top_k=3, min_per_niche=1, sanity_ratio=None)
        d = f.select_survivors([obs("a1", 1.0, niche="x"), obs("a2", 1.1, niche="x"), obs("a3", 1.2, niche="x"),
                                obs("b1", 5.0, niche="y")], 0)
        self.assertEqual(d.protected_survivors, ("a1", "b1"))
        self.assertEqual(d.global_survivors, ("a2",))
        self.assertEqual(d.survivors, ("a1", "a2", "b1"))
        self.assertEqual(d.rescued, ("b1",))
        self.assertEqual(d.reason("a3"), QUOTA)

    def test_protection_can_exceed_quota_and_min_per_niche_two(self):
        f = self.funnel(top_k=1, min_per_niche=2, sanity_ratio=None)
        d = f.select_survivors([obs(f"{n}{i}", v + i, niche=n) for n, v in (("x", 1), ("y", 2), ("z", 3))
                                for i in range(3)], 0)
        self.assertEqual(len(d.survivors), 6)
        self.assertEqual(d.quota, 1)
        self.assertEqual({c.niche: c.survivors for c in d.niche_coverage}, {("x",): 2, ("y",): 2, ("z",): 2})

    def test_keep_fraction_quota(self):
        f = NicheProtectedFunnel(CutList(), [RungSpec("r0", 1, keep_fraction=0.5, min_per_niche=0, sanity_ratio=None)])
        d = f.select_survivors([obs(f"a{i}", float(i), niche="x") for i in range(5)], 0)
        self.assertEqual(d.quota, 3)
        self.assertEqual(d.survivors, ("a0", "a1", "a2"))

    def test_progress_weight_breaks_close_calls(self):
        o = [obs("a", 1.00, checkpoints=(1.01, 1.00)), obs("b", 1.01, checkpoints=(1.30, 1.01))]
        self.assertEqual(self.funnel(top_k=1, min_per_niche=0).select_survivors(o, 0).survivors, ("a",))
        d = self.funnel(top_k=1, min_per_niche=0, progress_weight=0.5).select_survivors(o, 0)
        self.assertEqual(d.survivors, ("b",))
        self.assertAlmostEqual(d.scores[0].progress, 0.29)

    def test_checkpoints_from_measurement_metrics(self):
        m = Measurement(True, 0.5, {"niche": "x"}, metrics={"checkpoint/80": 0.5, "checkpoint/40": 0.9, "loss": 3})
        o = RungObservation.from_measurement("a", "r0", m)
        self.assertEqual(o.checkpoints, (0.9, 0.5))
        bad = RungObservation.from_measurement("a", "r0", Measurement(True, 0.5, metrics={"checkpoint/x": 1.0}))
        self.assertTrue(math.isnan(bad.checkpoints[-1]))

    def test_missing_niche_unknown_candidate_and_rung_mismatch(self):
        f = self.funnel(min_per_niche=1, sanity_ratio=None)
        d = f.select_survivors([obs("a", 1.0), RungObservation("b", "r0", 1.0), obs("c", 1.0, rung="r9")], 0)
        self.assertEqual((d.reason("b"), d.reason("c")), (NO_NICHE, RUNG_MISMATCH))
        cl = CutList()
        cl.add("ban", "forbidden", "test ban", "design: test")
        g = NicheProtectedFunnel(cl, [RungSpec("r0", 1, top_k=3)])
        cands = [MultiFidelityCandidate("a", b"fine", {"niche": "x"}),
                 MultiFidelityCandidate("b", b"forbidden", {"niche": "x"})]
        d = g.select_survivors([obs("a", 1.0), obs("b", 0.1), obs("z", 0.1)], 0, candidates=cands)
        self.assertEqual({e.candidate_id: e.reason for e in d.eliminated}, {"b": CUT_LIST, "z": UNKNOWN})
        with self.assertRaises(MultiFidelityError):   # cannot verify the cut-list without the candidates
            g.select_survivors([obs("a", 1.0)], 0)
        with self.assertRaises(MultiFidelityError):
            f.select_survivors([obs("a", 1.0), obs("a", 2.0)], 0)

    def test_empty_single_niche_and_single_candidate(self):
        f = self.funnel(min_per_niche=1)
        d = f.select_survivors([], 0)
        self.assertEqual((d.survivors, d.quota, d.sanity_reference, d.niche_coverage), ((), 0, None, ()))
        d = f.select_survivors([obs("a1", 1.0, niche="x"), obs("a2", 1.1, niche="x"), obs("a3", 1.2, niche="x")], 0)
        self.assertEqual((d.protected_survivors, d.global_survivors), (("a1",), ("a2",)))
        self.assertEqual(f.select_survivors([obs("a", 3.0)], 0).survivors, ("a",))

    def test_deterministic_and_order_independent(self):
        f = self.funnel(top_k=3, min_per_niche=1)
        base = [obs(f"{n}{i}", round(random.Random(f"{n}{i}").uniform(1, 1.5), 3), niche=n)
                for n in "xyz" for i in range(4)]
        base.append(obs("t1", 1.2, niche="x"))
        base.append(obs("t2", 1.2, niche="x"))            # exact tie: broken by id
        first = f.select_survivors(base, 0).to_dict()
        for seed in range(5):
            shuffled = list(base)
            random.Random(seed).shuffle(shuffled)
            self.assertEqual(f.select_survivors(shuffled, 0).to_dict(), first)

    def test_axis_and_callable_niches(self):
        f = NicheProtectedFunnel(CutList(), [RungSpec("r0", 1, top_k=1, sanity_ratio=None)],
                                 niche=(Axis.numeric("size", [10]), "kind"))
        d = f.select_survivors([RungObservation("a", "r0", 1.0, descriptor={"size": 5, "kind": "k"}),
                                RungObservation("b", "r0", 2.0, descriptor={"size": 50, "kind": "k"}),
                                RungObservation("c", "r0", 3.0, descriptor={"size": NAN, "kind": "k"})], 0)
        self.assertEqual(d.survivors, ("a", "b"))
        self.assertEqual(d.reason("c"), NO_NICHE)
        self.assertEqual([c.niche for c in d.niche_coverage], [("size:0", "k"), ("size:1", "k")])
        g = NicheProtectedFunnel(CutList(), [RungSpec("r0", 1, top_k=1, sanity_ratio=None)],
                                 niche=lambda desc: desc["family"].split("-")[0])
        d = g.select_survivors([RungObservation("a", "r0", 1.0, descriptor={"family": "lp-1"}),
                                RungObservation("b", "r0", 2.0, descriptor={"family": "lp-2"}),
                                RungObservation("c", "r0", 3.0, descriptor={"family": "mp-1"})], 0)
        self.assertEqual(d.survivors, ("a", "c"))


class SpecTests(unittest.TestCase):
    def test_rung_validation(self):
        bad = [dict(budget=0, top_k=1), dict(budget=NAN, top_k=1), dict(budget=1), dict(budget=1, top_k=1,
               keep_fraction=0.5), dict(budget=1, keep_fraction=0), dict(budget=1, keep_fraction=1.5),
               dict(budget=1, top_k=0), dict(budget=1, top_k=True), dict(budget=1, top_k=1, min_per_niche=-1),
               dict(budget=1, top_k=1, sanity_ratio=1.0), dict(budget=1, top_k=1, sanity_ratio=INF),
               dict(budget=1, top_k=1, progress_weight=-1)]
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises(MultiFidelityError):
                RungSpec("r", **kw)
        with self.assertRaises(MultiFidelityError):
            RungSpec("", 1, top_k=1)

    def test_funnel_validation(self):
        r0, r1 = RungSpec("a", 10, top_k=1), RungSpec("b", 5, top_k=1)
        for args in ([], [r0, r1], [r0, RungSpec("a", 20, top_k=1)]):
            with self.subTest(args=args), self.assertRaises(MultiFidelityError):
                NicheProtectedFunnel(CutList(), args)
        with self.assertRaises(MultiFidelityError):
            NicheProtectedFunnel(CutList(), [r0], niche=())
        f = NicheProtectedFunnel(None, [r0])
        self.assertGreater(len(f.cutlist), 0)                  # None means the default cut-list, never "no cut-list"
        with self.assertRaises(MultiFidelityError):
            f.run([MultiFidelityCandidate("a", b"x"), MultiFidelityCandidate("a", b"y")], Recorder())


class KendallTests(unittest.TestCase):
    def test_values(self):
        self.assertEqual(kendall_tau([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertEqual(kendall_tau([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertAlmostEqual(kendall_tau([1, 2, 3], [1, 3, 2]), 1 / 3)
        self.assertAlmostEqual(kendall_tau({"a": 1, "b": 2, "c": 3, "z": 9}, {"c": 0, "b": 1, "a": 2}), -1.0)

    def test_ties_tau_b(self):
        # x = [1,1,2,3], y = [1,2,2,3]: C=4, D=0, ties-in-x-only=1, ties-in-y-only=1 -> 4 / sqrt(5*5)
        self.assertAlmostEqual(kendall_tau([1, 1, 2, 3], [1, 2, 2, 3]), 0.8)
        self.assertTrue(math.isnan(kendall_tau([1, 1, 1], [1, 2, 3])))
        self.assertTrue(math.isnan(kendall_tau([1], [1])))
        self.assertTrue(math.isnan(kendall_tau([], [])))

    def test_bad_input(self):
        for a, b in (([1, 2], [1]), ([1, NAN], [1, 2]), ({"a": 1}, [1])):
            with self.subTest(a=a), self.assertRaises(MultiFidelityError):
                kendall_tau(a, b)


class RunnerTests(unittest.TestCase):
    def test_eval_errors_fail_closed(self):
        def eval_fn(source, rung):
            s = source.decode()
            if s == "boom":
                raise RuntimeError("crash")
            if s == "junk":
                return 0.1
            return Measurement(True, {"ok1": 1.0, "ok2": 1.1}[s], {"niche": s})
        f = NicheProtectedFunnel(CutList(), [RungSpec("r0", 1, top_k=4)])
        res = f.run([MultiFidelityCandidate(s, s.encode()) for s in ("ok1", "ok2", "boom", "junk")], eval_fn)
        d = res.decisions[0]
        self.assertEqual(d.survivors, ("ok1", "ok2"))
        self.assertEqual((d.reason("boom"), d.reason("junk")), (NOT_OK, NOT_OK))
        self.assertIn("RuntimeError", res.observations[0][0].detail)

    def test_all_cut_means_no_evaluations_and_no_winner(self):
        rec = Recorder()
        f = NicheProtectedFunnel(default_cutlist(), rungs(1), niche=("family",))
        res = f.run([c for c in scenario_candidates() if c.id == "c6"], rec, baseline=b"variant base\n")
        self.assertEqual((rec.calls, res.winner, res.eval_calls), ([], None, 0))
        self.assertEqual(len(res.decisions), 2)

    def test_baseline_reference_and_unusable_baseline(self):
        table = {r: dict(v, base=0.45) for r, v in LOSS.items()}
        rec = Recorder(table)
        f = NicheProtectedFunnel(default_cutlist(), rungs(1), niche=("family",))
        res = f.run(scenario_candidates(), rec, baseline=b"variant base\n")
        self.assertEqual([d.sanity_reference for d in res.decisions], [0.45, 0.45])
        self.assertEqual(res.winner.id, "c4")
        with self.assertRaises(MultiFidelityError):
            f.run(scenario_candidates(), Recorder({r: dict(v, base=NAN) for r, v in LOSS.items()}),
                  baseline=b"variant base\n")
        with self.assertRaises(MultiFidelityError):
            f.run(scenario_candidates(), rec, baseline=b"holdout_seeds")

    def test_inspector_failure_blocks_candidate(self):
        def inspect(source):
            raise OSError("nope")
        f = NicheProtectedFunnel(CutList(), [RungSpec("r0", 1, top_k=1)], inspect=inspect)
        rec = Recorder()
        res = f.run([MultiFidelityCandidate("c1", b"variant c1\n", {"niche": "x"})], rec)
        self.assertEqual((res.cut_rejected[0].reason, res.cut_rejected[0].detail), (CUT_LIST, "inspect-error"))
        self.assertEqual(rec.calls, [])

    def test_run_is_deterministic(self):
        f = NicheProtectedFunnel(default_cutlist(), rungs(1), niche=("family",))
        a = f.run(scenario_candidates(), Recorder()).to_dict()
        b = f.run(list(reversed(scenario_candidates())), Recorder()).to_dict()
        self.assertEqual(a, b)


class EngineIntegrationTests(unittest.TestCase):
    """The funnel shares the engine's cut-list and axes, then the winner goes through real Tier-B and admission."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_finalist_certified_and_promoted_by_engine(self):
        adapter = InMemoryTargetAdapter(noise=0.02, own_noise=0.005)
        cl = default_cutlist()
        eng = OctaveEngine(adapter, Path(self.tmp.name, "w"), cutlist=cl,
                           funnel=FunnelConfig(n_blocks=12, master_seed=5))
        self.addCleanup(eng.close)
        eng.start(InMemoryTargetAdapter.encode([0.0, 0.0]))
        funnel = NicheProtectedFunnel.for_engine(eng, [RungSpec("short", 10, top_k=2, sanity_ratio=4.0),
                                                     RungSpec("long", 100, top_k=1)])
        self.assertIs(funnel.cutlist, cl)

        def eval_fn(source, rung):
            b = adapter.build(source)
            if not b.ok:
                return Measurement(False, detail="build failed")
            m = adapter.eval_tier_s(b.artifact)
            # a short budget penalises large-magnitude (far-travelling) candidates: a slow starter
            return Measurement(True, m.value + 10 * m.descriptor["magnitude"] ** 2 / rung.budget, m.descriptor)
        enc = InMemoryTargetAdapter.encode
        cands = [MultiFidelityCandidate("near", enc([1.0, 1.0])), MultiFidelityCandidate("mid", enc([1.5, 1.5])),
                 MultiFidelityCandidate("far", enc([2.9, 3.1])),
                 MultiFidelityCandidate("bad", b"[1.0] # holdout_seeds"), MultiFidelityCandidate("junk", b"not json")]
        res = funnel.run(cands, eval_fn)
        self.assertEqual([e.candidate_id for e in res.cut_rejected], ["bad"])
        self.assertEqual(res.decisions[0].reason("junk"), NOT_OK)
        self.assertIn("far", res.decisions[0].rescued)          # its own magnitude cell kept it alive
        self.assertEqual(res.winner.id, "far")
        step = eng.step(res.winner.source)
        self.assertTrue(step.promoted, step.reason)
        self.assertEqual(eng.champion_source(), res.winner.source)


if __name__ == "__main__":
    unittest.main()
