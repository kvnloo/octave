import json
import math
import tempfile
import unittest
from pathlib import Path

from octave import (AdmissionError, CommandTargetAdapter, ConstraintSpec, EvidenceLedger, GuardError,
                    InMemoryTargetAdapter, Measurement, OctaveEngine, admit, ceiling, certified_constraints,
                    constraints_from_config, evaluate_guards, exact, floor, guard_receipt, kernel_constraints,
                    leakage_constraints, mixture_guards, reverify_receipt_guards, specs_sha256,
                    substitution_guards)
from octave.archive import FunnelConfig
from octave.cutlist import CutList


def enc(*p):
    return InMemoryTargetAdapter.encode(p)


class GuardedAdapter(InMemoryTargetAdapter):
    """Reports side metrics from a table keyed by the first parameter: x -> metrics."""

    def __init__(self, table, **kw):
        super().__init__(**kw)
        self.table = table

    def _m(self, artifact):
        return dict(self.table.get(self.decode(artifact)[0], {}))

    def eval_tier_s(self, artifact):
        m = super().eval_tier_s(artifact)
        return Measurement(m.ok, m.value, m.descriptor, m.detail, self._m(artifact))

    def eval_tier_b(self, artifact, seed):
        m = super().eval_tier_b(artifact, seed)
        return Measurement(m.ok, m.value, m.descriptor, m.detail, self._m(artifact))


GOOD = {"latency_p99_ms": 3.0, "memory_gb": 12.0, "mismatches": 0}
BASE = {0.0: GOOD}


class SpecTests(unittest.TestCase):
    def test_validation(self):
        for bad in (dict(op="<"), dict(split="x"), dict(agg="max"), dict(bound=float("nan")),
                    dict(bound=True), dict(tolerance=-1), dict(name="")):
            kw = dict(name="g", metric="m", op="<=", bound=1.0)
            kw.update(bad)
            with self.assertRaises(GuardError, msg=str(bad)):
                ConstraintSpec(**kw)

    def test_comparators_and_margin(self):
        r = evaluate_guards([ceiling("a", "m", 3.5), floor("b", "m", 3.0), exact("c", "m", 3.5)],
                            {"tier_b": [{"m": 3.5}, {"m": 3.0}]})
        by = {o.name: o for o in r.outcomes}
        self.assertTrue(by["a"].passed and by["a"].observed == 3.5 and by["a"].margin == 0.0)  # worst = max
        self.assertTrue(by["b"].passed and by["b"].observed == 3.0)                              # worst = min
        self.assertFalse(by["c"].passed)                                                         # 3.0 is farthest
        self.assertFalse(r.passed)

    def test_quantum_just_over_bound_fails(self):
        r = evaluate_guards([ceiling("p99", "latency_p99_ms", 3.5)], {"tier_b": [{"latency_p99_ms": 3.5000001}]})
        self.assertFalse(r.passed)
        self.assertEqual(r.names(), ["p99"])
        self.assertLess(r.outcomes[0].margin, 0)

    def test_tolerance_and_mean_agg(self):
        spec = ceiling("a", "m", 1.0, tolerance=0.1, agg="mean")
        self.assertTrue(evaluate_guards([spec], {"tier_b": [{"m": 1.0}, {"m": 1.15}]}).passed)
        self.assertFalse(evaluate_guards([spec], {"tier_b": [{"m": 1.2}, {"m": 1.15}]}).passed)

    def test_missing_or_bad_observation_fails_closed(self):
        spec = [ceiling("a", "m", 10.0)]
        for obs in ({}, {"tier_b": []}, {"tier_b": [{}]}, {"tier_b": [{"m": float("nan")}]},
                    {"tier_b": [{"m": math.inf}]}, {"tier_b": [{"m": True}]}, {"tier_b": [{"m": "1"}]},
                    {"tier_b": [{"m": 1.0}, {"m": None}]}, {"tier_s": [{"m": 1.0}]}):
            r = evaluate_guards(spec, obs)
            self.assertFalse(r.passed, obs)
            self.assertIsNone(r.outcomes[0].observed)

    def test_soft_guard_never_blocks_but_is_recorded(self):
        r = evaluate_guards([ceiling("a", "m", 1.0, hard=False)], {"tier_b": [{"m": 5.0}]})
        self.assertTrue(r.passed)
        self.assertFalse(r.outcomes[0].passed)

    def test_empty_set_passes_and_duplicate_names_rejected(self):
        self.assertTrue(evaluate_guards([], {}).passed)
        with self.assertRaises(GuardError):
            evaluate_guards([ceiling("a", "m", 1), ceiling("a", "n", 1)], {})

    def test_spec_digest_is_order_free_and_sensitive(self):
        a, b = ceiling("a", "m", 1.0), floor("b", "n", 2.0)
        self.assertEqual(specs_sha256([a, b]), specs_sha256([b, a]))
        self.assertNotEqual(specs_sha256([a, b]), specs_sha256([a, floor("b", "n", 2.1)]))

    def test_roundtrip(self):
        s = ceiling("a", "m", 1.5, split="tier_s", agg="mean", tolerance=0.2, hard=False)
        self.assertEqual(ConstraintSpec.from_dict(json.loads(json.dumps(s.to_dict()))), s)
        with self.assertRaises(GuardError):
            ConstraintSpec.from_dict({"name": "a"})


class PresetTests(unittest.TestCase):
    def test_kernel_defaults_and_params(self):
        by = {s.name: s for s in kernel_constraints()}
        self.assertEqual((by["p99_latency"].bound, by["memory"].bound, by["mismatches"].bound), (3.5, 18.0, 0.0))
        self.assertEqual(by["mismatches"].split, "tier_s")
        self.assertEqual(kernel_constraints(p99_ms=2.0)[0].bound, 2.0)

    def test_leakage_and_certified(self):
        self.assertEqual([s.name for s in leakage_constraints()], ["protected_leakage"])
        self.assertEqual(leakage_constraints()[0].bound, 0.05)
        self.assertEqual([s.name for s in leakage_constraints(max_divergence=0.01)],
                         ["protected_leakage", "protected_divergence"])
        c = certified_constraints()[0]
        self.assertEqual((c.op, c.bound), ("==", 1.0))
        self.assertFalse(evaluate_guards([c], {"tier_b": [{"certified": 0}]}).passed)
        self.assertTrue(evaluate_guards([c], {"tier_b": [{"certified": 1}]}).passed)

    def test_mixture_and_substitution_presets(self):
        specs = mixture_guards(protected=("a", "b"), arms=("x",), leak_p95_limit=0.1)
        self.assertEqual(len(specs), 2 * 3 + 1)
        ok = {"leak_mean.a": 0.04, "leak_mean.b": 0.05, "divergence_mean.a": 0.005, "divergence_mean.b": 0.01,
              "leak_p95.a": 0.09, "leak_p95.b": 0.1, "delta_lcb.x": 0.0}
        self.assertTrue(evaluate_guards(specs, {"tier_b": [ok]}).passed)
        bad = {**ok, "leak_mean.b": 0.0501}
        r = evaluate_guards(specs, {"tier_b": [bad]})
        self.assertEqual(r.names(), ["leak_mean.b"])
        self.assertFalse(evaluate_guards(specs, {"tier_b": [{**ok, "delta_lcb.x": -0.001}]}).passed)
        sub = substitution_guards()
        self.assertTrue(evaluate_guards(sub, {"tier_b": [{"certified": 1, "quality_delta": 0.0}]}).passed)
        self.assertFalse(evaluate_guards(sub, {"tier_b": [{"certified": 1, "quality_delta": -0.1}]}).passed)
        self.assertFalse(evaluate_guards(sub, {"tier_b": [{"quality_delta": 0.0}]}).passed)
        got = constraints_from_config([{"preset": "mixture", "params": {"protected": ["a"]}}, {"preset": "substitution"}])
        self.assertEqual(len(got), 2 + 2)

    def test_from_config(self):
        got = constraints_from_config([{"preset": "kernel", "params": {"p99_ms": 4.0}},
                                       {"name": "x", "metric": "x", "op": ">=", "bound": 0.5}])
        self.assertEqual(len(got), 4)
        self.assertEqual(got[0].bound, 4.0)
        self.assertEqual(constraints_from_config(None), ())
        for bad in ([{"preset": "nope"}], [{"preset": "kernel", "params": {"zzz": 1}}], ["str"],
                    [{"preset": "kernel"}, {"preset": "kernel"}]):
            with self.assertRaises(GuardError, msg=str(bad)):
                constraints_from_config(bad)


class AdmissionGuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.art = Path(self.tmp.name, "a.bin")
        self.art.write_bytes(b"artifact")
        from octave.admission import sha256_file
        self.sha = sha256_file(self.art)

        class Rep:
            passed = True
        self.rep = Rep()
        self.specs = [ceiling("p99", "latency_p99_ms", 3.5)]

    def receipt(self, value, **over):
        obs = {"tier_b": [{"latency_p99_ms": value}]}
        r = {"verdict": "KEEP", "candidate_sha256": self.sha, "baseline_sha256": "b" * 64,
             "guards": guard_receipt(self.specs, obs)}
        r.update(over)
        return r

    def test_valid_guarded_receipt_admits(self):
        d = admit(self.art, evidence=self.receipt(3.0), cutlist_report=self.rep, guards=self.specs)
        self.assertEqual(d.sha256, self.sha)

    def test_violating_receipt_refused(self):
        with self.assertRaisesRegex(AdmissionError, "failed hard guard"):
            admit(self.art, evidence=self.receipt(3.6), cutlist_report=self.rep, guards=self.specs)

    def test_forged_passed_flag_is_not_trusted(self):
        r = self.receipt(9.0)
        r["guards"]["passed"] = True
        for o in r["guards"]["outcomes"]:
            o["passed"] = True
        with self.assertRaises(AdmissionError):
            admit(self.art, evidence=r, cutlist_report=self.rep, guards=self.specs)

    def test_receipt_without_guard_evidence_refused_when_guards_required(self):
        r = self.receipt(3.0)
        del r["guards"]
        with self.assertRaisesRegex(AdmissionError, "unusable"):
            admit(self.art, evidence=r, cutlist_report=self.rep, guards=self.specs)

    def test_receipt_judged_under_looser_specs_refused(self):
        loose = [ceiling("p99", "latency_p99_ms", 99.0)]
        r = self.receipt(50.0)
        r["guards"] = guard_receipt(loose, {"tier_b": [{"latency_p99_ms": 50.0}]})
        with self.assertRaisesRegex(AdmissionError, "different constraint set"):
            admit(self.art, evidence=r, cutlist_report=self.rep, guards=self.specs)
        with self.assertRaises(Exception):
            reverify_receipt_guards(r, self.specs)

    def test_recorded_failed_guard_block_refused_even_without_specs(self):
        with self.assertRaisesRegex(AdmissionError, "failed hard guard"):
            admit(self.art, evidence=self.receipt(9.0), cutlist_report=self.rep)


class EngineGuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name, "w")

    def engine(self, table, **kw):
        kw.setdefault("funnel", FunnelConfig(n_blocks=12, master_seed=5))
        kw.setdefault("constraints", kernel_constraints())
        eng = OctaveEngine(GuardedAdapter(table), self.work, **kw)
        self.addCleanup(eng.close)
        return eng

    @staticmethod
    def tier_b_row(e, r):
        return [x for x in e.ledger.rows(r.candidate_sha256) if x["split"] == "tier_b"][-1]

    def test_primary_win_with_compliant_guards_promotes(self):
        e = self.engine({**BASE, 2.5: GOOD})
        e.start(enc(0, 0))
        r = e.step(enc(2.5, 2.5))
        self.assertTrue(r.promoted, r)
        rec = json.loads(self.tier_b_row(e, r)["receipt_json"])
        self.assertTrue(rec["guards"]["passed"])
        self.assertEqual(len(rec["guards"]["specs_sha256"]), 64)

    def test_tier_b_guard_breach_rejects_a_primary_win(self):
        slow = {**GOOD, "latency_p99_ms": 3.6}
        e = self.engine({**BASE, 2.5: slow})
        e.start(enc(0, 0))
        champ = e.champion_sha()
        r = e.step(enc(2.5, 2.5))
        self.assertEqual((r.stage, r.verdict, r.promoted), ("guard", "REJECT", False))
        self.assertEqual(e.champion_sha(), champ)
        self.assertNotIn("3.6", r.reason)             # holdout diagnostics never reach the proposer
        self.assertNotIn("p99_latency", r.reason)
        self.assertIn("p99_latency", self.tier_b_row(e, r)["receipt_json"])
        row = self.tier_b_row(e, r)
        self.assertEqual((row["split"], row["verdict"]), ("tier_b", "REJECT"))
        rec = json.loads(row["receipt_json"])
        self.assertEqual(rec["stat_verdict"], "KEEP")
        self.assertFalse(e.ledger.has_keep(r.candidate_sha256))

    def test_each_hard_guard_blocks(self):
        for k, v in (("memory_gb", 18.5), ("mismatches", 1)):
            with self.subTest(k):
                with tempfile.TemporaryDirectory() as d:
                    self.work = Path(d, "w")
                    e = self.engine({**BASE, 2.5: {**GOOD, k: v}})
                    e.start(enc(0, 0))
                    r = e.step(enc(2.5, 2.5))
                    self.assertFalse(r.promoted)
                    self.assertIn(r.stage, ("guard",))
                    e.close()

    def test_tier_s_guard_breach_short_circuits_before_tier_b(self):
        class Spy(GuardedAdapter):
            tier_b_calls = 0

            def eval_tier_b(self, artifact, seed):
                Spy.tier_b_calls += 1
                return super().eval_tier_b(artifact, seed)
        a = Spy({**BASE, 2.5: {**GOOD, "mismatches": 2}})
        e = OctaveEngine(a, self.work, constraints=kernel_constraints(), funnel=FunnelConfig(n_blocks=12, master_seed=5))
        self.addCleanup(e.close)
        e.start(enc(0, 0))
        calls = Spy.tier_b_calls
        r = e.step(enc(2.5, 2.5))
        self.assertEqual((r.stage, r.promoted), ("guard", False))
        self.assertEqual(Spy.tier_b_calls, calls)

    def test_missing_metrics_fail_closed(self):
        e = self.engine({**BASE, 2.5: {}})       # candidate reports no side metrics at all
        e.start(enc(0, 0))
        r = e.step(enc(2.5, 2.5))
        self.assertEqual((r.stage, r.promoted), ("guard", False))

    def test_baseline_breaching_a_tier_s_guard_cannot_start(self):
        e = self.engine({0.0: {**GOOD, "mismatches": 1}})
        with self.assertRaises(AdmissionError):
            e.start(enc(0, 0))
        self.assertFalse(e.started)

    def test_no_constraints_keeps_previous_behaviour(self):
        e = self.engine({}, constraints=())
        e.start(enc(0, 0))
        self.assertTrue(e.step(enc(2.5, 2.5)).promoted)
        r = e.step(enc(2.6, 2.6))
        rows = [x for x in e.ledger.rows() if x["split"] == "tier_b"]
        self.assertTrue(rows)
        for x in rows:
            self.assertNotIn("guards", json.loads(x["receipt_json"]))

    def test_non_improving_candidate_unchanged_by_guards(self):
        e = self.engine({**BASE, -9.0: GOOD})
        e.start(enc(0, 0))
        self.assertEqual(e.step(enc(-9.0, -9.0)).stage, "tier_s")

    def test_adapter_constraints_attribute_is_honoured(self):
        a = GuardedAdapter({**BASE, 2.5: {**GOOD, "memory_gb": 99}})
        a.constraints = kernel_constraints()
        e = OctaveEngine(a, self.work, funnel=FunnelConfig(n_blocks=12, master_seed=5))
        self.addCleanup(e.close)
        e.start(enc(0, 0))
        self.assertEqual(e.step(enc(2.5, 2.5)).stage, "guard")


class CommandMetricsTests(unittest.TestCase):
    def test_metrics_parsed_and_non_numbers_dropped(self):
        import sys
        code = ('print(\'{{"value": 1.5, "metrics": {{"a": 2, "b": true, "c": "x", "d": 0.5}}}}\')')
        a = CommandTargetAdapter(tier_s=[sys.executable, "-c", code], tier_b=[sys.executable, "-c", code])
        m = a.eval_tier_s(b"x")
        self.assertTrue(m.ok)
        self.assertEqual(dict(m.metrics), {"a": 2.0, "d": 0.5})


class LifecycleTests(unittest.TestCase):
    def test_ledger_close_is_idempotent_and_context_managed(self):
        with tempfile.TemporaryDirectory() as d:
            with EvidenceLedger(Path(d, "e.db")) as led:
                self.assertFalse(led.closed)
            self.assertTrue(led.closed)
            led.close()
            with self.assertRaises(RuntimeError):
                led.count()
            with self.assertRaises(RuntimeError):
                _ = led.conn
            self.assertFalse(Path(d, "e.db-wal").exists() and Path(d, "e.db-wal").stat().st_size > 0)

    def test_close_rolls_back_an_open_transaction_and_survives_a_reader(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "e.db")
            led = EvidenceLedger(p)
            reader = sqlite3.connect(str(p))
            self.addCleanup(reader.close)
            reader.execute("SELECT count(*) FROM evidence").fetchall()
            led.conn.execute("BEGIN")
            led.close()                  # busy reader + open txn: still closes cleanly
            self.assertTrue(led.closed)

    def test_exception_exit_still_closes(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                with EvidenceLedger(Path(d, "e.db")) as led:
                    raise ValueError("boom")
            self.assertTrue(led.closed)

    def test_engine_context_manager_closes_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            with OctaveEngine(InMemoryTargetAdapter(), Path(d, "w")) as e:
                e.start(enc(0, 0))
                self.assertFalse(e.ledger.closed)
            self.assertTrue(e.ledger.closed)
            e.close()


if __name__ == "__main__":
    unittest.main()
