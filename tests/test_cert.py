import sqlite3
import tempfile
import unittest
import warnings
from pathlib import Path

from octave.adapter import InMemoryTargetAdapter, Measurement
from octave.admission import AdmissionError, admit
from octave.archive import FunnelConfig
from octave.engine import OctaveEngine
from octave.evidence import (CertBudgetExhausted, CertError, CertPanel, EvidenceLedger, KEEP)
from octave.guards import ConstraintSpec
from octave.reducer import RawObservation, ReducerSpec
from octave.splits import EvalSplit, SplitManifest, SplitPlan, SplitPolicyError

H = "a" * 64
H2 = "b" * 64
ITEMS = [("i1", "g1"), ("i2", "g2"), ("i3", "g3")]


def enc(*p):
    return InMemoryTargetAdapter.encode(p)


def manifests():
    return (SplitManifest("train", ("t1", "t2", "t3"), ("a", "b", "c")),
            SplitManifest("cert", ("c1", "c2"), ("x", "y")),
            SplitManifest("sealed", ("s1",), ("z",)))


def rows(items, err):
    return tuple(RawObservation(i, g, {"err": err}) for i, g in items)


def max_err(obs):
    return {"max_err": max(o.values["err"] for o in obs), "obj": 0.0}


class RedAdapter(InMemoryTargetAdapter):
    """Reports raw per-item errors; ``lie`` fakes the summary metrics, ``cert_err`` is the cert-panel error."""
    def __init__(self, items, cert_items, cert_err=0.1, lie=False):
        super().__init__(noise=0.0, own_noise=0.0)
        self.items, self.cert_items, self.cert_err, self.lie = items, cert_items, cert_err, lie
        self.cert_calls = 0

    def _m(self, v, items, err):
        met = {"max_err": 0.0 if self.lie else err, "obj": 0.0}
        return Measurement(True, v, metrics=met, raw=rows(items, err))

    def eval_tier_s(self, a):
        m = super().eval_tier_s(a)
        return self._m(m.value, self.items, 0.1) if m.ok else m

    def eval_tier_b(self, a, seed):
        m = super().eval_tier_b(a, seed)
        return self._m(m.value, self.items, 0.1 if not self.lie else 5.0) if m.ok else m

    def eval_split(self, a, split, seed):
        self.cert_calls += 1
        m = super().eval_split(a, split, seed)
        return self._m(m.value, self.cert_items, self.cert_err)


REDUCER = ReducerSpec("max-err-v1", frozenset({"max_err", "obj"}), max_err)
GUARD = (ConstraintSpec("err", "max_err", "<=", 1.0, split="tier_b"),
         ConstraintSpec("err_s", "max_err", "<=", 1.0, split="tier_s"))


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name, "w")
        ms = manifests()
        self.train = ms[0]
        self.plan = SplitPlan("tier_b", "train", ms[:1] + ms[1:])
        self.cert_plan = SplitPlan("tier_b", "cert", ms)

    def engine(self, adapter, **kw):
        kw.setdefault("funnel", FunnelConfig(n_blocks=12, master_seed=5))
        e = OctaveEngine(adapter, self.work, **kw)
        self.addCleanup(e.close)
        return e


class LedgerTests(unittest.TestCase):
    def test_budget_default_one_and_exhaustion_is_per_panel(self):
        with EvidenceLedger() as led:
            p = CertPanel("p1", H)
            led.reserve_cert(p, candidate_sha256=H, spec_digest=H)
            self.assertEqual(led.cert_remaining("p1"), 0)
            with self.assertRaises(CertBudgetExhausted):
                led.reserve_cert(p, candidate_sha256=H2, spec_digest=H)   # different candidate, same panel
            self.assertEqual(len(led.cert_attempts("p1")), 1)

    def test_multi_attempt_counts_monotonic(self):
        with EvidenceLedger() as led:
            p = CertPanel("p", H, 3)
            ids = [led.reserve_cert(p, candidate_sha256=H, spec_digest=H) for _ in range(3)]
            self.assertEqual([r["attempt_no"] for r in led.cert_attempts("p")], [1, 2, 3])
            self.assertEqual(ids, sorted(ids))
            with self.assertRaises(CertBudgetExhausted):
                led.reserve_cert(p, candidate_sha256=H, spec_digest=H)

    def test_pinned_identity(self):
        with EvidenceLedger() as led:
            led.reserve_cert(CertPanel("p", H, 2), candidate_sha256=H, spec_digest=H)
            for bad in (CertPanel("p", H2, 2), CertPanel("p", H, 5)):
                with self.assertRaises(CertError):
                    led.reserve_cert(bad, candidate_sha256=H, spec_digest=H)
            with self.assertRaises(CertError):   # same content under another id
                led.reserve_cert(CertPanel("other", H, 2), candidate_sha256=H, spec_digest=H)
            self.assertEqual(len(led.cert_attempts()), 1)

    def test_validation(self):
        with self.assertRaises(CertError):
            CertPanel("p", "XYZ")
        with self.assertRaises(CertError):
            CertPanel("p", H, 0)
        with self.assertRaises(CertError):
            CertPanel("p", H, True)
        with EvidenceLedger() as led:
            with self.assertRaises(CertError):
                led.reserve_cert(CertPanel("p", H), candidate_sha256="short", spec_digest=H)

    def test_completion_once_and_orphan(self):
        with EvidenceLedger() as led:
            a = led.reserve_cert(CertPanel("p", H), candidate_sha256=H, spec_digest=H)
            res = led.complete_cert(a, verdict="PASS", raw_digest=H, receipt={"k": 1})
            self.assertEqual((res.verdict, res.attempts_remaining), ("PASS", 0))
            with self.assertRaises(CertError):
                led.complete_cert(a, verdict="FAIL", raw_digest=None, receipt={})
            with self.assertRaises(CertError):
                led.complete_cert(999, verdict="PASS", raw_digest=None, receipt={})
            self.assertEqual(led.cert_attempts("p")[0]["verdict"], "PASS")   # never overwritten

    def test_crash_between_reserve_and_complete_consumes_attempt(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "e.db")
            with EvidenceLedger(path) as led:
                led.reserve_cert(CertPanel("p", H), candidate_sha256=H, spec_digest=H)
            with EvidenceLedger(path) as led:
                self.assertIsNone(led.cert_attempts("p")[0]["verdict"])
                with self.assertRaises(CertBudgetExhausted):
                    led.reserve_cert(CertPanel("p", H), candidate_sha256=H, spec_digest=H)

    def test_tables_are_immutable(self):
        with EvidenceLedger() as led:
            a = led.reserve_cert(CertPanel("p", H), candidate_sha256=H, spec_digest=H)
            led.complete_cert(a, verdict="PASS", raw_digest=None, receipt={})
            for sql in ("UPDATE cert_attempts SET attempt_no=9", "DELETE FROM cert_attempts",
                        "UPDATE cert_panels SET max_cert_attempts=99", "DELETE FROM cert_panels",
                        "UPDATE cert_completions SET verdict='FAIL'", "DELETE FROM cert_completions"):
                with self.assertRaises(sqlite3.DatabaseError, msg=sql):
                    led.conn.execute(sql)

    def test_legacy_db_opens_and_keeps_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "old.db")
            c = sqlite3.connect(path)   # the pre-certification (wave 1) schema, verbatim
            c.executescript("""
CREATE TABLE evidence(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, candidate_sha256 TEXT NOT NULL,
 baseline_sha256 TEXT NOT NULL, octave TEXT NOT NULL, split TEXT NOT NULL, seed INTEGER NOT NULL,
 metric TEXT NOT NULL, ci_low REAL, ci_high REAL,
 verdict TEXT NOT NULL CHECK (verdict IN ('KEEP','REJECT','INCONCLUSIVE')),
 receipt_json TEXT NOT NULL, receipt_sha256 TEXT NOT NULL,
 UNIQUE(candidate_sha256, baseline_sha256, octave, split, seed, metric));
INSERT INTO evidence(ts,candidate_sha256,baseline_sha256,octave,split,seed,metric,verdict,receipt_json,receipt_sha256)
 VALUES(1,'%s','%s','O1','tier_b',0,'m','KEEP','{}','x');""" % (H, H2))
            c.commit()
            c.close()
            with warnings.catch_warnings():
                warnings.simplefilter("error", ResourceWarning)
                with EvidenceLedger(path) as led:
                    self.assertEqual(led.count(), 1)
                    led.reserve_cert(CertPanel("p", H), candidate_sha256=H, spec_digest=H)
                with EvidenceLedger(path) as led:   # reopening an already-migrated DB is a no-op
                    self.assertEqual((led.count(), len(led.cert_attempts())), (1, 1))

    def test_shape_drift_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "x.db")
            c = sqlite3.connect(path)
            c.execute("CREATE TABLE cert_attempts(attempt_id INTEGER)")
            c.commit()
            c.close()
            with self.assertRaises(CertError):
                EvidenceLedger(path)

    def test_lifecycle_idempotent_close(self):
        led = EvidenceLedger()
        led.close()
        led.close()
        with self.assertRaises(RuntimeError):
            led.reserve_cert(CertPanel("p", H), candidate_sha256=H, spec_digest=H)


class EngineCertTests(Base):
    def started(self, **akw):
        a = RedAdapter(ITEMS, [("c1", "x"), ("c2", "y")], **akw)
        # tier_s/tier_b raw items must equal the optimization manifest (train)
        a.items = list(zip(self.train.item_ids, self.train.group_ids))
        e = self.engine(a, constraints=GUARD, reducer=REDUCER, split_plan=self.plan)
        e.start(enc(0, 0))
        return a, e

    def test_certify_pass_then_exhausted_without_running_target(self):
        a, e = self.started()
        panel = CertPanel("hidden-1", self.cert_plan.manifest_digest)
        res = e.certify(enc(1, 1), panel, self.cert_plan)
        self.assertEqual((res.verdict, res.attempts_remaining), ("PASS", 0))
        self.assertEqual(a.cert_calls, 1)
        with self.assertRaises(CertBudgetExhausted):
            e.certify(enc(2, 2), panel, self.cert_plan)
        self.assertEqual(a.cert_calls, 1)   # peek refused BEFORE the target ran
        row = e.ledger.cert_attempts("hidden-1")[0]
        self.assertEqual(row["verdict"], "PASS")
        self.assertEqual(len(row["raw_digest"]), 64)

    def test_certify_fail_hides_diagnostics_but_ledgers_them(self):
        a, e = self.started(cert_err=9.0)
        res = e.certify(enc(1, 1), CertPanel("p", self.cert_plan.manifest_digest), self.cert_plan)
        self.assertEqual((res.verdict, res.attempts_remaining), ("FAIL", 0))
        self.assertFalse(hasattr(res, "reason"))
        att = e.ledger.cert_attempts("p")[0]
        rec = e.ledger.cert_completion(att["attempt_id"])["receipt_json"]
        self.assertIn("err", rec)   # restricted ledger keeps the guard detail
        self.assertEqual(e.ledger.verdict_counts().get(KEEP, 0), 0)   # and nothing leaks into search evidence rows

    def test_adapter_exception_is_fail_and_consumes(self):
        a, e = self.started()
        a.eval_split = lambda *x: (_ for _ in ()).throw(RuntimeError("boom"))
        res = e.certify(enc(1, 1), CertPanel("p", self.cert_plan.manifest_digest), self.cert_plan)
        self.assertEqual((res.verdict, res.attempts_remaining), ("FAIL", 0))

    def test_policy_checks_precede_reservation(self):
        a, e = self.started()
        good = CertPanel("p", self.cert_plan.manifest_digest)
        with self.assertRaises(SplitPolicyError):
            e.certify(enc(1, 1), CertPanel("p", H), self.cert_plan)          # digest mismatch
        with self.assertRaises(SplitPolicyError):
            e.certify(enc(1, 1), good, self.plan)                            # not a cert plan
        self.assertEqual(e.ledger.cert_attempts(), [])
        self.assertEqual(a.cert_calls, 0)

    def test_reducer_rejects_raw_not_covering_manifest(self):
        a, e = self.started()
        a.cert_items = [("c1", "x")]   # target omits an item
        res = e.certify(enc(1, 1), CertPanel("p", self.cert_plan.manifest_digest), self.cert_plan)
        self.assertEqual(res.verdict, "FAIL")

    def test_certify_requires_constraints_and_capability(self):
        a = RedAdapter([], [])
        e = self.engine(a)
        e.start(enc(0, 0))
        with self.assertRaises(SplitPolicyError):
            e.certify(enc(1, 1), CertPanel("p", self.cert_plan.manifest_digest), self.cert_plan)


class EngineSplitTests(Base):
    def test_sealed_and_cert_refuse_optimization(self):
        for sp in ("sealed", "cert"):
            work = Path(self.tmp.name, sp)
            e = OctaveEngine(InMemoryTargetAdapter(), work, eval_split=sp)
            self.addCleanup(e.close)
            for call in (lambda: e.start(enc(0, 0)), lambda: e.run(lambda *a: enc(1, 1), 1),
                         lambda: e.step(enc(1, 1))):
                with self.assertRaises(SplitPolicyError):
                    call()
            self.assertEqual(e.ledger.count(), 0)

    def test_val_is_optimizable_and_receipt_binds_split(self):
        ms = manifests()
        plan = SplitPlan("tier_b", "val", (SplitManifest("val", ("v1", "v2"), ("p", "q")),) + ms[1:])
        a = InMemoryTargetAdapter()
        e = self.engine(a, split_plan=plan)
        e.start(enc(5, 5))
        r = e.step(enc(3, 3))
        self.assertTrue(r.promoted)
        row = [x for x in e.ledger.rows() if x["split"] == "tier_b"][-1]
        self.assertIn(plan.manifest_digest, row["receipt_json"])
        self.assertIn('"eval_split": "val"', row["receipt_json"])


class ReducerEngineTests(Base):
    def started(self, lie=False):
        a = RedAdapter([], [], lie=lie)
        a.items = list(zip(self.train.item_ids, self.train.group_ids))
        e = self.engine(a, constraints=GUARD, reducer=REDUCER, split_plan=self.plan)
        e.start(enc(5, 5))
        return a, e

    def test_forged_summary_cannot_hide_a_bad_raw(self):
        a, e = self.started(lie=True)   # summary says 0.0, raw says 5.0 on tier_b
        r = e.step(enc(3, 3))
        self.assertFalse(r.promoted)
        self.assertEqual(r.stage, "guard")

    def test_honest_run_promotes_and_receipt_reverifies(self):
        a, e = self.started()
        r = e.step(enc(3, 3))
        self.assertTrue(r.promoted, r.reason)

    def test_missing_raw_fails_closed(self):
        a, e = self.started()
        a.eval_tier_b = lambda art, seed: Measurement(True, 1.0, metrics={"max_err": 0.0})
        r = e.step(enc(3, 3))
        self.assertFalse(r.promoted)
        self.assertEqual(r.stage, "tier_b")

    def test_value_key_must_match_reduction(self):
        red = ReducerSpec("v", frozenset({"max_err", "obj"}), max_err, value_key="obj")
        a = RedAdapter([], [])
        a.items = list(zip(self.train.item_ids, self.train.group_ids))
        e = self.engine(a, constraints=GUARD, reducer=red, split_plan=self.plan)
        with self.assertRaises(AdmissionError):   # baseline value != reduced obj (0.0)
            e.start(enc(5, 5))


class AdmitTests(Base):
    """Direct admit() checks against hand-built receipts."""
    def receipt(self, sha, base, *, metrics=None, tamper=None):
        from octave.guards import guard_receipt
        items = list(zip(self.train.item_ids, self.train.group_ids))
        obs = rows(items, 0.1)
        from octave.reducer import raw_digest, reduce_metrics
        m = reduce_metrics(obs, REDUCER)
        ev = {"raw_digest": raw_digest(obs), "raw": [o.to_dict() for o in obs], "metrics": dict(metrics or m)}
        gobs = {"tier_s": [dict(metrics or m)], "tier_b": [dict(metrics or m)]}
        r = {"verdict": "KEEP", "candidate_sha256": sha, "baseline_sha256": base, "eval_split": "train",
             "manifest_digest": self.plan.manifest_digest,
             "reducer": {"id": REDUCER.id, "identity": REDUCER.identity(), "tiers": {"tier_s": [ev], "tier_b": [ev]}},
             "guards": guard_receipt(GUARD, gobs)}
        if tamper:
            tamper(r)
        return r

    def run_admit(self, tamper=None, metrics=None, **kw):
        from octave.admission import sha256_file
        p = Path(self.tmp.name, "art")
        p.write_bytes(b"x")
        r = self.receipt(sha256_file(p), H, tamper=tamper, metrics=metrics)
        kw.setdefault("reducer", REDUCER)
        kw.setdefault("plan", self.plan)
        return admit(p, evidence=r, cutlist_report=_Rep(), guards=GUARD, **kw)

    def test_valid_receipt_admits(self):
        self.assertTrue(self.run_admit().sha256)

    def test_one_ulp_forgery_rejected(self):
        import math
        bad = {"max_err": math.nextafter(0.1, 1.0), "obj": 0.0}
        with self.assertRaises(AdmissionError):
            self.run_admit(metrics=bad)

    def test_stripped_or_swapped_metadata_rejected(self):
        for name, t in {
            "no reducer": lambda r: r.pop("reducer"),
            "other reducer": lambda r: r["reducer"].update(id="other"),
            "no manifest": lambda r: r.pop("manifest_digest"),
            "wrong split": lambda r: r.update(eval_split="val"),
            "raw digest": lambda r: r["reducer"]["tiers"]["tier_b"][0].update(raw_digest=H),
            "dropped item": lambda r: r["reducer"]["tiers"]["tier_b"][0]["raw"].pop(),
            "guard obs diverge": lambda r: r["guards"]["observations"]["tier_b"][0].update(max_err=0.0),
            "no tier_b": lambda r: r["reducer"]["tiers"].update(tier_b=[]),
        }.items():
            with self.subTest(name), self.assertRaises(AdmissionError):
                self.run_admit(tamper=t)

    def test_cert_plan_never_admits(self):
        with self.assertRaises(AdmissionError):
            self.run_admit(plan=self.cert_plan)


class _Rep:
    passed = True


if __name__ == "__main__":
    unittest.main()
