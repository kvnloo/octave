import tempfile
import unittest
from pathlib import Path

from octave.adapter import InMemoryTargetAdapter, Measurement, PerturbProposer
from octave.admission import AdmissionError
from octave.archive import FunnelConfig
from octave.cutlist import CutList, default_cutlist
from octave.engine import OctaveEngine
from octave.evidence import INCONCLUSIVE, KEEP, REJECT
from octave.timescales import Ladder


def enc(*p):
    return InMemoryTargetAdapter.encode(p)


class EngineBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name, "w")

    def engine(self, adapter=None, **kw):
        kw.setdefault("funnel", FunnelConfig(n_blocks=12, master_seed=5))
        eng = OctaveEngine(adapter or InMemoryTargetAdapter(), self.work, **kw)
        self.addCleanup(eng.close)
        return eng


class StepTests(EngineBase):
    def test_must_start_first(self):
        e = self.engine()
        with self.assertRaises(AdmissionError):
            e.step(enc(1, 1))
        e.start(enc(0, 0))
        with self.assertRaises(AdmissionError):
            e.start(enc(0, 0))

    def test_cutlist_runs_before_build_and_blocks(self):
        built = []

        class Spy(InMemoryTargetAdapter):
            def build(self, source):
                built.append(source)
                return super().build(source)
        cl = CutList()
        cl.add("no-fives", "5", "no fives", "design: test")
        e = self.engine(Spy(), cutlist=cl)
        e.start(enc(0, 0))
        built.clear()
        r = e.step(enc(5, 5))
        self.assertEqual((r.stage, r.verdict, r.promoted), ("cutlist", REJECT, False))
        self.assertEqual(built, [])  # never compiled
        self.assertIn("no-fives", r.reason)
        self.assertEqual(e.ledger.rows()[-1]["split"], "cutlist")

    def test_baseline_violating_cutlist_cannot_start(self):
        cl = CutList()
        cl.add("no-zero", "0", "no zero", "design: test")
        with self.assertRaises(AdmissionError):
            self.engine(cutlist=cl).start(enc(0, 0))

    def test_build_failure_rejected(self):
        e = self.engine()
        e.start(enc(0, 0))
        r = e.step(b"not a vector")
        self.assertEqual((r.stage, r.verdict), ("build", REJECT))

    def test_worse_candidate_stops_at_tier_s(self):
        e = self.engine()
        e.start(enc(3, 3))
        r = e.step(enc(-9, -9))
        self.assertEqual((r.stage, r.verdict, r.promoted), ("tier_s", REJECT, False))
        self.assertEqual(e.promoter.stack(), [e.champion_sha()])

    def test_improvement_is_promoted_with_full_evidence(self):
        e = self.engine()
        base = e.start(enc(0, 0))
        r = e.step(enc(2.5, 2.5))
        self.assertTrue(r.promoted)
        self.assertEqual((r.stage, r.verdict), ("admission", KEEP))
        self.assertEqual(e.champion_sha(), r.candidate_sha256)
        self.assertEqual(e.promoter.stack(), [base, r.candidate_sha256])
        keep = [x for x in e.ledger.rows(r.candidate_sha256) if x["split"] == "tier_b"][0]
        self.assertEqual(keep["verdict"], KEEP)
        self.assertEqual(keep["baseline_sha256"], base)
        self.assertGreater(keep["ci_low"], 0)
        self.assertEqual(e.archive.best()["sha256"], r.candidate_sha256)
        self.assertEqual([x['split'] for x in e.tsv.rows()], ['tier_b', 'admission'])

    def test_noise_level_tweak_is_not_promoted(self):
        # tiny true gain buried in strong noise: the gate must stay closed
        a = InMemoryTargetAdapter(noise=0.0, own_noise=2.0)
        e = self.engine(a, funnel=FunnelConfig(n_blocks=12, master_seed=2, relative=False))
        e.start(enc(2.95, 3.0))
        verdicts = {e.step(enc(2.95 + 0.01 * i, 3.0)).promoted for i in range(1, 6)}
        self.assertEqual(verdicts, {False})

    def test_regression_that_passes_screen_is_rejected_by_tier_b(self):
        class Liar(InMemoryTargetAdapter):  # Tier-S looks great, holdout disagrees
            def eval_tier_s(self, artifact):
                m = super().eval_tier_s(artifact)
                return Measurement(m.ok, 0.001, m.descriptor)
        e = self.engine(Liar())
        e.start(enc(3, 3))
        r = e.step(enc(-20, -20))
        self.assertEqual(r.stage, "tier_b")
        self.assertIn(r.verdict, (REJECT, INCONCLUSIVE))
        self.assertFalse(r.promoted)
        self.assertEqual(e.champion_sha(), e.promoter.stack()[0])

    def test_duplicate_candidate_not_reevaluated(self):
        e = self.engine()
        e.start(enc(0, 0))
        e.step(enc(-9, -9))
        n = e.ledger.count()
        r = e.step(enc(-9, -9))
        self.assertEqual(r.stage, "duplicate")
        self.assertEqual(e.ledger.count(), n)

    def test_eval_exception_fails_closed(self):
        class Flaky(InMemoryTargetAdapter):
            def eval_tier_b(self, artifact, seed):
                return Measurement(False, detail="boom")
        e = self.engine(Flaky())
        e.start(enc(0, 0))
        r = e.step(enc(2.5, 2.5))
        self.assertEqual((r.stage, r.verdict, r.promoted), ("tier_b", REJECT, False))

    def test_tampered_champion_is_never_used_as_baseline(self):
        import os
        e = self.engine()
        e.start(enc(0, 0))
        rel = e.promoter.release_path(e.champion_sha())
        os.chmod(rel, 0o644)
        rel.write_bytes(enc(99, 99))
        from octave.admission import TamperError
        with self.assertRaises(TamperError):
            e.step(enc(2.5, 2.5))

    def test_default_cutlist_blocks_introspection_in_a_text_target(self):
        e = self.engine(cutlist=default_cutlist())
        e.start(enc(0, 0))
        # a numeric vector can't carry a cheat, so check the gate directly through the report path
        rep = e.cutlist.check("x = os.environ.get('OCTAVE_SEED')")
        self.assertFalse(rep.passed)


class RunTests(EngineBase):
    def test_hill_climb_improves_monotonically_and_leaves_audit_trail(self):
        e = self.engine()
        e.start(enc(0, 0))
        first = e._champ_s
        res = e.run(PerturbProposer(seed=11, sigma=0.7), 30)
        self.assertTrue(any(r.promoted for r in res))
        self.assertLess(e._champ_s, first)
        # monotone: every promotion strictly improves the Tier-S value of the champion
        vals = []
        for sha in e.promoter.stack():
            vals.append(e.adapter.eval_tier_s(e.promoter.verify_release(sha).read_bytes()).value)
        self.assertEqual(vals, sorted(vals, reverse=True))
        st = e.status()
        self.assertEqual(st["ledger_rows"], e.ledger.count())
        self.assertEqual(st["promotions"], e.promoter.stack())
        self.assertEqual(e.promoter.verify_current(), e.champion_sha())
        # every promotion has a KEEP ledger row bound to its predecessor
        stack = e.promoter.stack()
        for prev, cur in zip(stack, stack[1:]):
            self.assertTrue(e.ledger.has_keep(cur, prev))

    def test_resume_from_disk(self):
        e = self.engine()
        e.start(enc(0, 0))
        e.run(PerturbProposer(seed=3), 10)
        sha, n = e.champion_sha(), e.ledger.count()
        e.ledger.close()
        e2 = self.engine()
        self.assertEqual(e2.champion_sha(), sha)
        self.assertEqual(e2.ledger.count(), n)
        self.assertTrue(e2.started)

    def test_rollback(self):
        e = self.engine()
        base = e.start(enc(0, 0))
        r = e.step(enc(2.5, 2.5))
        self.assertTrue(r.promoted)
        self.assertEqual(e.rollback(), base)
        self.assertEqual(e.champion_sha(), base)
        self.assertEqual(e.tsv.rows()[-1]["split"], "rollback")
        with self.assertRaises(AdmissionError):
            e.rollback()

    def test_stall_escalates_search_octave_and_promotion_resets_it(self):
        e = self.engine()
        e.start(enc(3, 3))  # already at the optimum: nothing can win
        start = e.level
        n = e.ladder.get(start).stall_after
        e.run(PerturbProposer(seed=1, sigma=0.01), n)
        self.assertNotEqual(e.level, start)
        self.assertEqual(e.ladder.get(e.level).index, e.ladder.get(start).index + 1)
        self.assertTrue(any(ev.kind == "escalate" for ev in e.sched.events))

    def test_win_at_slow_octave_writes_back_down(self):
        e = self.engine()
        e.start(enc(0, 0))
        r = e.step(enc(2.5, 2.5))
        self.assertTrue(r.promoted)
        wb = e.sched.write_backs
        self.assertEqual(len(wb), 1)
        self.assertEqual((wb[0].src, wb[0].dst), (e.tier_b_octave, e.tier_s_octave))
        self.assertEqual(wb[0].artifact_sha256, r.candidate_sha256)

    def test_proposer_returning_none_is_a_miss(self):
        e = self.engine()
        e.start(enc(0, 0))
        res = e.run(lambda champ, i, octave: None, 3)
        self.assertEqual([r.promoted for r in res], [False] * 3)

    def test_custom_ladder(self):
        lad = Ladder.logarithmic(3, prefix="T")
        e = OctaveEngine(InMemoryTargetAdapter(), self.work, ladder=lad)
        self.addCleanup(e.close)
        self.assertEqual((e.tier_s_octave, e.tier_b_octave), ("T1", "T2"))
        e.start(enc(0, 0))
        self.assertTrue(e.step(enc(2.5, 2.5)).promoted)


if __name__ == "__main__":
    unittest.main()
