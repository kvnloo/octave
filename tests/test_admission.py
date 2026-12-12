import os
import tempfile
import unittest
from pathlib import Path

from octave.admission import AdmissionError, Promoter, TamperError, admit, sha256_bytes
from octave.cutlist import CutReport, Violation


def ok_report():
    return CutReport(True, (), 3)


def bad_report():
    return CutReport(False, (Violation("r", "why", "ev"),), 3)


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.base = self.art("v0", b"baseline-bytes")
        self.p = Promoter(self.dir / "champ")
        self.p.bootstrap(self.base)

    def art(self, name, data):
        f = self.dir / name
        f.write_bytes(data)
        return f

    def evidence(self, data, verdict="KEEP"):
        return {"verdict": verdict, "candidate_sha256": sha256_bytes(data), "baseline_sha256": self.p.current_sha()}

    def test_admits_only_with_keep_cutlist_and_hash(self):
        data = b"better"
        f = self.art("v1", data)
        dec = admit(f, evidence=self.evidence(data), cutlist_report=ok_report(), expected_sha256=sha256_bytes(data))
        self.assertEqual(dec.sha256, sha256_bytes(data))

    def test_refusals(self):
        data = b"better"
        f = self.art("v1", data)
        sha = sha256_bytes(data)
        for verdict in ("REJECT", "INCONCLUSIVE", "", "keep"):
            with self.assertRaises(AdmissionError, msg=verdict):
                admit(f, evidence=self.evidence(data, verdict), cutlist_report=ok_report(), expected_sha256=sha)
        with self.assertRaises(AdmissionError):
            admit(f, evidence=self.evidence(data), cutlist_report=bad_report(), expected_sha256=sha)
        with self.assertRaises(AdmissionError):
            admit(f, evidence=self.evidence(data), cutlist_report=None, expected_sha256=sha)
        with self.assertRaises(TamperError):
            admit(f, evidence=self.evidence(data), cutlist_report=ok_report(), expected_sha256="0" * 64)
        other = {"verdict": "KEEP", "candidate_sha256": sha256_bytes(b"other"), "baseline_sha256": "a" * 64}
        with self.assertRaises(AdmissionError):  # evidence bound to a different artifact
            admit(f, evidence=other, cutlist_report=ok_report(), expected_sha256=sha)
        with self.assertRaises(AdmissionError):
            admit(self.dir / "missing", evidence=self.evidence(data), cutlist_report=ok_report())
        with self.assertRaises(AdmissionError):
            admit(f, evidence="KEEP", cutlist_report=ok_report())

    def test_promote_swaps_symlink_atomically_and_verifies(self):
        data = b"better"
        f = self.art("v1", data)
        dec = admit(f, evidence=self.evidence(data), cutlist_report=ok_report())
        self.p.promote(f, dec)
        self.assertEqual(self.p.current_sha(), sha256_bytes(data))
        self.assertTrue((self.dir / "champ" / "current").is_symlink())
        self.assertEqual(self.p.current_path().read_bytes(), data)
        self.assertEqual(self.p.verify_current(), sha256_bytes(data))
        self.assertEqual(self.p.stack(), [sha256_bytes(b"baseline-bytes"), sha256_bytes(data)])

    def test_artifact_changed_after_admission_is_refused(self):
        data = b"better"
        f = self.art("v1", data)
        dec = admit(f, evidence=self.evidence(data), cutlist_report=ok_report())
        f.write_bytes(b"swapped after admission")
        with self.assertRaises(TamperError):
            self.p.promote(f, dec)
        self.assertEqual(self.p.current_sha(), sha256_bytes(b"baseline-bytes"))

    def test_tampered_release_detected_and_not_served(self):
        data = b"better"
        f = self.art("v1", data)
        self.p.promote(f, admit(f, evidence=self.evidence(data), cutlist_report=ok_report()))
        release = self.p.release_path(sha256_bytes(data))
        os.chmod(release, 0o644)
        release.write_bytes(b"evil")
        with self.assertRaises(TamperError):
            self.p.verify_current()
        with self.assertRaises(TamperError):
            self.p.verify_release(sha256_bytes(data))

    def test_rollback_restores_previous_champion(self):
        base_sha = self.p.current_sha()
        datas = [b"one", b"two", b"three"]
        for i, data in enumerate(datas):
            f = self.art(f"c{i}", data)
            self.p.promote(f, admit(f, evidence=self.evidence(data), cutlist_report=ok_report()))
        self.assertEqual(self.p.rollback(), sha256_bytes(b"two"))
        self.assertEqual(self.p.current_path().read_bytes(), b"two")
        self.assertEqual(self.p.rollback(), sha256_bytes(b"one"))
        self.assertEqual(self.p.rollback(), base_sha)
        with self.assertRaises(AdmissionError):
            self.p.rollback()
        self.assertEqual(self.p.current_sha(), base_sha)

    def test_rollback_refuses_tampered_target(self):
        f = self.art("c", b"one")
        self.p.promote(f, admit(f, evidence=self.evidence(b"one"), cutlist_report=ok_report()))
        rel = self.p.release_path(sha256_bytes(b"baseline-bytes"))
        os.chmod(rel, 0o644)
        rel.write_bytes(b"corrupt")
        with self.assertRaises(TamperError):
            self.p.rollback()
        self.assertEqual(self.p.current_sha(), sha256_bytes(b"one"))

    def test_state_survives_reopen(self):
        again = Promoter(self.dir / "champ")
        self.assertEqual(again.current_sha(), self.p.current_sha())
        self.assertEqual(again.stack(), self.p.stack())


if __name__ == "__main__":
    unittest.main()
