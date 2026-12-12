import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

from octave.adapter import (CommandProposer, CommandTargetAdapter, EvaluationError, InMemoryTargetAdapter,
                            Measurement, PerturbProposer, TargetAdapter, parse_json_line)
from octave.archive import Axis
from octave.timescales import DEFAULT_LADDER

PY = sys.executable


class InMemoryTests(unittest.TestCase):
    def test_satisfies_protocol(self):
        self.assertIsInstance(InMemoryTargetAdapter(), TargetAdapter)

    def test_build_roundtrip_and_validation(self):
        a = InMemoryTargetAdapter()
        r = a.build(b"[1, 2.5]")
        self.assertTrue(r.ok)
        self.assertEqual(InMemoryTargetAdapter.decode(r.artifact), [1.0, 2.5])
        for bad in (b"not json", b"[]", b'["x"]', b"{}", b"[NaN]"):
            self.assertFalse(a.build(bad).ok, bad)

    def test_tier_s_is_deterministic_and_directional(self):
        a = InMemoryTargetAdapter()
        far, near = a.build(b"[0,0]").artifact, a.build(b"[3,3]").artifact
        self.assertEqual(a.eval_tier_s(far).value, a.eval_tier_s(far).value)
        self.assertLess(a.eval_tier_s(near).value, a.eval_tier_s(far).value)

    def test_tier_b_noise_is_seeded_with_shared_component(self):
        a = InMemoryTargetAdapter(noise=0.5, own_noise=0.0)
        x, y = a.build(b"[0,0]").artifact, a.build(b"[1,1]").artifact
        self.assertEqual(a.eval_tier_b(x, 5).value, a.eval_tier_b(x, 5).value)
        self.assertNotEqual(a.eval_tier_b(x, 5).value, a.eval_tier_b(x, 6).value)
        gap = lambda s: a.eval_tier_b(x, s).value - a.eval_tier_b(y, s).value  # noqa: E731
        self.assertAlmostEqual(gap(5), gap(6))  # CRN: shared noise cancels in the pair

    def test_bad_artifact_fails_closed(self):
        a = InMemoryTargetAdapter()
        self.assertFalse(a.eval_tier_s(b"junk").ok)
        with self.assertRaises(EvaluationError):
            a.eval_tier_b(b"junk", 1).require()

    def test_measurement_require(self):
        with self.assertRaises(EvaluationError):
            Measurement(True, float("nan")).require()
        self.assertEqual(Measurement(True, 2.0).require(), 2.0)

    def test_perturb_proposer_widens_with_octave(self):
        base = InMemoryTargetAdapter.encode([0.0] * 50)
        small = PerturbProposer(seed=1)(base, 0, DEFAULT_LADDER.get("O1_MICRO"))
        big = PerturbProposer(seed=1)(base, 0, DEFAULT_LADDER.get("O3_MACRO"))
        spread = lambda b: max(abs(v) for v in InMemoryTargetAdapter.decode(b))  # noqa: E731
        self.assertGreater(spread(big), 2 * spread(small))


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def script(self, name, body):
        p = self.dir / name
        p.write_text(body)
        return str(p)

    def bench(self, body):
        return self.script("bench.py", body)

    def adapter(self, s_body, b_body=None, **kw):
        s = self.bench(s_body)
        b = self.script("benchb.py", b_body or s_body)
        return CommandTargetAdapter(tier_s=[PY, s, "{artifact}"], tier_b=[PY, b, "{artifact}", "{seed}"], **kw)

    GOOD = ("import sys, json\nprint('noise line')\n"
            "print(json.dumps({'value': len(open(sys.argv[1],'rb').read()) * 1.5, 'descriptor': {'target': 'a'}}))\n")

    def test_json_last_line_contract(self):
        self.assertEqual(parse_json_line("x\n\n{\"value\": 1}\n\n"), {"value": 1})
        with self.assertRaises(ValueError):
            parse_json_line("")
        with self.assertRaises(ValueError):
            parse_json_line("[1]")

    def test_measure_roundtrip(self):
        a = self.adapter(self.GOOD)
        m = a.eval_tier_s(b"abcd")
        self.assertTrue(m.ok)
        self.assertEqual(m.value, 6.0)
        self.assertEqual(a.eval_tier_b(b"ab", 9).value, 3.0)
        self.assertEqual(a.descriptor(b"ab", m)["target"], "a")

    def test_failures_are_fail_closed(self):
        cases = {
            "nonzero": "import sys; sys.exit(3)",
            "no json": "print('hello')",
            "missing value": "import json; print(json.dumps({'x': 1}))",
            "nan": "print('{\"value\": NaN}')",
            "ok false": "import json; print(json.dumps({'value': 1, 'ok': False}))",
            "string value": "import json; print(json.dumps({'value': 'fast'}))",
        }
        for name, body in cases.items():
            self.assertFalse(self.adapter(body).eval_tier_s(b"x").ok, name)

    def test_timeout_and_missing_binary(self):
        a = self.adapter("import time; time.sleep(5)", timeout_s=0.3)
        self.assertFalse(a.eval_tier_s(b"x").ok)
        b = CommandTargetAdapter(tier_s=["/nonexistent/bench", "{artifact}"], tier_b=["/nonexistent/bench"])
        self.assertFalse(b.eval_tier_s(b"x").ok)

    def test_build_command(self):
        build = self.script("build.py", "import sys\nopen(sys.argv[2],'wb').write(open(sys.argv[1],'rb').read().upper())\n")
        a = CommandTargetAdapter(tier_s=[PY, self.bench(self.GOOD), "{artifact}"], tier_b=[PY, self.bench(self.GOOD)],
                                 build=[PY, build, "{src}", "{out}"])
        r = a.build(b"abc")
        self.assertTrue(r.ok)
        self.assertEqual(r.artifact, b"ABC")
        failing = CommandTargetAdapter(tier_s=["x"], tier_b=["x"], build=[PY, "-c", "import sys; sys.exit(1)"])
        self.assertFalse(failing.build(b"abc").ok)

    def test_no_shell_interpolation(self):
        marker = self.dir / "pwned"
        a = self.adapter(self.GOOD)
        a.eval_tier_s(f"; touch {marker}".encode())
        self.assertFalse(marker.exists())

    def test_inspect_source_carries_flags(self):
        a = self.adapter(self.GOOD, flags=["-O2"])
        i = a.inspect_source(b"code")
        self.assertEqual((i.text, i.flags), ("code", ("-O2",)))

    def test_command_proposer(self):
        prop = self.script("prop.py", "import sys\nopen(sys.argv[2],'wb').write(open(sys.argv[1],'rb').read()+b'!')\n")
        p = CommandProposer([PY, prop, "{champion}", "{out}"])
        self.assertEqual(p(b"base", 0, DEFAULT_LADDER.get("O1_MICRO")), b"base!")
        self.assertIsNone(CommandProposer([PY, "-c", "import sys; sys.exit(1)"])(b"x", 0, DEFAULT_LADDER.get("O1_MICRO")))
        self.assertIsNone(CommandProposer(["/nonexistent/x"])(b"x", 0, DEFAULT_LADDER.get("O1_MICRO")))


if __name__ == "__main__":
    unittest.main()
