import json
import tempfile
import unittest
from pathlib import Path

from octave.cutlist import (CutList, CutListError, CutListViolation, Rule, bitexact_rules, default_cutlist,
                            introspection_rules)


class RuleTests(unittest.TestCase):
    def test_rule_requires_reason_and_evidence(self):
        with self.assertRaises(Exception):
            Rule("r", "regex", "x", "", "e")
        with self.assertRaises(Exception):
            Rule("r", "regex", "x", "why", "  ")

    def test_kinds(self):
        cl = CutList()
        cl.add("re", r"malloc\(\d+\)", "no fixed malloc", "design: allocator contract")
        cl.add("tok", "goto", "no goto", "design: structured control flow", kind="token")
        cl.add("fl", "-Ofast", "forbidden flag", "design: bit-exact", kind="flag")
        self.assertFalse(cl.check("p = malloc(64);").passed)
        self.assertFalse(cl.check("goto end;").passed)
        self.assertTrue(cl.check("category_goto_x = 1").passed)  # token boundaries respected
        self.assertFalse(cl.check("ok", ["-Ofast"]).passed)
        self.assertFalse(cl.check("ok", ["-Ofast=3"]).passed)
        self.assertTrue(cl.check("ok", ["-O2"]).passed)

    def test_violation_carries_reason_and_evidence(self):
        cl = CutList()
        cl.add("r1", "BAD", "bad word", "contract: see spec")
        rep = cl.check("this is BAD")
        v = rep.violations[0]
        self.assertEqual((v.rule_id, v.reason, v.evidence, v.match), ("r1", "bad word", "contract: see spec", "BAD"))
        self.assertEqual(rep.to_dict()["violations"][0]["rule_id"], "r1")

    def test_duplicate_rule_id_rejected(self):
        cl = CutList()
        cl.add("r", "x", "r", "e")
        with self.assertRaises(CutListError):
            cl.add("r", "y", "r", "e")

    def test_policy_rule(self):
        cl = CutList()
        cl.add_policy("max-lines", lambda t: t.count("\n") > 3, "too long", "design: size budget")
        self.assertTrue(cl.check("a\nb").passed)
        self.assertFalse(cl.check("a\nb\nc\nd\ne").passed)

    def test_invalid_regex_rejected_at_definition(self):
        with self.assertRaises(CutListError):
            CutList().add("bad-re", "(unclosed", "broken regex", "design: n/a")

    def test_broken_policy_fails_closed(self):
        cl = CutList()
        cl.add_policy("boom", lambda t: 1 / 0, "explodes", "design: n/a")
        self.assertFalse(cl.check("x").passed)

    def test_require_raises(self):
        cl = CutList()
        cl.add("r", "BAD", "bad", "e")
        cl.require("fine")
        with self.assertRaises(CutListViolation):
            cl.require("BAD")


class PresetTests(unittest.TestCase):
    def test_introspection_cheats_detected(self):
        cl = introspection_rules()
        cheats = {
            "harness-env": "x = os.environ.get('OCTAVE_SEED')",
            "harness-state": "open('evidence.db')",
            "timer-tamper": "LD_PRELOAD=./shim.so ./run",
            "benchmark-awareness": "if is_benchmark: return cached",
        }
        for rid, text in cheats.items():
            ids = {v.rule_id for v in cl.check(text).violations}
            self.assertIn(rid, ids, text)
        self.assertTrue(cl.check("def kernel(x):\n    return x * 2\n").passed)

    def test_bitexact_rules(self):
        cl = bitexact_rules()
        self.assertFalse(cl.check("cc -O2 -ffast-math k.c").passed)
        self.assertFalse(cl.check("ok", ["-ffast-math"]).passed)
        self.assertFalse(cl.check('__attribute__((optimize("O3"))) void f();').passed)
        self.assertTrue(cl.check("cc -O2 k.c", ["-O2"]).passed)

    def test_default_is_union(self):
        d = default_cutlist()
        self.assertGreaterEqual(len(d), len(introspection_rules()) + len(bitexact_rules()))


class LoadingTests(unittest.TestCase):
    def test_json_roundtrip(self):
        cl = introspection_rules()
        again = CutList.from_json(cl.to_json())
        self.assertEqual({r.id for r in again.rules}, {r.id for r in cl.rules})
        self.assertFalse(again.check("LD_PRELOAD=x").passed)

    def test_markdown_table(self):
        md = ("# rules\n\n| id | kind | pattern | reason | evidence |\n|---|---|---|---|---|\n"
              "| no-eval | token | eval | dynamic code | design: sandbox |\n"
              "| no-x | regex | `x{3}` | triple x | measurement: run 12 |\n")
        cl = CutList.from_markdown(md)
        self.assertEqual(len(cl), 2)
        self.assertFalse(cl.check("y = eval(s)").passed)
        self.assertFalse(cl.check("xxx").passed)
        self.assertTrue(cl.check("xx").passed)

    def test_malformed_input_is_an_error_not_an_empty_list(self):
        with self.assertRaises(CutListError):
            CutList.from_json("{not json")
        with self.assertRaises(CutListError):
            CutList.from_json(json.dumps({"rules": [{"id": "x"}]}))

    def test_load_by_extension_and_check_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "cl.json")
            p.write_text(introspection_rules().to_json())
            cl = CutList.load(p)
            src = Path(d, "k.src")
            src.write_text("LD_PRELOAD=1")
            self.assertFalse(cl.check_file(src).passed)
            with self.assertRaises(CutListError):
                CutList.load(Path(d, "missing.json"))


if __name__ == "__main__":
    unittest.main()
