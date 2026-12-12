import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from octave.cli import main

ROOT = Path(__file__).resolve().parent.parent


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.work = str(self.dir / "w")

    def test_demo_lifecycle(self):
        code, out, _ = run("init", self.work, "--demo")
        self.assertEqual(code, 0)
        champ0 = json.loads(out)["champion"]
        code, out, _ = run("run", self.work, "-n", "15")
        self.assertEqual(code, 0)
        res = json.loads(out)
        self.assertEqual(res["iterations"], 15)
        self.assertGreater(res["promoted"], 0)
        code, out, _ = run("status", self.work)
        st = json.loads(out)
        self.assertEqual(code, 0)
        self.assertEqual(st["promotions"][0], champ0)
        self.assertEqual(st["champion"], st["promotions"][-1])
        code, out, _ = run("rollback", self.work)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["champion"], st["promotions"][-2])
        self.assertEqual(json.loads(run("status", self.work)[1])["champion"], st["promotions"][-2])

    def test_config_constraints_are_loaded_and_bad_ones_are_a_clean_error(self):
        self.assertEqual(run("init", self.work, "--demo")[0], 0)
        cfg = Path(self.work, "octave.json")
        c = json.loads(cfg.read_text())
        c["constraints"] = [{"preset": "kernel", "params": {"p99_ms": 2.0}}]
        cfg.write_text(json.dumps(c))
        from octave.cli import build
        eng, _ = build(Path(self.work))
        with eng:
            self.assertEqual([s.name for s in eng.constraints], ["p99_latency", "memory", "mismatches"])
            self.assertEqual(eng.constraints[0].bound, 2.0)
        c["constraints"] = [{"preset": "nope"}]
        cfg.write_text(json.dumps(c))
        code, _, err = run("status", self.work)
        self.assertEqual(code, 2)
        self.assertIn("error", err)

    def test_init_refuses_to_overwrite(self):
        self.assertEqual(run("init", self.work, "--demo")[0], 0)
        code, _, err = run("init", self.work, "--demo")
        self.assertEqual(code, 2)
        self.assertIn("already exists", err)

    def test_init_without_baseline_writes_template_only(self):
        code, out, _ = run("init", self.work)
        self.assertEqual(code, 0)
        self.assertFalse(json.loads(out)["started"])
        self.assertTrue((Path(self.work) / "octave.json").exists())
        self.assertTrue((Path(self.work) / "cutlist.json").exists())
        code, _, err = run("run", self.work)
        self.assertEqual(code, 2)

    def test_check_exit_codes(self):
        good, bad = self.dir / "good.src", self.dir / "bad.src"
        good.write_text("def f(x):\n    return x + 1\n")
        bad.write_text("cc -ffast-math k.c")
        self.assertEqual(run("check", str(good))[0], 0)
        code, out, _ = run("check", str(bad))
        self.assertEqual(code, 1)
        self.assertFalse(json.loads(out)["passed"])
        self.assertEqual(run("check", str(good), "--flag=-ffast-math")[0], 1)
        self.assertEqual(run("check", str(self.dir / "missing"))[0], 1)  # unreadable source fails closed

    def test_custom_cutlist_file(self):
        cl = self.dir / "c.md"
        cl.write_text("| id | kind | pattern | reason | evidence |\n|---|---|---|---|---|\n"
                      "| no-tabs | regex | `\\t` | tabs banned | design: style |\n")
        src = self.dir / "s.src"
        src.write_text("a\tb")
        self.assertEqual(run("check", str(src), "--cutlist", str(cl))[0], 1)

    def test_status_on_missing_dir_is_a_clean_error(self):
        code, _, err = run("status", str(self.dir / "nope"))
        self.assertEqual(code, 2)
        self.assertIn("octave: error", err)

    def test_module_entrypoint(self):
        p = subprocess.run([sys.executable, "-m", "octave", "init", self.work, "--demo"], cwd=ROOT,
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        p = subprocess.run([sys.executable, "-m", "octave", "status", self.work], cwd=ROOT,
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0)
        self.assertIn("champion", json.loads(p.stdout))
        p = subprocess.run([sys.executable, "-m", "octave"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)


if __name__ == "__main__":
    unittest.main()
