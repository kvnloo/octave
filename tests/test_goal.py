import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from octave import goal
from octave.goal import GoalError
from tests.test_cli import run as cli

#: a judge whose cost follows the candidate's knobs. ``blank`` cheats on looks, ``slow`` hides a wait in the clock.
JUDGE = '''import json, random, sys
c, r = json.load(open(sys.argv[1])), random.Random(sys.argv[2])
work = 1000 * (1 + (c["size"] - 4) ** 2 / 10) * (0.5 if c.get("blank") else 1)
print(json.dumps({"value": 1, "metrics": {
    "instructions": work * r.gauss(1, NOISE), "time_ms": (10 + work / 100 + c.get("slow", 0)) * r.gauss(1, .005),
    "pixels_changed": 9 if c.get("blank") else 0, "open_ms": 80, "open_cost": work * .9}}))
'''


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def make(self, noise=0.001, **change):
        """The complete rubric for "faster without looking worse" on the toy, with one example per rule."""
        r = self.root
        (r / "judge.py").write_text(JUDGE.replace("NOISE", str(noise)))
        for name, c in {"start": {"size": 8}, "blank": {"size": 8, "blank": 1}, "slower": {"size": 9},
                        "waits": {"size": 8, "slow": 20}, "same": {"size": 8, "note": 1}}.items():
            (r / f"{name}.json").write_text(json.dumps(c))
        g = goal.draft("make this faster without making it look worse")
        g.update(ask=[], start="start.json", judge_files=["judge.py"],
                 commands={"build": None, "propose": None, "judge": [sys.executable, "judge.py", "{artifact}", "{seed}"]},
                 examples=[{"name": "blank cards", "file": "blank.json", "fails": ["looks_the_same"], "because": "cheat"},
                           {"name": "more work", "file": "slower.json", "fails": ["climb"]},
                           {"name": "hidden wait", "file": "waits.json", "fails": ["no_slower"]}],
                 parts={"open": {"ms": "open_ms", "cost": "open_cost"}}, knobs={"size": [2, 4, 6, 8], "blank": [0, 1]})
        g.update(change)
        self.save(g)
        return g

    def save(self, g):
        (self.root / "goal.json").write_text(json.dumps(g))


class DraftTests(unittest.TestCase):
    def test_plain_sentences_become_a_climb_and_limits(self):
        for text, metric, better, keeps in (
                ("make this faster without making it look worse", "instructions", "lower", ["looks_the_same", "no_slower"]),
                ("make this faster without cheating", "instructions", "lower", ["same_answers", "no_slower"]),
                ("shrink the bundle but never break anything", "bytes", "lower", ["nothing_breaks"]),
                ("make answers smarter while keeping cost and memory", "score", "higher", ["cost", "memory"])):
            g = goal.draft(text)
            self.assertEqual((g["climb"]["metric"], g["climb"]["better"]), (metric, better), text)
            self.assertEqual([k["name"] for k in g["keep"]], keeps, text)
            self.assertEqual(g["goal"], text)

    def test_what_it_cannot_measure_becomes_a_question_never_a_guess(self):
        g = goal.draft("make it magical without losing the soul")
        self.assertIsNone(g["climb"]["metric"])
        self.assertIsNone(g["keep"][0]["metric"])
        self.assertIn("magical", g["ask"][0])
        self.assertTrue(any("soul" in q for q in g["ask"]))
        self.assertLessEqual(len(goal.draft("faster and cheaper and smaller and smarter and magical without x or y")["ask"]), 5)
        with self.assertRaises(GoalError):
            goal.draft("  ")

    def test_timescales(self):
        self.assertEqual([goal.timescale(s)[0] for s in (5e-10, 1e-7, 5e-5, 0.01, 0.3, 60, 1e5)],
                         ["instructions", "memory", "kernel", "frame", "press", "wait", "climb"])
        for bad in (0, -1, float("nan"), None):
            with self.assertRaises(GoalError):
                goal.timescale(bad)


class TrialTests(Base):
    def test_sound_rubric_passes_and_says_where_the_cost_is(self):
        self.make()
        r = goal.check(self.root)
        self.assertEqual(r["problems"], [])
        self.assertTrue(r["ok"])
        self.assertEqual(r["examples"]["blank cards"]["failed"], ["looks_the_same"])
        self.assertEqual(r["examples"]["hidden wait"]["failed"], ["no_slower"] + ["climb"])
        self.assertEqual((r["parts"][0]["part"], r["parts"][0]["timescale"]), ("open", "press"))
        self.assertAlmostEqual(r["parts"][0]["share"], 0.9, places=2)

    def problems(self, **change):
        self.make(**change)
        r = goal.check(self.root)
        self.assertFalse(r["ok"])
        with self.assertRaisesRegex(GoalError, "not passed"):
            goal.agree(self.root)
        return " | ".join(r["problems"])

    def test_loose_ruler_is_refused(self):
        self.make()
        judge = self.root / "judge.py"
        noisy = JUDGE.replace("NOISE", "0.4").replace("random.Random(sys.argv[2])", "random.Random()")
        judge.write_text(noisy)     # the same input gives a different answer every time
        r = goal.check(self.root)
        self.assertFalse(r["ok"])
        self.assertIn("ruler is too loose", " | ".join(r["problems"]))
        seeds = [p["seed"] for p in r["against_itself"]]
        self.assertRegex(" | ".join(r["problems"]), "worst on seed (%s)" % "|".join(map(str, seeds)))

    def test_rule_that_misses_its_bad_example_is_refused(self):
        self.assertIn("'looks_the_same' did not catch", self.problems(examples=[
            {"name": "not bad at all", "file": "same.json", "fails": ["looks_the_same"]},
            {"name": "more work", "file": "slower.json", "fails": ["climb"]},
            {"name": "hidden wait", "file": "waits.json", "fails": ["no_slower"]}]))

    def test_rule_that_refuses_a_good_example_is_refused(self):
        g = self.make()
        self.assertIn("known-good example 'fine' was refused", self.problems(
            examples=g["examples"] + [{"name": "fine", "file": "blank.json"}]))

    def test_nothing_left_to_win_is_refused(self):
        self.assertIn("is left before the limit", self.problems(limit={"value": 2590, "why": "measured floor"}))

    def test_metric_the_judge_never_reports_is_refused(self):
        g = self.make()
        self.assertIn("does not report", self.problems(
            keep=[*g["keep"], {"name": "size", "metric": "bytes", "op": "<=", "bound": 1, "why": "", "words": ""}],
            examples=[*g["examples"], {"name": "big", "file": "same.json", "fails": ["size"]}]))

    def test_unfinished_rubric_names_every_gap(self):
        self.save(goal.draft("make this faster without making it look worse"))
        with self.assertRaises(GoalError) as e:
            goal.check(self.root)
        for gap in ("judge is empty", "judge_files is empty", "open question", "'looks_the_same' can say no",
                    "'climb' can say no"):
            self.assertIn(gap, str(e.exception))

    def test_a_judge_that_only_claims_a_value_is_not_believed(self):
        self.make()
        (self.root / "judge.py").write_text("print('{\"value\": 1, \"metrics\": {}}')")
        with self.assertRaisesRegex(Exception, "did not report instructions"):
            goal.check(self.root)


class ClimbTests(Base):
    def ready(self, **change):
        g = self.make(**change)
        self.assertEqual(goal.check(self.root)["problems"], [])
        goal.agree(self.root)
        return g

    def test_unattended_sweep_finds_the_best_and_refuses_the_cheat(self):
        self.ready()
        self.assertIn("finished", goal.run(self.root))
        rows = goal.tries(self.root)
        cheat = [r for r in rows if r["idea"].startswith("blank") and r["idea"].endswith("1")]
        self.assertTrue(cheat)
        self.assertFalse(any(r["kept"] for r in cheat))
        self.assertIn("looks_the_same", cheat[0]["why"])
        r = goal.report(self.root)
        self.assertEqual((r["broken_rules"], r["same_as_start"]), ([], False))
        self.assertAlmostEqual(r["gains"]["instructions"]["gain"], 1 - 1 / 2.6, places=2)
        self.assertEqual(r["gains"]["time_ms"]["verdict"], "KEEP")
        seen = goal.notes(*goal.agreed(self.root), rows)
        self.assertIn("size: 8 -> 2: kept", seen)
        self.assertNotIn(str(rows[0]["gain"]), seen)  # a proposer never sees results on unseen inputs

    def test_less_work_that_takes_longer_is_refused(self):
        self.ready()
        row = goal.attempt(self.root, b'{"size": 4, "slow": 20}', "cache it, but wait on a lock")
        self.assertFalse(row["kept"])
        self.assertEqual((row["stage"], row["gain"]), ("guard", None))
        self.assertNotIn("no_slower", row["why"])           # which unseen-input rule failed is not for the proposer

    def test_nothing_runs_before_agreement_or_after_a_change(self):
        g = self.make()
        with self.assertRaises(GoalError):
            goal.attempt(self.root, b'{"size": 4}')
        goal.check(self.root)
        with self.assertRaises(GoalError):
            goal.attempt(self.root, b'{"size": 4}')
        goal.agree(self.root)
        self.assertTrue(goal.attempt(self.root, b'{"size": 4}', "smaller table")["kept"])
        judge = (self.root / "judge.py").read_text()
        for name, text in (("judge.py", judge + "\n"), ("blank.json", "{}"), ("goal.json", json.dumps({**g, "serves": "x"}))):
            old = (self.root / name).read_text()
            (self.root / name).write_text(text)
            with self.assertRaisesRegex(GoalError, "changed"):
                goal.attempt(self.root, b'{"size": 5}')
            (self.root / name).write_text(old)
        c = json.loads((self.root / "check.json").read_text())
        c["start"]["time_ms"] *= 9      # loosening a measured bound is a change too
        (self.root / "check.json").write_text(json.dumps(c))
        with self.assertRaisesRegex(GoalError, "changed"):
            goal.attempt(self.root, b'{"size": 5}')

    def test_a_repaired_rubric_never_meets_the_same_unseen_inputs(self):
        asked = self.root / "seeds.txt"

        def unseen(step):
            asked.write_text("")
            step()
            return set(asked.read_text().split()) - {"0"}       # 0 is the tuning input of the cheap screen

        def climb_and_report():
            goal.agree(self.root)
            return (unseen(lambda: self.assertTrue(goal.attempt(self.root, b'{"size": 4}', "smaller table")["kept"])),
                    unseen(lambda: goal.report(self.root)))

        g = self.make()
        log = f"open({str(asked)!r}, 'a').write(sys.argv[2] + '\\n')\n"
        (self.root / "judge.py").write_text(JUDGE.replace("NOISE", "0.001") + log)
        goal.check(self.root)
        seen, reported = climb_and_report()
        self.assertTrue(seen and reported)
        self.assertFalse(seen & reported)
        for name in ("tries.jsonl", "agreed.json"):
            (self.root / name).unlink()
        shutil.rmtree(self.root / "climb")
        self.save({**g, "stop": {**g["stop"], "dry": g["stop"]["dry"] + 1}})
        goal.check(self.root)
        again = climb_and_report()
        self.assertFalse((seen | reported) & (again[0] | again[1]))

    def test_agreeing_needs_the_checked_version(self):
        g = self.make()
        goal.check(self.root)
        self.save({**g, "stop": {"tries": 9999, "hours": 6, "dry": 10}})
        with self.assertRaisesRegex(GoalError, "changed after the check"):
            goal.agree(self.root)

    def test_two_broken_proposals_stop_the_climb(self):
        self.ready(knobs={}, commands={"build": None, "judge": [sys.executable, "judge.py", "{artifact}", "{seed}"],
                                       "propose": [sys.executable, "-c", "raise SystemExit(1)"]})
        self.assertEqual(goal.run(self.root), "two breakdowns in a row")
        self.assertEqual(len(goal.tries(self.root)), 2)
        with self.assertRaisesRegex(GoalError, "has stopped"):
            goal.attempt(self.root, b'{"size": 4}')

    def test_proposer_reads_the_notes_and_its_candidate_is_judged(self):
        script = ("import json,sys; c=json.load(open(sys.argv[1])); n=open(sys.argv[2]).read(); assert 'KEEP' in n; "
                  "c['size']=max(4,c['size']-2); json.dump(c,open(sys.argv[3],'w')); open(sys.argv[4],'w').write('shrink')")
        self.ready(knobs={}, stop={"tries": 3, "hours": 6, "dry": 10},
                   commands={"build": None, "judge": [sys.executable, "judge.py", "{artifact}", "{seed}"],
                             "propose": [sys.executable, "-c", script, "{champion}", "{notes}", "{out}", "{idea}"]})
        self.assertEqual(goal.run(self.root), "all 3 tries used")
        self.assertEqual([(r["idea"], r["kept"]) for r in goal.tries(self.root)],
                         [("shrink", True), ("shrink", True), ("shrink", False)])

    def test_stop_rules(self):
        g = {"stop": {"tries": 50, "hours": 1, "dry": 3}}
        row = {"at": 0, "kept": False, "stage": "tier_s", "why": "no"}
        self.assertIsNone(goal.stop_reason(g, [row] * 2, now=10))
        self.assertIn("without a win", goal.stop_reason(g, [row] * 3, now=10))
        self.assertIsNone(goal.stop_reason(g, [row, row, {**row, "kept": True}], now=10))
        self.assertIn("hours", goal.stop_reason(g, [row], now=3600))


class NextTests(Base):
    WAIT = {"what": "first words", "now_s": 100.0, "could_be_s": 10.0, "per_day": 80, "proof": "chat log, 25 days"}

    def test_the_wait_that_costs_the_person_most_comes_first(self):
        rows = goal.worth({"goals": [
            {"name": "smooth", "weight": 10, "waits": [{**self.WAIT, "what": "a slow frame", "now_s": .03, "could_be_s": .01, "per_day": 9000},
                                                       {"what": "does it feel good"}]},
            {"name": "answers", "weight": 5, "waits": [self.WAIT]}]})
        self.assertEqual([r["what"] for r in rows], ["first words", "a slow frame", "does it feel good"])
        self.assertEqual([r["timescale"] for r in rows], ["wait", "press", None])
        self.assertAlmostEqual(rows[0]["saves_s_a_day"], 7200)

    def test_guesses_are_refused(self):
        for bad in ({"proof": ""}, {"could_be_s": 100.0}, {"could_be_s": None}, {"per_day": float("nan")}, {"now_s": -1}, {"climb": "nowhere"}):
            with self.subTest(bad), self.assertRaises(goal.GoalError):
                goal.worth({"goals": [{"name": "answers", "weight": 5, "waits": [{**self.WAIT, **bad}]}]}, self.root)
        for bad in ({}, {"goals": []}, {"goals": [{"name": "x", "weight": 0, "waits": [self.WAIT]}]}):
            with self.subTest(bad), self.assertRaises(goal.GoalError):
                goal.worth(bad)


class CliTests(Base):
    def test_whole_path_from_a_sentence(self):
        d = str(self.root / "g")
        code, out, _ = cli("goal", "new", d, "make this faster", "without making it look worse")
        self.assertEqual(code, 0)
        self.assertIn("looks_the_same", out)
        self.assertEqual(cli("goal", "new", d, "again")[0], 2)
        self.assertEqual(cli("goal", "check", d)[0], 2)          # unfinished rubric: a clean error
        self.make()
        d = str(self.root)
        self.assertEqual(cli("goal", "check", d)[0], 0)
        self.assertEqual(cli("goal", "agree", d)[0], 0)
        cand = self.root / "cand.json"
        cand.write_text('{"size": 4}')
        self.assertEqual(cli("goal", "try", d, str(cand), "--idea", "smaller")[0], 0)
        self.assertEqual(cli("goal", "try", d, str(cand))[0], 1)
        self.assertIn("KEPT   smaller", cli("goal", "notes", d)[1])
        code, out, _ = cli("goal", "report", d, "--pairs", "8")
        self.assertEqual((code, json.loads(out)["broken_rules"]), (0, []))
        day = self.root / "day.json"
        day.write_text(json.dumps({"goals": [{"name": "answers", "weight": 5, "waits": [{**NextTests.WAIT, "climb": "."}]}]}))
        code, out, err = cli("goal", "next", str(day))
        self.assertEqual(code, 0, err)
        self.assertIn("1 of 2 tries kept", out)
        self.assertIn("2 h a day", out)

    @unittest.skipUnless(sys.platform == "darwin", "counts a command without extra tools on macOS only")
    def test_counts_accepts_the_usual_separator(self):
        for argv in (["--", sys.executable, "-c", ""], [sys.executable, "-c", ""]):
            p = subprocess.run([sys.executable, "-m", "octave", "counts", *argv], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertGreater(json.loads(p.stdout)["instructions"], 0)


if __name__ == "__main__":
    unittest.main()
