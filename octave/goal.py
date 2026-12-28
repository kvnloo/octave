"""A goal in plain English -> a rubric two people agree once -> a climb that runs by itself.

``draft`` reads "make this faster without making it look worse" and writes ``goal.json``: what to climb, what must
not get worse, and the few questions only the person can answer. ``check`` then puts the *rubric* on trial: is the
ruler quiet enough, does every "must not" catch a known-bad example, can it say yes, how much is there to win and
at which timescale. ``agree`` locks the rubric, the judge's files and the measured bounds under one hash.
After that :func:`attempt` and :func:`run` need no person: a changed judge, a used-up budget or two breakdowns
in a row stop the climb, and :func:`report` measures the result against the start on inputs nobody has seen.

The rubric holds hard limits joined by AND, never a weighted score: a gain cannot buy its way past a "must not".
"""
from __future__ import annotations

import json
import math
import re
import statistics
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable, Sequence

from ._canon import canon_json, sha256_text
from .adapter import CommandTargetAdapter, EvaluationError, Measurement
from .admission import sha256_bytes, sha256_file
from .archive import FunnelConfig, holdout_seeds
from .cutlist import CutList, introspection_rules
from .engine import OctaveEngine, StepResult
from .evidence import KEEP, decide, decide_sequential
from .guards import ConstraintSpec, evaluate_guards


class GoalError(Exception):
    """The goal is incomplete, unproven, or no longer the one that was agreed."""


#: what people say -> what a bench can measure. (words, metric, better, confirm on)
WANTS = (
    (r"fast|quick|speed|snap|instant|latency|slow|lag|smooth", "instructions", "lower", "time_ms"),
    (r"small|shrink|slim|lean|bundle", "bytes", "lower", None),
    (r"\bmemory|\bram\b", "peak_bytes", "lower", None),
    (r"cheap|\bcosts?\b|token|spend", "cost_usd", "lower", None),
    (r"battery|energy|cool|\bpower\b|watt", "energy_nj", "lower", None),
    (r"better|smart|accura|quality|correct|reliab", "score", "higher", None),
)
#: (words, rule name, metric, limit, why)
HOLDS = (
    (r"look|ugl|visual|design|pretty|blur|pixel|style", "looks_the_same", "pixels_changed", {"bound": 0},
     "compared with the frozen original, so many small changes cannot add up"),
    (r"cheat|fak|gam(e|ing)|shortcut|trick|hack", "same_answers", "outputs_changed", {"bound": 0},
     "on inputs the climb has never seen; the judge runs outside the candidate"),
    (r"break|bug|regress|behav|work|correct|accura|quality|wrong|result|function", "nothing_breaks", "failures",
     {"bound": 0}, "every check that passes today must still pass"),
    (r"memory|\bram\b", "memory", "peak_bytes", {"vs_start": 1.02}, "a speedup must not be paid for in memory"),
    (r"slow|lag|latency|speed", "no_slower", "time_ms", {"vs_champion": 1.05}, "measured side by side"),
    (r"big|bloat|size|bundle", "size", "bytes", {"vs_start": 1.0}, "shipped size must not grow"),
    (r"cost|spend|token|money|expens", "cost", "cost_usd", {"vs_start": 1.0}, "cost must not grow"),
)
_SPLIT = re.compile(r"\b(?:without|but\s+(?:don'?t|do\s+not|never|keep|not)|while\s+keeping|as\s+long\s+as|"
                    r"and\s+(?:don'?t|do\s+not|never)|never|(?:,\s*)no)\b", re.I)

#: upper edge in seconds of one occurrence -> which limit of the machine (or the person) rules there
TIMESCALES = (
    (1e-9, "instructions", "how many instructions, and how many can run side by side"),
    (2e-7, "memory", "cache misses and trips to RAM"),
    (1e-4, "kernel", "page faults, system calls, locks, SSD reads"),
    (0.0167, "frame", "one screen refresh: layout, paint, GPU"),
    (1.0, "press", "what a hand notices between a press and the answer"),
    (600.0, "wait", "downloads, builds, start-up, one test run"),
    (math.inf, "climb", "the experiment loop itself"),
)
_TARGETS = ("bound", "vs_start", "vs_champion")
_NAME = {"goal": "goal.json", "check": "check.json", "lock": "agreed.json", "tries": "tries.jsonl"}


def timescale(seconds: float) -> tuple[str, str]:
    """``(name, what limits it)`` for something that takes ``seconds`` each time it happens."""
    if not (isinstance(seconds, (int, float)) and math.isfinite(seconds) and seconds > 0):
        raise GoalError("a timescale needs a positive number of seconds")
    return next((n, lim) for edge, n, lim in TIMESCALES if seconds <= edge)


# -------------------------------------------------------------------- draft
def draft(words: str) -> dict:
    """Turn one sentence into an unproven rubric. No model: known words map to known measures, the rest are asked."""
    words = " ".join(words.split())
    if not words:
        raise GoalError("say the goal in a sentence")
    head, *tail = _SPLIT.split(words)
    wants = [w.strip(" ,.") for w in re.split(r"\band\b|,", head) if w.strip(" ,.")]
    holds = [h.strip(" ,.") for t in tail for h in re.split(r"\b(?:or|and)\b|,", t) if h.strip(" ,.")]
    climb, keep, ask = None, [], []

    def hold(text: str, name: str, metric: str, limit: dict, why: str) -> None:
        if name not in {k["name"] for k in keep}:
            keep.append({"name": name, "words": text, "metric": metric, "op": "<=", **limit, "why": why})
    for w in wants:
        hit = next((r for r in WANTS if re.search(r[0], w, re.I)), None)
        if hit and climb is None:
            climb = {"words": w, "metric": hit[1], "better": hit[2], "confirm": hit[3], "least": 0.02}
        elif hit:
            hold(w, f"{hit[1]}_too", hit[1], {"vs_start": 1.0}, "asked for as well, so it may not get worse")
            ask.append(f"If \"{climb['words']}\" and \"{w}\" pull apart, which one wins?")
    if climb is None:
        climb = {"words": head.strip(" ,."), "metric": None, "better": None, "confirm": None, "least": 0.02}
        ask.append(f"What number would go up or down if \"{climb['words']}\" came true?")
    for h in holds:
        hit = next((r for r in HOLDS if re.search(r[0], h, re.I)), None)
        if hit:
            hold(h, *hit[1:])
        else:
            keep.append({"name": re.sub(r"\W+", "_", h.lower()).strip("_"), "words": h, "metric": None, "op": "<=",
                         "bound": 0, "why": ""})
            ask.append(f"Show me one example of \"{h}\" and one that is fine. What tells them apart?")
    if climb["metric"] == "score":
        ask.append("Show me three good results and three bad ones.")
    if climb["confirm"]:  # fewer instructions is a means; the clock is what a person feels
        hold(climb["words"], "no_slower", climb["confirm"], {"vs_champion": 1.05},
             "work counts steer; the clock, measured side by side, must agree")
    ask.append(f"Which moment matters most for \"{climb['words']}\": what do you do, on which device?")
    ask.append("What is the smallest gain worth having? (default 2%)")
    return {"goal": words, "serves": "", "climb": climb, "keep": keep, "examples": [],
            "commands": {"build": None, "judge": None, "propose": None}, "judge_files": [], "start": None,
            "limit": {"value": None, "why": ""}, "parts": {}, "knobs": {},
            "stop": {"tries": 40, "hours": 6, "dry": 10}, "ask": ask[:5]}


# ---------------------------------------------------------------- load / lock
def _read(root: Path, kind: str) -> dict:
    try:
        obj = json.loads((root / _NAME[kind]).read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise GoalError(f"cannot read {_NAME[kind]} ({type(e).__name__})") from None
    if not isinstance(obj, dict):
        raise GoalError(f"{_NAME[kind]} must hold a JSON object")
    return obj


def _write(root: Path, kind: str, obj: dict) -> None:
    (root / _NAME[kind]).write_text(json.dumps(obj, indent=2) + "\n")


def missing(goal: dict, root: Path) -> list[str]:
    """Everything that still stops this from being a rubric, in words. Empty means ready to be put on trial."""
    out: list[str] = []
    c, keep, ex = goal.get("climb") or {}, goal.get("keep") or [], goal.get("examples") or []
    if not c.get("metric") or c.get("better") not in ("lower", "higher"):
        out.append(f"nothing measures \"{c.get('words', 'the goal')}\" yet")
    least = c.get("least")
    if isinstance(least, bool) or not isinstance(least, (int, float)) or not 0 < least < 1:
        out.append("climb.least must be a fraction between 0 and 1 (0.02 = 2%)")
    if not (goal.get("commands") or {}).get("judge"):
        out.append("commands.judge is empty: nothing runs the measurement")
    if not goal.get("judge_files"):
        out.append("judge_files is empty: list the files that decide, so nobody can edit them during the climb")
    if goal.get("ask"):
        out.append(f"{len(goal['ask'])} open question(s): " + " / ".join(goal["ask"]))
    names = [k.get("name") for k in keep]
    if len(set(names)) != len(names) or "climb" in names:
        out.append("every keep rule needs its own name (and not 'climb')")
    for k in keep:
        if not k.get("metric"):
            out.append(f"nothing measures \"{k.get('words')}\" yet")
        if sum(t in k for t in _TARGETS) != 1:
            out.append(f"{k.get('name')}: give exactly one of {', '.join(_TARGETS)}")
    caught = {n for e in ex for n in e.get("fails", ())}
    for n in [*names, "climb"]:
        if n not in caught:
            what = "a slower/worse version" if n == "climb" else "a known-bad version"
            out.append(f"no example proves that '{n}' can say no: add {what} with \"fails\": [\"{n}\"]")
    for f in [goal.get("start"), *goal.get("judge_files", ()), *(e.get("file") for e in ex)]:
        if not f or not (root / f).is_file():
            out.append(f"file not found: {f or 'start'}")
    return out


def digest(goal: dict, root: Path) -> str:
    """One hash over the rubric, the start, the examples and every file that decides."""
    files = {f: sha256_file(root / f) for f in sorted({goal["start"], *goal["judge_files"],
                                                       *(e["file"] for e in goal["examples"])})}
    return sha256_text(canon_json({"goal": goal, "files": files}))


class GoalTarget(CommandTargetAdapter):
    """A command target whose climbed number is always the metric the rubric names, never a separate claim."""

    def _measure(self, argv, artifact, seed, **extra) -> Measurement:
        m = super()._measure(argv, artifact, seed, **extra)
        v = m.metrics.get(self.metric)
        if not m.ok or v is None or not math.isfinite(v):
            return Measurement(False, detail=m.detail or f"the judge did not report {self.metric}")
        return Measurement(True, v, m.descriptor, metrics=dict(m.metrics))


def target(goal: dict, root: Path) -> GoalTarget:
    cmd = goal["commands"]
    return GoalTarget(tier_s=cmd["judge"], tier_b=cmd["judge"], build=cmd.get("build"), metric=goal["climb"]["metric"],
                      lower_is_better=goal["climb"]["better"] == "lower", cwd=str(root),
                      src_suffix=Path(goal["start"]).suffix or ".src", timeout_s=float(cmd.get("timeout_s", 300)))


def limits(goal: dict, start: dict) -> list[ConstraintSpec]:
    """The "must not" list as hard guards. ``vs_start`` is frozen to a number once, so it cannot drift."""
    out = []
    for k in goal["keep"]:
        if "vs_champion" in k:
            out.append(ConstraintSpec(k["name"], f"{k['metric']}_vs_champion", k["op"], k["vs_champion"], agg="mean"))
            continue
        if "vs_start" in k and k["metric"] not in start:
            raise GoalError(f"{k['name']}: the judge does not report {k['metric']}")
        bound = k["bound"] if "bound" in k else k["vs_start"] * start[k["metric"]]
        out.append(ConstraintSpec(k["name"], k["metric"], k["op"], bound, split="tier_s"))
        out.append(ConstraintSpec(f"{k['name']} (fresh inputs)", k["metric"], k["op"], bound))
    floor = (goal.get("limit") or {}).get("value")
    if floor is not None:
        op = ">=" if goal["climb"]["better"] == "lower" else "<="
        out.append(ConstraintSpec("possible", goal["climb"]["metric"], op, floor))
    return out


# -------------------------------------------------------------------- check
def _runs(t: GoalTarget, artifact: bytes, seeds: Sequence[int]) -> list[dict]:
    out = []
    for s in seeds:
        m = t.eval_tier_b(artifact, s)
        m.require()
        out.append(dict(m.metrics))
    return out


def _built(t: GoalTarget, source: bytes, what: str) -> bytes:
    b = t.build(source)
    if not b.ok:
        raise GoalError(f"{what} does not build: {b.log[-200:]}")
    return b.artifact


def _gain(a: float, b: float, better: str) -> float:
    return ((a - b) if better == "lower" else (b - a)) / abs(a)


def _mean(rows: Sequence[dict], key: str) -> float:
    return statistics.fmean(r[key] for r in rows)


def funnel(goal: dict, sigma: float) -> FunnelConfig:
    """Prove at least half the gain worth having, on fresh inputs, with one error budget for the whole climb."""
    least = goal["climb"]["least"]
    return FunnelConfig(rule="sequential", min_effect=least / 2, target_effect=least, sigma=sigma,
                        screen_gain=least / 2, budget=max(1, int(goal["stop"]["tries"])),
                        max_pairs=int(goal["stop"].get("pairs", 60)))


def _pairs_needed(cfg: FunnelConfig) -> int | None:
    """Pairs until a gain of exactly ``target_effect`` with the measured spread would be kept; None = never."""
    n = iter(range(10 ** 9))
    d = decide_sequential(lambda: cfg.target_effect + (cfg.sigma if next(n) % 2 else -cfg.sigma),
                          alpha=cfg.alpha / cfg.budget, min_effect=cfg.min_effect, target_effect=cfg.target_effect,
                          sigma=cfg.sigma, max_pairs=cfg.max_pairs, n_boot=100)
    return d.n if d.verdict == KEEP else None


def _map(goal: dict, start: dict) -> list[dict]:
    """Where the cost is, by part: how long one occurrence takes, what limits that scale, and the most it can give."""
    rows = []
    total = start[goal["climb"]["metric"]]
    for name, p in goal["parts"].items():
        try:
            each, share = start[p["ms"]] / 1000 / p.get("count", 1), start[p["cost"]] / total
        except KeyError as e:
            raise GoalError(f"part {name!r}: the judge does not report {e.args[0]}") from None
        scale, limit = timescale(each)
        rows.append({"part": name, "times": p.get("count", 1), "each_s": each, "timescale": scale, "limited_by": limit,
                     "share": share})
    return sorted(rows, key=lambda r: -r["share"])


def check(root: str | Path, *, pairs: int = 6, say: Callable[[str], None] = lambda s: None) -> dict:
    """Put the rubric on trial and write ``check.json``. ``ok`` is True only when it earned trust."""
    root = Path(root)
    goal = _read(root, "goal")
    gaps = missing(goal, root)
    if gaps:
        raise GoalError("not ready:\n  - " + "\n  - ".join(gaps))
    d = digest(goal, root)
    t, c, problems = target(goal, root), goal["climb"], []
    metric, least = c["metric"], c["least"]
    source = (root / goal["start"]).read_bytes()
    art = _built(t, source, "the start")
    # 1. the same thing against itself: how much does the ruler move on its own?
    seeds = holdout_seeds(1, pairs + 3)     # not the campaign's seeds (master 0)
    say(f"measuring the start against itself, {pairs} pairs")
    t0 = time.monotonic()
    a, b = [], []
    for i, s in enumerate(seeds[:pairs]):
        for arm in ((a, b) if i % 2 else (b, a)):
            arm.extend(_runs(t, art, [s]))
    each_s = (time.monotonic() - t0) / (2 * pairs)
    keys = set.intersection(*(set(r) for r in a + b))
    start = {k: _mean(a + b, k) for k in sorted(keys)}
    if not start[metric]:
        raise GoalError(f"{metric} is 0 for the start: nothing to climb")
    diffs = [_gain(x[metric], y[metric], c["better"]) for x, y in zip(a, b)]
    sigma = statistics.stdev(diffs)
    cfg = funnel(goal, sigma)
    need = _pairs_needed(cfg)
    itself = [{"seed": s, "first": x, "second": y} for s, x, y in zip(seeds, a, b)]
    if need is None:
        worst = max(itself, key=lambda p: abs(_gain(p["first"][metric], p["second"][metric], c["better"])))
        problems.append(f"the ruler is too loose: {metric} moves {sigma:.2%} by itself, so a {least:.1%} gain cannot be "
                        f"told from luck within {cfg.max_pairs} pairs; use a quieter measure or a bigger 'least' (worst on "
                        f"seed {worst['seed']}: {worst['first'][metric]:.4g} against {worst['second'][metric]:.4g})")
    for k in goal["keep"]:
        if k["metric"] not in start:
            problems.append(f"{k['name']}: the judge does not report {k['metric']}")
        elif "vs_champion" in k:
            slack = abs(k["vs_champion"] - 1)
            sd = statistics.stdev([y[k["metric"]] / x[k["metric"]] for x, y in zip(a, b)])
            wobble = 2 * sd / math.sqrt(need or cfg.max_pairs)
            if wobble > slack:
                problems.append(f"{k['name']}: {k['metric']} wobbles {wobble:.1%} by itself, more than the {slack:.1%} "
                                "allowed; good changes would be thrown away")
    rules = [] if problems else limits(goal, start)
    # 2. the start must pass its own rubric, and every example must fail for the stated reason
    judged = {}
    if rules:
        def verdict(rows: list[dict], base: list[dict]) -> tuple[list[str], float]:
            g = _gain(_mean(base, metric), _mean(rows, metric), c["better"])
            for r, z in zip(rows, base):
                r.update({f"{k}_vs_champion": r[k] / z[k] for k in tuple(r) if z.get(k)})
            res = evaluate_guards(rules, {"tier_s": rows, "tier_b": rows})
            fails = sorted({n.removesuffix(" (fresh inputs)") for n in res.names()})
            return fails + (["climb"] if g < least / 2 else []), g
        fails, _ = verdict([dict(r) for r in b], a)
        if [f for f in fails if f != "climb"]:
            problems.append("the start itself breaks: " + ", ".join(f for f in fails if f != "climb"))
        fresh = seeds[pairs:]
        base = _runs(t, art, fresh)
        for e in goal["examples"]:
            say(f"example: {e['name']}")
            built = t.build((root / e["file"]).read_bytes())
            if not built.ok:
                problems.append(f"example '{e['name']}' does not build, so it proves nothing")
                continue
            rows = _runs(t, built.artifact, fresh)
            got, g = verdict(rows, base)
            want = list(e.get("fails", ()))
            judged[e["name"]] = {"should_fail": want, "failed": got, "gain": g}
            for n in want:
                if n not in got:
                    problems.append(f"'{n}' did not catch the known-bad example '{e['name']}'")
            if not want and got:
                problems.append(f"the known-good example '{e['name']}' was refused by {', '.join(got)}")
            if "climb" in want:   # undoing a known slowdown is a planted win: the ruler must be able to say yes
                back = _gain(_mean(rows, metric), _mean(base, metric), c["better"])
                if back < least:
                    problems.append(f"undoing '{e['name']}' measures as {back:.2%}: the ruler cannot see a real win")
    # 3. is there enough to win?
    parts = _map(goal, start)
    floor = (goal.get("limit") or {}).get("value")
    room = None if floor is None else _gain(start[metric], floor, c["better"])
    if room is not None and room < least:
        problems.append(f"only {room:.1%} is left before the limit ({goal['limit']['why']}); the goal asks for {least:.1%}")
    if parts and parts[0]["share"] < least:
        problems.append(f"the biggest part is {parts[0]['share']:.1%} of the cost: removing all of it would not reach "
                        f"{least:.1%}")
    res = {"digest": d, "ok": not problems, "problems": problems, "noise": sigma, "against_itself": itself, "pairs_per_win": need,
           "seconds_per_run": each_s, "start": start, "start_source": sha256_bytes(source), "room": room,
           "parts": parts, "examples": judged,
           "limits": [{"name": r.name, "metric": r.metric, "op": r.op, "bound": r.bound} for r in rules]}
    _write(root, "check", res)
    return res


def show(goal: dict, checked: dict | None = None) -> str:
    """The rubric on one page, in the words of the person who asked."""
    c = goal["climb"]
    arrow = {"lower": "down", "higher": "up"}.get(c["better"], "?")
    out = [f"GOAL    {goal['goal']}"]
    if goal.get("serves"):
        out.append(f"SERVES  {goal['serves']}")
    out.append(f"CLIMB   {c['metric'] or '?'} {arrow}, for \"{c['words']}\"; a win is at least {c['least']:.1%}"
               + (f"; confirmed on {c['confirm']}" if c.get("confirm") else ""))
    for k in goal["keep"]:
        lim = next((f"{k[t]:g}" + {"bound": "", "vs_start": " x the start", "vs_champion": " x the best so far"}[t]
                    for t in _TARGETS if t in k), "?")
        out.append(f"KEEP    {k['name']}: {k['metric'] or '?'} {k['op']} {lim}  ({k['why'] or k['words']})")
    out += [f"NEVER   {e['name']}: {e.get('because', '')}".rstrip(": ") for e in goal["examples"] if e.get("fails")]
    s = goal["stop"]
    out.append(f"STOP    {s['tries']} tries, {s['hours']} hours, {s['dry']} tries in a row without a win, or two breakdowns")
    if checked:
        out.append(f"RULER   moves {checked['noise']:.2%} by itself; one win takes about {checked['pairs_per_win']} pairs, "
                   f"{(checked['pairs_per_win'] or 0) * 2 * checked['seconds_per_run'] / 60:.0f} min")
        for p in checked["parts"]:
            out.append(f"WHERE   {p['part']}: {p['share']:.0%} of the cost, {_dur(p['each_s'])} each, "
                       f"{p['timescale']} scale ({p['limited_by']})")
        out += [f"PROBLEM {p}" for p in checked["problems"]]
    out += [f"ASK     {q}" for q in goal.get("ask", ())]
    return "\n".join(out)


def _dur(s: float) -> str:
    for unit, k in (("h", 1 / 3600), ("min", 1 / 60), ("s", 1), ("ms", 1e3), ("us", 1e6)):
        if s * k >= 1:
            return f"{s * k:.3g} {unit}"
    return f"{s * 1e9:.3g} ns"


def agree(root: str | Path) -> str:
    """Lock the rubric. From here on a changed judge, example, bound or rule stops the climb."""
    root = Path(root)
    goal, chk = _read(root, "goal"), _read(root, "check")
    if not chk.get("ok"):
        raise GoalError("the rubric has not passed its own check")
    d = digest(goal, root)
    if chk.get("digest") != d:
        raise GoalError("the rubric or a judge file changed after the check; run check again")
    if (root / _NAME["tries"]).exists():
        raise GoalError("this climb already started; use a new directory for a new rubric")
    _write(root, "lock", {"digest": d, "check": sha256_text(canon_json(chk)), "agreed_at": time.time()})
    return d


def agreed(root: Path) -> tuple[dict, dict]:
    """``(goal, check)`` if and only if nothing that decides has changed since :func:`agree`."""
    goal, chk, lock = _read(root, "goal"), _read(root, "check"), _read(root, "lock")
    if lock.get("digest") != digest(goal, root) or lock.get("check") != sha256_text(canon_json(chk)):
        raise GoalError("the agreed rubric or a judge file changed; the climb is stopped")
    return goal, chk


# -------------------------------------------------------------------- climb
def _deal(chk: dict, use: str) -> int:
    """Master seed for ``use`` ("climb" or "report"), new with every trial.

    A rubric is often repaired and tried again. Inputs that found the hole, or judged an earlier version of the same
    candidate, are no longer unseen, so the next trial may not deal them out again.
    """
    return int(sha256_text(f"{use}:{canon_json(chk)}")[:12], 16)


def _engine(goal: dict, chk: dict, root: Path) -> OctaveEngine:
    cut = introspection_rules()
    if (root / "cutlist.json").exists():
        cut = cut.extend(CutList.load(root / "cutlist.json"))
    eng = OctaveEngine(target(goal, root), root / "climb", cutlist=cut, constraints=limits(goal, chk["start"]),
                       funnel=replace(funnel(goal, chk["noise"]), master_seed=_deal(chk, "climb")))
    if not eng.started:
        eng.start((root / goal["start"]).read_bytes())
    return eng


def tries(root: str | Path) -> list[dict]:
    p = Path(root) / _NAME["tries"]
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()] if p.exists() else []


def _plain(goal: dict, r: StepResult) -> str:
    """Why, in words a proposer may see: rule names and the cheap screen, never numbers from unseen inputs."""
    if r.promoted:
        return "kept"
    if r.stage == "tier_b":
        return "not a win on fresh inputs" if r.verdict == "REJECT" else "no clear answer on fresh inputs"
    return r.reason


def _record(root: Path, row: dict) -> dict:
    with open(root / _NAME["tries"], "a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    return row


def _step(eng: OctaveEngine, goal: dict, root: Path, source: bytes | None, idea: str) -> dict:
    t0 = time.monotonic()
    r = eng.step(source) if source is not None else StepResult("proposer", "REJECT", reason="nothing was proposed")
    return _record(root, {"at": time.time(), "idea": idea, "stage": r.stage, "verdict": r.verdict, "kept": r.promoted,
                          "why": _plain(goal, r), "sha256": r.candidate_sha256, "seconds": time.monotonic() - t0,
                          "gain": r.decision["mean"] if r.promoted and r.decision else None})


def stop_reason(goal: dict, rows: Sequence[dict], now: float | None = None) -> str | None:
    s = goal["stop"]
    if len(rows) >= s["tries"]:
        return f"all {s['tries']} tries used"
    if rows and ((time.time() if now is None else now) - rows[0]["at"]) / 3600 >= s["hours"]:
        return f"{s['hours']} hours used"
    if len(rows) >= 2 and all(r["stage"] == "proposer" or "eval failure" in r["why"] for r in rows[-2:]):
        return "two breakdowns in a row"
    if len(rows) >= s["dry"] and not any(r["kept"] for r in rows[-s["dry"]:]):
        return f"{s['dry']} tries in a row without a win"
    return None


def attempt(root: str | Path, source: bytes, idea: str = "") -> dict:
    """Judge one candidate under the agreed rubric. The caller proposes; it never decides."""
    root = Path(root)
    goal, chk = agreed(root)
    why = stop_reason(goal, tries(root))
    if why:
        raise GoalError(f"the climb has stopped: {why}")
    with _engine(goal, chk, root) as eng:
        return _step(eng, goal, root, source, idea)


def notes(goal: dict, chk: dict, rows: Sequence[dict]) -> str:
    """What a proposer needs to know: the rubric, where the cost is, and everything already tried."""
    out = [show(goal, chk), "", "ALREADY TRIED (do not repeat an idea unless its reason no longer holds)"]
    out += [f"- {'KEPT  ' if r['kept'] else 'no    '} {r['idea'] or '(no note)'}: {r['why']}" for r in rows] or ["- nothing"]
    return "\n".join(out) + "\n"


def knob_neighbours(goal: dict, champion: bytes, seen: set[str]):
    """Every single-knob change of the champion that has not been judged yet: a sweep, not a guess."""
    now = json.loads(champion)
    for name, values in goal["knobs"].items():
        for v in values:
            if v != now.get(name):
                src = canon_json({**now, name: v}).encode()
                if sha256_bytes(src) not in seen:
                    yield src, f"{name}: {now.get(name)} -> {v}"


def _command_proposal(goal: dict, root: Path, champion: bytes, text: str) -> tuple[bytes | None, str]:
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        f = {k: str(Path(d) / k) for k in ("champion", "notes", "out", "idea")}
        Path(f["champion"]).write_bytes(champion)
        Path(f["notes"]).write_text(text)
        try:
            p = subprocess.run([a.format_map(f) for a in goal["commands"]["propose"]], cwd=root, capture_output=True,
                               timeout=float(goal["commands"].get("propose_timeout_s", 1800)))
        except (OSError, subprocess.TimeoutExpired):
            return None, "the proposer broke down"
        idea = Path(f["idea"]).read_text().strip().splitlines()[0][:200] if Path(f["idea"]).exists() else ""
        ok = p.returncode == 0 and Path(f["out"]).exists()
        return (Path(f["out"]).read_bytes() if ok else None), idea


def run(root: str | Path, say: Callable[[str], None] = lambda s: None) -> str:
    """Climb unattended until a stop rule fires. Returns the reason. The agreement is re-verified before every try."""
    root = Path(root)
    goal, chk = agreed(root)
    if not goal["knobs"] and not goal["commands"].get("propose"):
        raise GoalError("nothing proposes: set commands.propose or knobs, or hand in candidates one at a time")
    swept: set[str] = set()
    with _engine(goal, chk, root) as eng:
        while True:
            goal, chk = agreed(root)
            rows = tries(root)
            why = stop_reason(goal, rows)
            if why:
                return why
            champ = eng.champion_source()
            if goal["knobs"]:
                nxt = next(knob_neighbours(goal, champ, swept), None)
                if nxt is None:
                    return "finished: no single change to any knob is a win"
                source, idea = nxt
                swept.add(sha256_bytes(source))
            else:
                source, idea = _command_proposal(goal, root, champ, notes(goal, chk, rows))
            row = _step(eng, goal, root, source, idea)
            if row["kept"]:
                swept.clear()        # everything around the new best is worth one more look
            say(f"{len(rows) + 1}. {row['idea'] or '(no note)'}: {row['why']}")


def _progress(root: Path) -> str:
    if not (root / _NAME["goal"]).exists():
        raise GoalError(f"{root} has no goal.json")
    if not (root / _NAME["lock"]).exists():
        ready = (root / _NAME["check"]).exists() and _read(root, "check")["ok"]
        return "rubric passed its trial, waiting for your yes" if ready else "rubric not finished"
    goal, _ = agreed(root)
    rows = tries(root)
    return f"{sum(r['kept'] for r in rows)} of {len(rows)} tries kept; {stop_reason(goal, rows) or 'still climbing'}"


def worth(north: dict, root: str | Path = ".") -> list[dict]:
    """What to climb next: Amdahl on a person's day instead of a program.

    ``north`` is ``{"goals": [{"name", "weight", "waits": [{"what", "now_s", "could_be_s", "per_day", "proof",
    "climb"?}]}]}``. A wait is worth (now - could be) x times a day x how much the goal matters. One without a
    measurement is listed last as unmeasured: it is never ranked on a guess.
    """
    ok = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0
    rows = []
    for g in north.get("goals") or []:
        if not g.get("name") or not ok(g.get("weight")):
            raise GoalError(f"goal {g.get('name')!r} needs a name and a weight above zero")
        for w in g.get("waits", []):
            if not w.get("what"):
                raise GoalError(f"{g['name']}: every wait needs a 'what'")
            at, saves = f"{g['name']} / {w['what']}", None
            if w.get("now_s") is not None:
                if not (ok(w["now_s"]) and ok(w.get("per_day")) and ok(w.get("could_be_s"))):
                    raise GoalError(f"{at}: now_s, could_be_s and per_day must be numbers above zero")
                if w["could_be_s"] >= w["now_s"] or not w.get("proof"):
                    raise GoalError(f"{at}: could_be_s must be below now_s, and proof must say where the numbers come from")
                saves = (w["now_s"] - w["could_be_s"]) * w["per_day"]
            rows.append({"goal": g["name"], "what": w["what"], "timescale": timescale(w["now_s"])[0] if saves else None,
                         "saves_s_a_day": saves, "worth": saves and saves * g["weight"],
                         "climb": _progress(Path(root) / w["climb"]) if w.get("climb") else "no climb yet"})
    if not rows:
        raise GoalError("no waits listed: name at least one thing this person waits for")
    return sorted(rows, key=lambda r: -(r["worth"] or 0))


def report(root: str | Path, pairs: int = 12) -> dict:
    """The only number to quote: best against start, side by side, on inputs the climb never used."""
    root = Path(root)
    goal, chk = agreed(root)
    c, rows, seeds = goal["climb"], tries(root), holdout_seeds(_deal(chk, "report"), pairs)
    with _engine(goal, chk, root) as eng:
        t = eng.adapter
        start = _built(t, (root / goal["start"]).read_bytes(), "the start")
        best = eng.champion_artifact()
        a, b = [], []
        for i, s in enumerate(seeds):
            for arm, art in (((a, start), (b, best)) if i % 2 else ((b, best), (a, start))):
                arm.extend(_runs(t, art, [s]))
        broken = evaluate_guards([r for r in limits(goal, chk["start"]) if r.split == "tier_s"], {"tier_s": b}).names()
    # "no worse than the best so far" may slip a little with every keep; against the start the slips add up
    side = [k for k in goal["keep"] if "vs_champion" in k]
    for k in side:
        ratio = _mean(b, k["metric"]) / _mean(a, k["metric"])
        if (ratio > k["vs_champion"]) if k["op"] == "<=" else (ratio < k["vs_champion"]):
            broken.append(k["name"])
    out = {"tries": len(rows), "kept": sum(r["kept"] for r in rows), "stopped": stop_reason(goal, rows), "pairs": pairs,
           "broken_rules": broken, "same_as_start": start == best, "gains": {}}
    for m, better in {c["metric"]: c["better"], **{k["metric"]: "lower" if k["op"] == "<=" else "higher" for k in side}}.items():
        d = decide([_gain(x[m], y[m], better) for x, y in zip(a, b)])
        out["gains"][m] = {"start": _mean(a, m), "best": _mean(b, m), "gain": d.mean, "low": d.ci_low, "high": d.ci_high,
                           "verdict": d.verdict}
    return out
