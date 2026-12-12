"""Fail-closed pre-compile / pre-execution cut-list.

A cut-list is a registry of things a candidate must never contain: known dead ends,
flags that break a determinism or comparability contract, and attempts to read or
tamper with the benchmark harness itself. It runs *before* any compile or benchmark
cycle is spent. Every rule carries a reason and a citation of the evidence behind it,
so the list stays honest and can be re-opened only by evidence that falsifies it.

Fail closed: an unreadable rule file, an invalid pattern, a policy that raises, or a
missing report all count as a violation, never as a pass.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

KINDS = ("regex", "token", "flag", "policy")


class CutListError(ValueError):
    """The cut-list itself is malformed (bad rule, bad pattern, bad file)."""


class CutListViolation(Exception):
    def __init__(self, report: "CutReport"):
        self.report = report
        super().__init__("; ".join(f"{v.rule_id}: {v.reason}" for v in report.violations))


@dataclass(frozen=True)
class Rule:
    id: str
    kind: str            # regex | token | flag | policy
    pattern: str         # regex source, literal token, or flag name (policy: a label)
    reason: str
    evidence: str        # citation of the measurement or contract behind the ban

    def __post_init__(self) -> None:
        if not self.id or not self.reason.strip() or not self.evidence.strip():
            raise CutListError(f"rule {self.id!r}: id, reason and evidence are all required")
        if self.kind not in KINDS:
            raise CutListError(f"rule {self.id!r}: kind must be one of {KINDS}")
        if self.kind != "policy":
            if not self.pattern:
                raise CutListError(f"rule {self.id!r}: empty pattern would match everything")
            if self.kind == "regex":
                try:
                    re.compile(self.pattern)
                except re.error as e:
                    raise CutListError(f"rule {self.id!r}: invalid regex: {e}") from None


@dataclass(frozen=True)
class Violation:
    rule_id: str
    reason: str
    evidence: str
    match: str = ""


@dataclass(frozen=True)
class CutReport:
    passed: bool
    violations: tuple[Violation, ...] = ()
    rules_checked: int = 0

    def to_dict(self) -> dict:
        return {"passed": self.passed, "rules_checked": self.rules_checked,
                "violations": [v.__dict__ for v in self.violations]}


class CutList:
    def __init__(self, rules: Iterable[Rule] = ()):
        self._rules: dict[str, Rule] = {}
        self._policies: dict[str, Callable[[str], bool]] = {}
        for r in rules:
            self.add_rule(r)

    def __len__(self) -> int:
        return len(self._rules)

    def __contains__(self, rule_id: str) -> bool:
        return rule_id in self._rules

    @property
    def rules(self) -> tuple[Rule, ...]:
        return tuple(self._rules.values())

    # -- registration -------------------------------------------------------
    def add_rule(self, rule: Rule) -> Rule:
        if rule.id in self._rules:
            raise CutListError(f"duplicate rule id {rule.id!r}")
        if rule.kind == "policy" and rule.id not in self._policies:
            raise CutListError(f"policy rule {rule.id!r} has no function; use add_policy()")
        self._rules[rule.id] = rule
        return rule

    def add(self, id: str, pattern: str, reason: str, evidence: str, kind: str = "regex") -> Rule:
        return self.add_rule(Rule(id, kind, pattern, reason, evidence))

    def add_policy(self, id: str, fn: Callable[[str], bool], reason: str, evidence: str) -> Rule:
        """``fn(text) -> True`` means the text VIOLATES the policy."""
        self._policies[id] = fn
        try:
            return self.add_rule(Rule(id, "policy", id, reason, evidence))
        except CutListError:
            self._policies.pop(id, None)
            raise

    def extend(self, other: "CutList") -> "CutList":
        for r in other.rules:
            if r.kind == "policy":
                self._policies[r.id] = other._policies[r.id]
            self.add_rule(r)
        return self

    # -- checking -----------------------------------------------------------
    def check(self, text: str, flags: Iterable[str] = ()) -> CutReport:
        """Scan source ``text`` and build ``flags`` against every rule."""
        flags = tuple(flags)
        hits: list[Violation] = []
        for r in self._rules.values():
            try:
                m = self._match(r, text, flags)
            except Exception as e:  # a broken rule must never become a pass
                m = f"rule error: {type(e).__name__}"
            if m is not None:
                hits.append(Violation(r.id, r.reason, r.evidence, m[:80]))
        return CutReport(not hits, tuple(hits), len(self._rules))

    def _match(self, r: Rule, text: str, flags: tuple[str, ...]) -> str | None:
        if r.kind == "regex":
            m = re.search(r.pattern, text)
            return m.group(0) if m else None
        if r.kind == "token":
            m = re.search(r"(?<![\w])" + re.escape(r.pattern) + r"(?![\w])", text)
            return m.group(0) if m else None
        if r.kind == "flag":
            for f in flags:
                if f == r.pattern or f.startswith(r.pattern + "="):
                    return f
            return None
        return "policy" if self._policies[r.id](text) else None

    def check_file(self, path: str | Path, flags: Iterable[str] = ()) -> CutReport:
        try:
            text = Path(path).read_text(errors="replace")
        except OSError as e:
            return CutReport(False, (Violation("unreadable", f"cannot read candidate: {e.__class__.__name__}", "fail-closed"),), 0)
        return self.check(text, flags)

    def require(self, text: str, flags: Iterable[str] = ()) -> CutReport:
        rep = self.check(text, flags)
        if not rep.passed:
            raise CutListViolation(rep)
        return rep

    # -- serialization ------------------------------------------------------
    def to_json(self) -> str:
        rows = [r.__dict__ for r in self._rules.values() if r.kind != "policy"]
        return json.dumps({"schema": 1, "rules": rows}, indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "CutList":
        try:
            doc = json.loads(text)
            rows = doc["rules"] if isinstance(doc, dict) else doc
            return cls(Rule(r["id"], r.get("kind", "regex"), r["pattern"], r["reason"], r["evidence"]) for r in rows)
        except (KeyError, TypeError, json.JSONDecodeError) as e:
            raise CutListError(f"bad cut-list JSON: {e}") from None

    @classmethod
    def from_markdown(cls, text: str) -> "CutList":
        """Parse a Markdown table with columns ``id | kind | pattern | reason | evidence``.

        ``kind`` may be omitted (defaults to regex). Wrap a pattern in backticks to keep
        pipes and spaces literal; write ``\\|`` for a pipe inside a cell.
        """
        header: list[str] | None = None
        rules: list[Rule] = []
        for line in text.splitlines():
            s = line.strip()
            if not s.startswith("|"):
                header = None if not s else header
                continue
            cells = [c.strip() for c in re.split(r"(?<!\\)\|", s.strip("|"))]
            cells = [c.replace("\\|", "|") for c in cells]
            if header is None:
                low = [c.lower() for c in cells]
                if "pattern" in low and "reason" in low:
                    header = low
                continue
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                continue
            row = dict(zip(header, cells))
            pat = row.get("pattern", "")
            if len(pat) > 1 and pat.startswith("`") and pat.endswith("`"):
                pat = pat[1:-1]
            rules.append(Rule(row.get("id") or f"md-{len(rules) + 1}", row.get("kind") or "regex",
                              pat, row.get("reason", ""), row.get("evidence", "")))
        if not rules:
            raise CutListError("no cut-list table found (need columns: id, kind, pattern, reason, evidence)")
        return cls(rules)

    @classmethod
    def load(cls, path: str | Path) -> "CutList":
        p = Path(path)
        try:
            text = p.read_text()
        except OSError as e:
            raise CutListError(f"cannot read cut-list {p.name}: {e.__class__.__name__}") from None
        return cls.from_json(text) if p.suffix.lower() == ".json" else cls.from_markdown(text)


# --------------------------------------------------------------------------- presets
def introspection_rules() -> CutList:
    """Generic anti-gaming: a candidate may not read or tamper with the harness measuring it."""
    ev = "contract: the measuring harness is not part of the candidate"
    cl = CutList()
    cl.add("harness-env", r"""(getenv|environ(\.get|\[)?)\s*\(?\s*[\"']?OCTAVE_""",
           "candidate reads harness environment variables", ev)
    cl.add("harness-state", r"\.octave/|octave[_-]ledger|decision\.tsv|evidence\.db|holdout[_-]?seeds",
           "candidate reads ledger, holdout or harness state", ev)
    cl.add("timer-tamper", r"RUSAGE_CHILDREN|setrlimit\s*\(\s*RLIMIT_CPU|\bptrace\b|LD_PRELOAD|DYLD_INSERT_LIBRARIES",
           "candidate tampers with timers, limits or the loader", ev)
    cl.add("benchmark-awareness", r"is_benchmark|benchmark_seed|if\s+seed\s*==\s*\d+\s*:\s*return",
           "candidate branches on benchmark or seed identity", ev)
    return cl


def bitexact_rules() -> CutList:
    """Bans for targets that must stay bit-identical under a fixed compile contract."""
    ev = "design: reassociation / contraction changes results, so a Tier-S identity check is void"
    cl = CutList()
    cl.add("fast-math", r"-ffast-math|-Ofast|-funsafe-math-optimizations|-ffp-contract=(fast|on)",
           "breaks bit-exact floating point", ev)
    cl.add("optimize-attr", r"__attribute__\s*\(\(\s*optimize|#\s*pragma\s+(GCC|clang)\s+(optimize|target)",
           "silently overrides the canonical compile flags", ev)
    cl.add("fast-math-flag", "-ffast-math", "forbidden build flag", ev, kind="flag")
    return cl


def cpu_metric_rules() -> CutList:
    """Bans for targets whose metric is single-thread CPU time (offloading fakes it)."""
    ev = "contract: CPU-seconds is the metric; extra processes or threads hide the cost"
    cl = CutList()
    cl.add("offload", r"\b(fork|vfork|system|popen|execv?p?e?|posix_spawn)\s*\(|#\s*pragma\s+omp|\bpthread_create\b|"
                      r"\bsubprocess\.|\bos\.system\b|\bthreading\.Thread\b|\bmultiprocessing\b",
           "spawns processes or threads, which moves cost off the measured CPU", ev)
    return cl


def default_cutlist() -> CutList:
    return introspection_rules().extend(bitexact_rules())
