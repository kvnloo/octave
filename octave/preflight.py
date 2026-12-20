"""Canary-verified preflight gates: prove a verifier can say no before trusting it to say yes.

A check that always passes is indistinguishable from a working one until it meets a known-bad input. Each
:class:`PreflightGate` therefore carries canaries: at least one input that must pass and at least one that
must fail. :func:`run_preflight` runs every canary first and only then the real check; a canary that disagrees
with its expectation, raises, returns a non-bool or overruns the budget marks the *verifier* broken
(``canary_ok=False``, ``passed=False``). Nothing is ever skipped silently.

Budgets are checked after each call returns (a stuck call cannot be preempted in pure stdlib); a gate or the
whole run that overran is a failure, and gates that never ran because the total budget was spent are failures.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Sequence


class PreflightCanaryError(RuntimeError):
    """A verifier is broken or unverifiable (missing/failed canary). Always fail closed."""


@dataclass(frozen=True, slots=True)
class CanaryCase:
    name: str
    check: Callable[[], bool]
    expect_pass: bool

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise PreflightCanaryError("canary name must be a non-blank string")
        if not callable(self.check):
            raise PreflightCanaryError("canary check must be callable")
        if not isinstance(self.expect_pass, bool):
            raise PreflightCanaryError("canary expect_pass must be a bool")


@dataclass(frozen=True, slots=True)
class PreflightGate:
    name: str
    check: Callable[[], bool]
    canaries: tuple[CanaryCase, ...]
    budget_s: float = 30.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise PreflightCanaryError("gate name must be a non-blank string")
        if not callable(self.check):
            raise PreflightCanaryError(f"gate {self.name!r}: check must be callable")
        canaries = tuple(self.canaries)
        if not all(isinstance(c, CanaryCase) for c in canaries):
            raise PreflightCanaryError(f"gate {self.name!r}: canaries must be CanaryCase instances")
        if not any(c.expect_pass for c in canaries) or not any(not c.expect_pass for c in canaries):
            raise PreflightCanaryError(f"gate {self.name!r} needs at least one positive and one negative canary")
        b = self.budget_s
        if isinstance(b, bool) or not isinstance(b, (int, float)) or not math.isfinite(b) or b <= 0:
            raise PreflightCanaryError(f"gate {self.name!r}: budget_s must be a finite number > 0")
        object.__setattr__(self, "canaries", canaries)


@dataclass(frozen=True, slots=True)
class PreflightGateOutcome:
    name: str
    passed: bool
    canary_ok: bool
    check_result: bool | None
    elapsed_s: float
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PreflightReport:
    passed: bool
    outcomes: tuple[PreflightGateOutcome, ...]
    elapsed_s: float

    def require(self) -> "PreflightReport":
        """Return self when everything passed; raise :class:`PreflightCanaryError` for a broken verifier,
        ``RuntimeError`` for an honest failure."""
        if self.passed:
            return self
        bad = [o for o in self.outcomes if not o.canary_ok]
        if bad:
            raise PreflightCanaryError("broken verifier: " + "; ".join(f"{o.name}: {'; '.join(o.reasons)}" for o in bad))
        raise RuntimeError("preflight failed: " + ", ".join(o.name for o in self.outcomes if not o.passed))


def _call(fn: Callable[[], bool]) -> tuple[bool | None, str | None]:
    """``(result, problem)``; a raise or a non-bool return is a problem, never a pass."""
    try:
        r = fn()
    except Exception as e:
        return None, f"raised {type(e).__name__}"
    if not isinstance(r, bool):
        return None, f"returned {type(r).__name__}, not bool"
    return r, None


def _run_gate(gate: PreflightGate, deadline: float) -> PreflightGateOutcome:
    t0 = time.monotonic()
    gate_deadline = min(deadline, t0 + gate.budget_s)
    reasons: list[str] = []
    for c in gate.canaries:
        if time.monotonic() > gate_deadline:
            break
        r, problem = _call(c.check)
        if problem:
            reasons.append(f"canary {c.name!r} {problem}")
        elif r != c.expect_pass:
            reasons.append(f"canary {c.name!r} expected {'pass' if c.expect_pass else 'fail'}, got {'pass' if r else 'fail'}")
    canary_ok = not reasons
    result: bool | None = None
    if canary_ok and time.monotonic() <= gate_deadline:
        result, problem = _call(gate.check)
        if problem:
            canary_ok = False
            reasons.append(f"check {problem}")
        elif not result:
            reasons.append("check failed")
    end = time.monotonic()
    elapsed = end - t0
    if end > t0 + gate.budget_s:
        canary_ok = False
        reasons.append(f"budget overrun: {elapsed:.3f}s > {gate.budget_s:g}s")
    if end > deadline:
        canary_ok = False
        reasons.append("total budget overrun")
    passed = canary_ok and result is True
    return PreflightGateOutcome(gate.name, passed, canary_ok, result if canary_ok else None, elapsed, tuple(reasons))


def run_preflight(gates: Sequence[PreflightGate], *, total_budget_s: float = 300.0) -> PreflightReport:
    """Run every gate (canaries first). Passes only if every gate passes within its and the total budget."""
    if isinstance(gates, (str, bytes)) or not gates or not all(isinstance(g, PreflightGate) for g in gates):
        raise PreflightCanaryError("gates must be a non-empty sequence of PreflightGate")
    if len({g.name for g in gates}) != len(gates):
        raise PreflightCanaryError("duplicate gate name")
    if (isinstance(total_budget_s, bool) or not isinstance(total_budget_s, (int, float))
            or not math.isfinite(total_budget_s) or total_budget_s <= 0):
        raise PreflightCanaryError("total_budget_s must be a finite number > 0")
    t0 = time.monotonic()
    deadline = t0 + total_budget_s
    outcomes: list[PreflightGateOutcome] = []
    for g in gates:
        if time.monotonic() > deadline:
            outcomes.append(PreflightGateOutcome(g.name, False, False, None, 0.0, ("total budget exhausted before this gate ran",)))
            continue
        outcomes.append(_run_gate(g, deadline))
    elapsed = time.monotonic() - t0
    if elapsed > total_budget_s:
        outcomes = [o if not o.passed else PreflightGateOutcome(o.name, False, False, None, o.elapsed_s,
                    ("total budget overrun",)) for o in outcomes]
    return PreflightReport(all(o.passed for o in outcomes), tuple(outcomes), elapsed)
