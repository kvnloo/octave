"""Fail-closed hard guards: a candidate that wins the primary metric but breaks ANY hard guard is refused.

Data shapes (all immutable, JSON round-trippable):

* :class:`ConstraintSpec`  one rule: ``metric <op> bound`` on a named split, aggregated across evaluations.
* :class:`GuardOutcome`    one rule's verdict with the observed value and its signed margin.
* :class:`GuardResult`     every outcome; ``passed`` is True only when no hard guard failed.

Missing, NaN, infinite, boolean or non-numeric observations FAIL a guard. An empty guard set passes
(no constraints declared); a declared guard never passes on the absence of evidence.

Anti-Goodhart discipline lives in how the engine uses this module: guard metrics are read from the
Tier-S screen and from Tier-B holdout evaluations on seeds disjoint from the tuning seeds, and the
proposer only ever sees the *names* of failed guards, never the observed values (those go to the ledger).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

OPS = ("<=", ">=", "==")
SPLITS = ("tier_s", "tier_b")
AGGS = ("worst", "mean")


class GuardError(ValueError):
    """A constraint spec is malformed."""


@dataclass(frozen=True)
class ConstraintSpec:
    """``metric op bound`` evaluated on ``split``.

    ``agg`` collapses several evaluations of the metric (one per seed/arm slot) into one number:
    ``worst`` is the least favourable value (max for ``<=``, min for ``>=``, any miss fails ``==``),
    ``mean`` is the arithmetic mean. ``tolerance`` loosens the bound by an absolute amount.
    ``hard=False`` records the outcome but never blocks.
    """

    name: str
    metric: str
    op: str
    bound: float
    split: str = "tier_b"
    agg: str = "worst"
    tolerance: float = 0.0
    hard: bool = True

    def __post_init__(self) -> None:
        if not self.name or not self.metric:
            raise GuardError("constraint needs a name and a metric")
        if self.op not in OPS:
            raise GuardError(f"{self.name}: op must be one of {OPS}")
        if self.split not in SPLITS:
            raise GuardError(f"{self.name}: split must be one of {SPLITS}")
        if self.agg not in AGGS:
            raise GuardError(f"{self.name}: agg must be one of {AGGS}")
        if isinstance(self.bound, bool) or not isinstance(self.bound, (int, float)) or not math.isfinite(self.bound):
            raise GuardError(f"{self.name}: bound must be a finite number")
        if not (isinstance(self.tolerance, (int, float)) and math.isfinite(self.tolerance) and self.tolerance >= 0):
            raise GuardError(f"{self.name}: tolerance must be a finite number >= 0")

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: Mapping) -> "ConstraintSpec":
        try:
            return cls(**d)
        except TypeError as e:
            raise GuardError(f"bad constraint spec: {e}") from None


@dataclass(frozen=True)
class GuardOutcome:
    name: str
    metric: str
    op: str
    bound: float
    observed: float | None       # None when the metric was missing or not a finite number
    passed: bool
    margin: float | None         # >= 0 means inside the bound; None when unobserved
    hard: bool
    reason: str = ""

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass(frozen=True)
class GuardResult:
    outcomes: tuple[GuardOutcome, ...] = ()

    @property
    def passed(self) -> bool:
        return all(o.passed for o in self.outcomes if o.hard)

    @property
    def violations(self) -> tuple[GuardOutcome, ...]:
        return tuple(o for o in self.outcomes if o.hard and not o.passed)

    def names(self) -> list[str]:
        """Failed hard guard names only: safe to show a proposer (no observed values)."""
        return [o.name for o in self.violations]

    def to_dict(self) -> dict:
        return {"passed": self.passed, "outcomes": [o.to_dict() for o in self.outcomes]}


def specs_sha256(specs: Iterable[ConstraintSpec]) -> str:
    """Stable digest of a spec set, frozen into receipts so a later spec edit cannot re-bless old evidence."""
    blob = json.dumps(sorted((s.to_dict() for s in specs), key=lambda d: d["name"]), sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def check_unique(specs: Sequence[ConstraintSpec]) -> tuple[ConstraintSpec, ...]:
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise GuardError("constraint names must be unique")
    return tuple(specs)


def _num(x) -> float | None:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        return None
    return float(x)


def _aggregate(spec: ConstraintSpec, values: Sequence) -> float | None:
    nums = [_num(v) for v in values]
    if not nums or any(v is None for v in nums):
        return None  # one unobserved evaluation poisons the aggregate: fail closed
    if spec.agg == "mean":
        return sum(nums) / len(nums)
    if spec.op == "<=":
        return max(nums)
    if spec.op == ">=":
        return min(nums)
    return max(nums, key=lambda v: abs(v - spec.bound))  # "==": the value farthest from the bound


def _judge(spec: ConstraintSpec, observed: float | None) -> GuardOutcome:
    base = dict(name=spec.name, metric=spec.metric, op=spec.op, bound=float(spec.bound), hard=spec.hard)
    if observed is None:
        return GuardOutcome(**base, observed=None, passed=False, margin=None,
                            reason=f"{spec.metric} not observed on {spec.split}")
    if spec.op == "<=":
        margin = spec.bound + spec.tolerance - observed
    elif spec.op == ">=":
        margin = observed - (spec.bound - spec.tolerance)
    else:
        margin = spec.tolerance - abs(observed - spec.bound)
    ok = margin >= 0
    return GuardOutcome(**base, observed=observed, passed=ok, margin=margin,
                        reason="" if ok else f"{spec.metric} {observed:.6g} violates {spec.op} {spec.bound:.6g}")


def evaluate_guards(specs: Sequence[ConstraintSpec], observations: Mapping[str, Sequence[Mapping[str, float]]]
                    ) -> GuardResult:
    """Evaluate ``specs`` against ``observations[split] = [metrics_dict, ...]`` (one dict per evaluation).

    A split with no evaluations, or an evaluation lacking the metric, fails every spec that needs it.
    """
    out = []
    for spec in check_unique(specs):
        rows = observations.get(spec.split) or []
        out.append(_judge(spec, _aggregate(spec, [r.get(spec.metric) if isinstance(r, Mapping) else None
                                                  for r in rows])))
    return GuardResult(tuple(out))


def guard_receipt(specs: Sequence[ConstraintSpec], observations: Mapping[str, Sequence[Mapping[str, float]]],
                  result: GuardResult | None = None) -> dict:
    """The ``guards`` block of a receipt: frozen specs, their digest, per-split aggregates and the verdicts."""
    res = result if result is not None else evaluate_guards(specs, observations)
    keep = {s.metric for s in specs}
    obs = {k: [{m: r.get(m) for m in keep} for r in rows] for k, rows in observations.items()}
    return {"specs": [s.to_dict() for s in specs], "specs_sha256": specs_sha256(specs),
            "observations": obs, **res.to_dict()}


def reverify_receipt_guards(receipt: Mapping, specs: Sequence[ConstraintSpec]) -> GuardResult:
    """Admission-side check: re-judge a receipt's recorded observations against the caller's own specs.

    Never trusts the receipt's own ``passed`` flag. Raises :class:`GuardError` if the receipt does not
    carry observations or was evidence-gathered under a different spec set.
    """
    block = receipt.get("guards")
    if not isinstance(block, Mapping):
        raise GuardError("receipt carries no guard evidence")
    if block.get("specs_sha256") != specs_sha256(specs):
        raise GuardError("receipt was evaluated under a different constraint set")
    obs = block.get("observations")
    if not isinstance(obs, Mapping):
        raise GuardError("receipt carries no guard observations")
    return evaluate_guards(specs, obs)
