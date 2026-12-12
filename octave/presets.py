"""Generic constraint presets. Plain data over :class:`~octave.guards.ConstraintSpec`; every bound is a parameter.

A preset is just a function returning specs, so combining targets is tuple concatenation::

    specs = kernel_constraints(p99_ms=3.5, memory_gb=18.0) + certified_constraints()

Metric names are conventions the adapter's bench reports in its ``"metrics"`` JSON object. Override any of them.
"""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

from .guards import ConstraintSpec, GuardError, check_unique


def ceiling(name: str, metric: str, bound: float, **kw) -> ConstraintSpec:
    """``metric <= bound`` (a latency, memory or leakage cap)."""
    return ConstraintSpec(name, metric, "<=", bound, **kw)


def floor(name: str, metric: str, bound: float, **kw) -> ConstraintSpec:
    """``metric >= bound`` (a quality or coverage minimum)."""
    return ConstraintSpec(name, metric, ">=", bound, **kw)


def exact(name: str, metric: str, value: float = 0.0, **kw) -> ConstraintSpec:
    """``metric == value`` (zero mismatches, a certified flag)."""
    return ConstraintSpec(name, metric, "==", value, **kw)


def kernel_constraints(*, p99_ms: float = 3.5, memory_gb: float = 18.0, max_mismatches: float = 0.0,
                       latency_metric: str = "latency_p99_ms", memory_metric: str = "memory_gb",
                       mismatch_metric: str = "mismatches") -> tuple[ConstraintSpec, ...]:
    """Latency-critical compute targets: tail-latency cap, memory cap, zero output mismatches vs a reference.

    Mismatches are judged in the cheap Tier-S screen (exactness is deterministic); latency and memory are
    judged worst-case over the Tier-B holdout evaluations.
    """
    return (ceiling("p99_latency", latency_metric, p99_ms),
            ceiling("memory", memory_metric, memory_gb),
            ceiling("mismatches", mismatch_metric, max_mismatches, split="tier_s"))


def leakage_constraints(*, max_leakage: float = 0.05, max_divergence: float | None = None,
                        leakage_metric: str = "protected_leakage", divergence_metric: str = "protected_divergence",
                        agg: str = "worst") -> tuple[ConstraintSpec, ...]:
    """Gated or switchable components: a protected-domain activation ceiling (and optional divergence ceiling).

    Small divergence alone does not prove the gate is closed, so the leakage cap is always present.
    """
    out = [ceiling("protected_leakage", leakage_metric, max_leakage, agg=agg)]
    if max_divergence is not None:
        out.append(ceiling("protected_divergence", divergence_metric, max_divergence, agg=agg))
    return tuple(out)


def certified_constraints(*, metric: str = "certified") -> tuple[ConstraintSpec, ...]:
    """Substitution or replacement policies: the replacement must carry an external certification flag == 1."""
    return (exact("certified", metric, 1.0, agg="worst"),)


def mixture_guards(*, protected: Sequence[str], arms: Sequence[str] = (), leak_limit: float = 0.05,
                   divergence_limit: float = 0.01, leak_p95_limit: float | None = None,
                   delta_floor: float = 0.0, split: str = "tier_b") -> tuple[ConstraintSpec, ...]:
    """Switchable components over protected groups (and optional per-arm interference floors).

    Per protected group ``g`` the bench reports ``leak_mean.g``, ``divergence_mean.g`` (and ``leak_p95.g``);
    per arm ``a`` it reports ``delta_lcb.a`` (candidate minus reference, higher is better).
    """
    out: list[ConstraintSpec] = []
    for g in protected:
        out.append(ceiling(f"leak_mean.{g}", f"leak_mean.{g}", leak_limit, split=split))
        out.append(ceiling(f"divergence_mean.{g}", f"divergence_mean.{g}", divergence_limit, split=split))
        if leak_p95_limit is not None:
            out.append(ceiling(f"leak_p95.{g}", f"leak_p95.{g}", leak_p95_limit, split=split))
    for a in arms:
        out.append(floor(f"delta_lcb.{a}", f"delta_lcb.{a}", delta_floor, split=split))
    return tuple(out)


def substitution_guards(*, required_certification: float = 1.0, quality_floor: float = 0.0,
                        split: str = "tier_b") -> tuple[ConstraintSpec, ...]:
    """Substitution policies: a trace certification flag and a non-negative quality delta vs the reference."""
    return (exact("certified", "certified", required_certification, split=split),
            floor("quality_delta", "quality_delta", quality_floor, split=split))


PRESETS: Mapping[str, Callable[..., tuple[ConstraintSpec, ...]]] = {
    "kernel": kernel_constraints,
    "leakage": leakage_constraints,
    "certified": certified_constraints,
    "mixture": mixture_guards,
    "substitution": substitution_guards,
}


def constraints_from_config(items: Sequence[Mapping] | None) -> tuple[ConstraintSpec, ...]:
    """Build specs from JSON config: ``{"preset": "kernel", "params": {...}}`` or a raw spec object."""
    out: list[ConstraintSpec] = []
    for it in items or ():
        if not isinstance(it, Mapping):
            raise GuardError("each constraint entry must be an object")
        if "preset" in it:
            fn = PRESETS.get(it["preset"])
            if fn is None:
                raise GuardError(f"unknown preset {it['preset']!r}; have {sorted(PRESETS)}")
            try:
                out.extend(fn(**dict(it.get("params", {}))))
            except TypeError as e:
                raise GuardError(f"bad params for preset {it['preset']!r}: {e}") from None
        else:
            out.append(ConstraintSpec.from_dict(it))
    return check_unique(out)
