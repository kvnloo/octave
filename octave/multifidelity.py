"""Niche-protected multi-fidelity successive halving (a MAP-Elites screen before Tier-B).

Plain successive halving keeps the global top-k at every rung. When a cheap rung ranks candidates
differently from the expensive one (proxy-rank inversion), a slow-starting family can be cut before it
ever reaches the budget where it wins. If every slot of the global top-k goes to fast starters from one or
two families, a whole inductive-bias family disappears at rung 0: niche extinction.

:class:`NicheProtectedFunnel` runs candidates through a sequence of :class:`RungSpec` budgets and at every
rung:

1. refuses failed, non-finite, cut-list-violating, niche-less and catastrophically blown-up candidates,
   each with a machine-readable reason (fail closed);
2. groups the feasible candidates by niche (``descriptor[k]`` for each niche key, an
   :class:`~octave.archive.Axis` bucket, or a callable);
3. guarantees the best ``min_per_niche`` of every feasible niche a place in the next rung;
4. fills the remaining ``quota - protected`` slots globally by score (optionally plus learning progress);
5. records Kendall's tau between consecutive rungs, so every run measures how far the cheap rung misled.

The cut-list runs once on every candidate before rung 0, so a cut-list cheat never costs a build or an
evaluation. Survivors of the last rung are finalists, not winners: they still go through the engine's
Tier-B interleaved certification and admission. Nothing in this module can promote anything.
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence, Union

from .adapter import Inspection, Measurement
from .archive import Axis
from .cutlist import CutList, CutReport, Violation, default_cutlist

# Machine-readable elimination reasons.
NOT_OK = "not_ok"                          # the measurement reported failure (crash, timeout, eval error)
NON_FINITE = "non_finite"                  # NaN or +/-Inf value
BAD_CHECKPOINT = "bad_checkpoint"          # a progress checkpoint is non-finite or malformed
CUT_LIST = "cut_list"                      # the candidate violates the cut-list
SANITY = "sanity_blowup"                   # catastrophically worse than the rung reference
NO_NICHE = "missing_niche"                 # the descriptor does not map to a niche
UNKNOWN = "unknown_candidate"              # an observation for a candidate the caller did not declare
RUNG_MISMATCH = "rung_mismatch"            # an observation recorded for a different rung
QUOTA = "quota"                            # feasible but out-ranked once niches were protected
REASONS = (NOT_OK, NON_FINITE, BAD_CHECKPOINT, CUT_LIST, SANITY, NO_NICHE, UNKNOWN, RUNG_MISMATCH, QUOTA)

CHECKPOINT_PREFIX = "checkpoint/"          # Measurement.metrics["checkpoint/<budget>"] = value at that budget

NicheSpec = Union[Sequence[Union[str, Axis]], Callable[[Mapping[str, Any]], Any]]


class MultiFidelityError(ValueError):
    """The funnel or its inputs are malformed (bad rung, duplicate ids, unusable baseline)."""


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _frozen(m: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return MappingProxyType(dict(m or {}))


# ------------------------------------------------------------------- kendall
def kendall_tau(rank_a: Sequence[float] | Mapping[Any, float], rank_b: Sequence[float] | Mapping[Any, float]) -> float:
    """Kendall's tau-b between two score lists (or two mappings, compared on their shared keys).

    Exact O(n^2) pure-Python computation. Ties are handled by the tau-b correction. Returns NaN when the
    statistic is undefined (fewer than two items, or one side entirely tied). Non-finite scores raise.
    """
    if isinstance(rank_a, Mapping) and isinstance(rank_b, Mapping):
        keys = sorted(set(rank_a) & set(rank_b), key=repr)
        xs, ys = [rank_a[k] for k in keys], [rank_b[k] for k in keys]
    elif isinstance(rank_a, Mapping) or isinstance(rank_b, Mapping):
        raise MultiFidelityError("kendall_tau needs two sequences or two mappings")
    else:
        xs, ys = list(rank_a), list(rank_b)
        if len(xs) != len(ys):
            raise MultiFidelityError("kendall_tau needs sequences of equal length")
    if not all(_finite(v) for v in (*xs, *ys)):
        raise MultiFidelityError("kendall_tau needs finite scores")
    n = len(xs)
    conc = disc = tie_x = tie_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = (xs[i] > xs[j]) - (xs[i] < xs[j])
            dy = (ys[i] > ys[j]) - (ys[i] < ys[j])
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tie_x += 1
            elif dy == 0:
                tie_y += 1
            elif dx == dy:
                conc += 1
            else:
                disc += 1
    denom = math.sqrt((conc + disc + tie_y) * (conc + disc + tie_x))
    return (conc - disc) / denom if denom > 0 else float("nan")


# --------------------------------------------------------------------- specs
@dataclass(frozen=True)
class RungSpec:
    """One fidelity rung.

    ``budget`` is a positive amount of whatever the target spends (steps, epochs, samples, seconds).
    Exactly one of ``keep_fraction`` (of the candidates entering the rung, rounded up) or ``top_k`` sets
    the global quota. ``min_per_niche`` survivors per feasible niche are guaranteed first, so the number of
    survivors is ``max(quota, protected)``; ``min_per_niche=0`` is plain global successive halving.

    ``sanity_ratio`` rejects catastrophic blow-ups only: with a positive reference ``r`` (the baseline when
    one is given, else the median of the rung's finite values), lower-is-better rejects ``v > r * ratio``
    and higher-is-better rejects ``v < r / ratio``; with ``r <= 0`` the allowed gap is
    ``(ratio - 1) * |r|``. Slow starters inside that band are untouched. ``None`` disables the check.

    ``progress_weight`` adds ``weight * (utility(last checkpoint) - utility(first checkpoint))`` to a
    candidate's score, in metric units, so a candidate still improving fast inside the rung can win a
    close call. Checkpoints come from ``Measurement.metrics["checkpoint/<budget>"]``.
    """

    name: str
    budget: float
    keep_fraction: float | None = None
    top_k: int | None = None
    min_per_niche: int = 1
    sanity_ratio: float | None = 2.0
    progress_weight: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise MultiFidelityError("rung name must be a non-empty string")
        if not _finite(self.budget) or self.budget <= 0:
            raise MultiFidelityError(f"rung {self.name!r}: budget must be finite and positive")
        if (self.keep_fraction is None) == (self.top_k is None):
            raise MultiFidelityError(f"rung {self.name!r}: set exactly one of keep_fraction or top_k")
        if self.keep_fraction is not None and not (_finite(self.keep_fraction) and 0 < self.keep_fraction <= 1):
            raise MultiFidelityError(f"rung {self.name!r}: keep_fraction must be in (0, 1]")
        if self.top_k is not None and (not isinstance(self.top_k, int) or isinstance(self.top_k, bool)
                                       or self.top_k < 1):
            raise MultiFidelityError(f"rung {self.name!r}: top_k must be an integer >= 1")
        if not isinstance(self.min_per_niche, int) or isinstance(self.min_per_niche, bool) or self.min_per_niche < 0:
            raise MultiFidelityError(f"rung {self.name!r}: min_per_niche must be an integer >= 0")
        if self.sanity_ratio is not None and not (_finite(self.sanity_ratio) and self.sanity_ratio > 1):
            raise MultiFidelityError(f"rung {self.name!r}: sanity_ratio must be finite and > 1, or None")
        if not _finite(self.progress_weight) or self.progress_weight < 0:
            raise MultiFidelityError(f"rung {self.name!r}: progress_weight must be finite and >= 0")

    def quota(self, n_entered: int) -> int:
        """Global survivor quota for ``n_entered`` candidates (before niche protection)."""
        if n_entered <= 0:
            return 0
        if self.top_k is not None:
            return min(self.top_k, n_entered)
        return max(1, min(n_entered, math.ceil(round(self.keep_fraction * n_entered, 9))))

    def to_dict(self) -> dict:
        return {"name": self.name, "budget": self.budget, "keep_fraction": self.keep_fraction, "top_k": self.top_k,
                "min_per_niche": self.min_per_niche, "sanity_ratio": self.sanity_ratio,
                "progress_weight": self.progress_weight}


@dataclass(frozen=True)
class MultiFidelityCandidate:
    """A candidate source plus its declared behavior descriptor (for example its architecture family)."""

    id: str
    source: bytes
    descriptor: Mapping[str, Any] = field(default_factory=dict)
    flags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise MultiFidelityError("candidate id must be a non-empty string")
        if not isinstance(self.source, (bytes, bytearray)):
            raise MultiFidelityError(f"candidate {self.id!r}: source must be bytes")
        object.__setattr__(self, "source", bytes(self.source))
        object.__setattr__(self, "descriptor", _frozen(self.descriptor))
        object.__setattr__(self, "flags", tuple(self.flags))


@dataclass(frozen=True)
class RungObservation:
    """One candidate measured at one rung. ``checkpoints`` are values at increasing budgets inside the rung."""

    candidate_id: str
    rung: str
    value: float
    ok: bool = True
    descriptor: Mapping[str, Any] = field(default_factory=dict)
    checkpoints: tuple[float, ...] = ()
    detail: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "descriptor", _frozen(self.descriptor))
        object.__setattr__(self, "checkpoints", tuple(self.checkpoints))

    @classmethod
    def from_measurement(cls, candidate_id: str, rung: str, m: Measurement) -> "RungObservation":
        """Read ``value``, ``descriptor`` and ``checkpoint/<budget>`` metrics from a :class:`Measurement`."""
        cps: list[tuple[float, float]] = []
        bad = False
        for k, v in dict(m.metrics or {}).items():
            if not str(k).startswith(CHECKPOINT_PREFIX):
                continue
            try:
                b = float(str(k)[len(CHECKPOINT_PREFIX):])
            except ValueError:
                bad = True
                continue
            if not math.isfinite(b):
                bad = True
                continue
            cps.append((b, float(v) if _finite(v) else float("nan")))
        cps.sort()
        values = tuple(v for _, v in cps) + ((float("nan"),) if bad else ())
        return cls(candidate_id, rung, m.value if _finite(m.value) else float("nan"), bool(m.ok),
                   dict(m.descriptor or {}), values, m.detail)

    def to_dict(self) -> dict:
        return {"candidate_id": self.candidate_id, "rung": self.rung, "ok": self.ok,
                "value": self.value if _finite(self.value) else None, "descriptor": _jsonable(self.descriptor),
                "checkpoints": [c if _finite(c) else None for c in self.checkpoints], "detail": self.detail}


def _jsonable(d: Mapping[str, Any]) -> dict:
    return {str(k): (v if isinstance(v, (str, int, bool)) or v is None or _finite(v) else str(v)) for k, v in d.items()}


# ------------------------------------------------------------------ decisions
@dataclass(frozen=True)
class Elimination:
    candidate_id: str
    reason: str                     # one of REASONS
    detail: str = ""

    def to_dict(self) -> dict:
        return {"candidate_id": self.candidate_id, "reason": self.reason, "detail": self.detail}


@dataclass(frozen=True)
class Scored:
    """A feasible candidate's score. ``utility`` is higher-is-better; ``adjusted`` adds learning progress."""

    candidate_id: str
    niche: tuple[str, ...]
    value: float
    utility: float
    progress: float
    adjusted: float

    def to_dict(self) -> dict:
        return {"candidate_id": self.candidate_id, "niche": list(self.niche), "value": self.value,
                "utility": self.utility, "progress": self.progress, "adjusted": self.adjusted}


@dataclass(frozen=True)
class NicheCoverage:
    niche: tuple[str, ...]
    feasible: int
    survivors: int

    @property
    def extinct(self) -> bool:
        return self.feasible > 0 and self.survivors == 0


@dataclass(frozen=True)
class RankInversion:
    """Rank agreement between the previous rung and this one, over the candidates measured at both."""

    previous_rung: str
    rung: str
    n_common: int
    tau: float | None                              # None when undefined
    inverted_pairs: tuple[tuple[str, str], ...]    # (ahead now, ahead before)

    @property
    def inverted(self) -> bool:
        """True when the cheaper rung's order is, on balance, reversed (negative Kendall tau)."""
        return self.tau is not None and self.tau < 0

    def to_dict(self) -> dict:
        return {"previous_rung": self.previous_rung, "rung": self.rung, "n_common": self.n_common, "tau": self.tau,
                "inverted": self.inverted, "inverted_pairs": [list(p) for p in self.inverted_pairs]}


@dataclass(frozen=True)
class RungDecision:
    rung: str
    budget: float
    quota: int
    survivors: tuple[str, ...]                     # best first; protected plus global
    protected_survivors: tuple[str, ...]           # kept by niche protection
    global_survivors: tuple[str, ...]              # kept by the global fill
    rescued: tuple[str, ...]                       # protected survivors plain global top-k would have cut
    eliminated: tuple[Elimination, ...]
    niche_coverage: tuple[NicheCoverage, ...]
    scores: tuple[Scored, ...]                     # every feasible candidate, best first
    sanity_reference: float | None
    rank_inversion_diagnostics: RankInversion | None = None

    @property
    def extinct_niches(self) -> tuple[tuple[str, ...], ...]:
        return tuple(c.niche for c in self.niche_coverage if c.extinct)

    def reason(self, candidate_id: str) -> str | None:
        for e in self.eliminated:
            if e.candidate_id == candidate_id:
                return e.reason
        return None

    def to_dict(self) -> dict:
        ri = self.rank_inversion_diagnostics
        return {"rung": self.rung, "budget": self.budget, "quota": self.quota, "survivors": list(self.survivors),
                "protected_survivors": list(self.protected_survivors),
                "global_survivors": list(self.global_survivors), "rescued": list(self.rescued),
                "eliminated": [e.to_dict() for e in self.eliminated],
                "niche_coverage": [{"niche": list(c.niche), "feasible": c.feasible, "survivors": c.survivors,
                                    "extinct": c.extinct} for c in self.niche_coverage],
                "scores": [s.to_dict() for s in self.scores], "sanity_reference": self.sanity_reference,
                "rank_inversion_diagnostics": ri.to_dict() if ri else None}


@dataclass(frozen=True)
class MultiFidelityResult:
    rungs: tuple[RungSpec, ...]
    decisions: tuple[RungDecision, ...]
    observations: tuple[tuple[RungObservation, ...], ...]
    cut_rejected: tuple[Elimination, ...]
    cut_reports: Mapping[str, CutReport]
    finalists: tuple[MultiFidelityCandidate, ...]  # survivors of the last rung, best first
    eval_calls: int

    @property
    def winner(self) -> MultiFidelityCandidate | None:
        """Best finalist at the highest fidelity. Still uncertified: send it to Tier-B."""
        return self.finalists[0] if self.finalists else None

    @property
    def rank_inversions(self) -> tuple[RankInversion, ...]:
        return tuple(d.rank_inversion_diagnostics for d in self.decisions if d.rank_inversion_diagnostics)

    def to_dict(self) -> dict:
        return {"rungs": [r.to_dict() for r in self.rungs], "decisions": [d.to_dict() for d in self.decisions],
                "observations": [[o.to_dict() for o in rung] for rung in self.observations],
                "cut_rejected": [e.to_dict() for e in self.cut_rejected],
                "finalists": [c.id for c in self.finalists], "winner": self.winner.id if self.winner else None,
                "eval_calls": self.eval_calls}


# --------------------------------------------------------------------- funnel
EvalFn = Callable[[bytes, RungSpec], Measurement]


class NicheProtectedFunnel:
    """Multi-fidelity successive halving with MAP-Elites niche protection and a pre-build cut-list.

    ``niche`` is a sequence of descriptor keys and/or :class:`~octave.archive.Axis` objects (numeric axes
    bucket the value exactly like a MAP-Elites cell), or a callable ``descriptor -> niche``. A candidate's
    declared descriptor overrides the measured one on shared keys, so a declared family stays fixed across
    rungs. ``inspect`` (for example ``adapter.inspect_source``) supplies the text and flags the cut-list
    scans; by default it is the UTF-8 source plus the candidate's flags.
    """

    def __init__(self, cutlist: CutList | None, rungs: Sequence[RungSpec], *, lower_is_better: bool = True,
                 niche: NicheSpec = ("niche",),
                 inspect: Callable[[bytes], Inspection | tuple[str, Sequence[str]]] | None = None):
        self.cutlist = cutlist if cutlist is not None else default_cutlist()
        self.rungs = tuple(rungs)
        if not self.rungs:
            raise MultiFidelityError("need at least one rung")
        if not all(isinstance(r, RungSpec) for r in self.rungs):
            raise MultiFidelityError("rungs must be RungSpec instances")
        if len({r.name for r in self.rungs}) != len(self.rungs):
            raise MultiFidelityError("rung names must be unique")
        if any(b.budget <= a.budget for a, b in zip(self.rungs, self.rungs[1:])):
            raise MultiFidelityError("rung budgets must be strictly increasing")
        if not callable(niche):
            niche = tuple(niche)
            if not niche or not all(isinstance(k, (str, Axis)) for k in niche):
                raise MultiFidelityError("niche must be a non-empty sequence of keys/Axis, or a callable")
        self.niche = niche
        self.lower_is_better = bool(lower_is_better)
        self.inspect = inspect

    @classmethod
    def for_engine(cls, engine, rungs: Sequence[RungSpec], *, niche: NicheSpec | None = None) -> "NicheProtectedFunnel":
        """Share an :class:`~octave.engine.OctaveEngine`'s cut-list, direction, inspector and archive axes."""
        a = engine.adapter
        return cls(engine.cutlist, rungs, lower_is_better=a.lower_is_better,
                   niche=niche if niche is not None else tuple(a.axes), inspect=a.inspect_source)

    # -- building blocks ------------------------------------------------------
    def check_cutlist(self, candidate: MultiFidelityCandidate) -> CutReport:
        """Fail closed: an inspector that raises is a violation, never a pass."""
        try:
            if self.inspect is None:
                text, flags = candidate.source.decode("utf-8", "replace"), ()
            else:
                got = self.inspect(candidate.source)
                text, flags = (got.text, got.flags) if isinstance(got, Inspection) else (got[0], tuple(got[1]))
            return self.cutlist.check(text, (*flags, *candidate.flags))
        except Exception as e:  # noqa: BLE001 - any inspector failure must block the candidate
            return CutReport(False, (Violation("inspect-error", f"cannot inspect candidate: {type(e).__name__}",
                                               "fail-closed"),), len(self.cutlist))

    def niche_of(self, descriptor: Mapping[str, Any]) -> tuple[str, ...]:
        """Niche tuple for a descriptor. Raises ``ValueError``/``KeyError`` when it cannot be formed."""
        if callable(self.niche):
            got = self.niche(descriptor)
            parts = tuple(got) if isinstance(got, (tuple, list)) else (got,)
            if not parts or any(p is None for p in parts):
                raise ValueError("niche callable returned an empty niche")
            return tuple(str(p) for p in parts)
        out = []
        for k in self.niche:
            if isinstance(k, Axis):
                if k.name not in descriptor:
                    raise KeyError(k.name)
                out.append(k.bucket(descriptor[k.name]))
            else:
                if k not in descriptor or descriptor[k] is None:
                    raise KeyError(k)
                out.append(str(descriptor[k]))
        return tuple(out)

    def _utility(self, value: float) -> float:
        return -value if self.lower_is_better else value

    def _blown_up(self, value: float, ref: float, ratio: float) -> bool:
        if ref > 0:
            return value > ref * ratio if self.lower_is_better else value < ref / ratio
        gap = (ratio - 1) * abs(ref)
        return value > ref + gap if self.lower_is_better else value < ref - gap

    def _rung(self, rung: RungSpec | int | str) -> RungSpec:
        if isinstance(rung, RungSpec):
            return rung
        if isinstance(rung, int) and not isinstance(rung, bool):
            return self.rungs[rung]
        for r in self.rungs:
            if r.name == rung:
                return r
        raise MultiFidelityError(f"unknown rung {rung!r}")

    # -- selection ------------------------------------------------------------
    def select_survivors(self, observations: Sequence[RungObservation], rung: RungSpec | int | str, *,
                         candidates: Mapping[str, MultiFidelityCandidate] | Sequence[MultiFidelityCandidate] | None = None,
                         previous: RungDecision | None = None, baseline: float | None = None) -> RungDecision:
        """Deterministic, side-effect-free selection for one rung.

        ``candidates`` lets the cut-list be re-verified for every observation; it is required whenever the
        cut-list has rules (fail closed). ``previous`` is the prior rung's decision, used for the rank
        inversion diagnostics. ``baseline`` (a finite value) replaces the rung median as sanity reference.
        """
        spec = self._rung(rung)
        cands = _index(candidates) if candidates is not None else None
        if cands is None and len(self.cutlist):
            raise MultiFidelityError("cut-list has rules: pass candidates so every observation can be verified")
        if baseline is not None and not _finite(baseline):
            raise MultiFidelityError("baseline must be finite")
        ids = [o.candidate_id for o in observations]
        if len(set(ids)) != len(ids):
            raise MultiFidelityError("duplicate candidate ids in observations")

        eliminated: list[Elimination] = []
        prelim: list[tuple[RungObservation, tuple[str, ...]]] = []
        for o in sorted(observations, key=lambda o: o.candidate_id):
            cid = o.candidate_id
            if o.rung != spec.name:
                eliminated.append(Elimination(cid, RUNG_MISMATCH, f"observed at {o.rung!r}"))
                continue
            cand = None
            if cands is not None:
                cand = cands.get(cid)
                if cand is None:
                    eliminated.append(Elimination(cid, UNKNOWN))
                    continue
                rep = self.check_cutlist(cand)
                if not rep.passed:
                    eliminated.append(Elimination(cid, CUT_LIST, ",".join(v.rule_id for v in rep.violations)))
                    continue
            if not o.ok:
                eliminated.append(Elimination(cid, NOT_OK, o.detail))
                continue
            if not _finite(o.value):
                eliminated.append(Elimination(cid, NON_FINITE, repr(o.value)))
                continue
            if not all(_finite(c) for c in o.checkpoints):
                eliminated.append(Elimination(cid, BAD_CHECKPOINT))
                continue
            desc = {**dict(o.descriptor), **(dict(cand.descriptor) if cand is not None else {})}
            try:
                niche = self.niche_of(desc)
            except Exception as e:  # noqa: BLE001 - a candidate without a niche cannot be protected or ranked
                eliminated.append(Elimination(cid, NO_NICHE, f"{type(e).__name__}: {e}"))
                continue
            prelim.append((o, niche))

        ref: float | None = None
        if prelim:
            ref = float(baseline) if baseline is not None else statistics.median(o.value for o, _ in prelim)
        scored: list[Scored] = []
        for o, niche in prelim:
            if spec.sanity_ratio is not None and self._blown_up(o.value, ref, spec.sanity_ratio):
                eliminated.append(Elimination(o.candidate_id, SANITY,
                                              f"value {o.value:.6g} vs reference {ref:.6g} (ratio {spec.sanity_ratio:g})"))
                continue
            u = self._utility(o.value)
            prog = (self._utility(o.checkpoints[-1]) - self._utility(o.checkpoints[0])) if len(o.checkpoints) > 1 else 0.0
            scored.append(Scored(o.candidate_id, niche, float(o.value), u, prog, u + spec.progress_weight * prog))
        scored.sort(key=lambda s: (-s.adjusted, -s.utility, s.candidate_id))

        quota = min(spec.quota(len(observations)), len(scored))
        by_niche: dict[tuple[str, ...], list[Scored]] = {}
        for s in scored:
            by_niche.setdefault(s.niche, []).append(s)
        protected = {s.candidate_id for group in by_niche.values() for s in group[: spec.min_per_niche]}
        fill = max(0, quota - len(protected))
        global_ids = [s.candidate_id for s in scored if s.candidate_id not in protected][:fill]
        keep = protected | set(global_ids)
        naive_top = {s.candidate_id for s in scored[:quota]}

        order = [s.candidate_id for s in scored]
        survivors = tuple(c for c in order if c in keep)
        for s in scored:
            if s.candidate_id not in keep:
                eliminated.append(Elimination(s.candidate_id, QUOTA, f"rank {order.index(s.candidate_id) + 1}"))
        eliminated.sort(key=lambda e: e.candidate_id)
        coverage = tuple(NicheCoverage(n, len(g), sum(s.candidate_id in keep for s in g))
                         for n, g in sorted(by_niche.items()))
        return RungDecision(
            rung=spec.name, budget=float(spec.budget), quota=quota, survivors=survivors,
            protected_survivors=tuple(c for c in order if c in protected),
            global_survivors=tuple(c for c in order if c in global_ids),
            rescued=tuple(c for c in order if c in protected and c not in naive_top),
            eliminated=tuple(eliminated), niche_coverage=coverage, scores=tuple(scored), sanity_reference=ref,
            rank_inversion_diagnostics=_inversion(previous, spec.name, scored) if previous is not None else None)

    # -- runner ---------------------------------------------------------------
    def run(self, candidates: Sequence[MultiFidelityCandidate], eval_fn: EvalFn, *,
            baseline: bytes | None = None) -> MultiFidelityResult:
        """Screen with the cut-list, then evaluate survivors rung by rung with ``eval_fn(source, rung)``.

        A cut-list violation is final before rung 0: ``eval_fn`` is never called for it. An ``eval_fn`` that
        raises or returns something other than a :class:`Measurement` is a failed observation. With
        ``baseline`` (a source), it is cut-list checked and measured at every rung, and its value becomes
        that rung's sanity reference; an unusable baseline raises instead of silently disabling the check.
        """
        cands = _index(candidates)
        reports: dict[str, CutReport] = {}
        cut: list[Elimination] = []
        alive: list[MultiFidelityCandidate] = []
        for cid in sorted(cands):
            rep = reports[cid] = self.check_cutlist(cands[cid])
            if rep.passed:
                alive.append(cands[cid])
            else:
                cut.append(Elimination(cid, CUT_LIST, ",".join(v.rule_id for v in rep.violations)))
        if baseline is not None:
            brep = self.check_cutlist(MultiFidelityCandidate("__baseline__", baseline))
            if not brep.passed:
                raise MultiFidelityError("baseline violates the cut-list: "
                                         + ", ".join(v.rule_id for v in brep.violations))

        calls = 0
        decisions: list[RungDecision] = []
        observed: list[tuple[RungObservation, ...]] = []
        previous: RungDecision | None = None
        for spec in self.rungs:
            ref = None
            if baseline is not None and alive:
                calls += 1
                bm = _call(eval_fn, baseline, spec)
                if not (isinstance(bm, Measurement) and bm.ok and _finite(bm.value)):
                    raise MultiFidelityError(f"baseline evaluation unusable at rung {spec.name!r}")
                ref = float(bm.value)
            obs = []
            for c in alive:
                calls += 1
                m = _call(eval_fn, c.source, spec)
                if isinstance(m, Measurement):
                    obs.append(RungObservation.from_measurement(c.id, spec.name, m))
                else:
                    obs.append(RungObservation(c.id, spec.name, float("nan"), False, detail=str(m)))
            dec = self.select_survivors(obs, spec, candidates=cands, previous=previous, baseline=ref)
            decisions.append(dec)
            observed.append(tuple(obs))
            keep = set(dec.survivors)
            alive = [c for c in alive if c.id in keep]
            previous = dec
        order = decisions[-1].survivors
        return MultiFidelityResult(self.rungs, tuple(decisions), tuple(observed), tuple(cut),
                                   MappingProxyType(reports), tuple(cands[c] for c in order), calls)


def _call(eval_fn: EvalFn, source: bytes, spec: RungSpec) -> Measurement | str:
    try:
        m = eval_fn(source, spec)
    except Exception as e:  # noqa: BLE001 - a crashed evaluation is a failed observation, never a pass
        return f"eval_error: {type(e).__name__}"
    return m if isinstance(m, Measurement) else f"eval_fn returned {type(m).__name__}, not Measurement"


def _index(candidates) -> dict[str, MultiFidelityCandidate]:
    items = list(candidates.values()) if isinstance(candidates, Mapping) else list(candidates)
    out: dict[str, MultiFidelityCandidate] = {}
    for c in items:
        if not isinstance(c, MultiFidelityCandidate):
            raise MultiFidelityError("candidates must be MultiFidelityCandidate instances")
        if c.id in out:
            raise MultiFidelityError(f"duplicate candidate id {c.id!r}")
        out[c.id] = c
    return out


def _inversion(previous: RungDecision, rung: str, scored: Sequence[Scored]) -> RankInversion:
    before = {s.candidate_id: s.utility for s in previous.scores}
    now = {s.candidate_id: s.utility for s in scored}
    common = sorted(set(before) & set(now))
    tau = kendall_tau({k: before[k] for k in common}, {k: now[k] for k in common}) if len(common) > 1 else float("nan")
    pairs = []
    for i, a in enumerate(common):
        for b in common[i + 1:]:
            if (before[a] - before[b]) * (now[a] - now[b]) < 0:
                pairs.append((a, b) if now[a] > now[b] else (b, a))
    return RankInversion(previous.rung, rung, len(common), tau if math.isfinite(tau) else None, tuple(sorted(pairs)))
