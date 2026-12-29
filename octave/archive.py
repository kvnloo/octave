"""MAP-Elites niche archive and the two-tier (Tier-S -> Tier-B) funnel.

The archive keeps one elite per behavioral cell, so a win in one regime can never
silently evict a structurally different rival. Cells are keyed by arbitrary descriptors
(for example ``(latency_bucket, memory_bucket)`` or ``(problem_class, algorithm_family)``).

The funnel is the cost control: a cheap Tier-S screen discards most candidates, and only
survivors pay for the strict, seed-disjoint Tier-B certification.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .evidence import Decision, INCONCLUSIVE, decide, decide_sequential, interleaved_run, paired_diffs


# ------------------------------------------------------------------- archive
@dataclass(frozen=True)
class Axis:
    """One behavioral axis. Numeric axes bucket by ``edges``; categorical axes pass through."""

    name: str
    edges: tuple[float, ...] = ()

    @classmethod
    def numeric(cls, name: str, edges: Sequence[float]) -> "Axis":
        e = tuple(float(x) for x in edges)
        if not e or list(e) != sorted(set(e)):
            raise ValueError(f"axis {name!r}: edges must be non-empty, strictly increasing")
        return cls(name, e)

    @classmethod
    def categorical(cls, name: str) -> "Axis":
        return cls(name)

    def bucket(self, value: Any) -> str:
        if not self.edges:
            return str(value)
        v = float(value)
        if v != v:
            raise ValueError(f"axis {self.name!r}: NaN descriptor")
        return f"{self.name}:{bisect.bisect_right(self.edges, v)}"


@dataclass(frozen=True)
class Entry:
    sha256: str
    fitness: float                       # higher is always better
    descriptor: tuple[tuple[str, str], ...]
    parent_sha256: str | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)


ELITE, REPLACED, RIVAL, DOMINATED = "elite", "replaced", "rival", "dominated"


class MapElitesArchive:
    def __init__(self, axes: Sequence[Axis], rival_margin: float = 0.03, max_rivals: int = 4,
                 path: str | Path | None = None):
        if not axes:
            raise ValueError("need at least one axis")
        if len({a.name for a in axes}) != len(axes):
            raise ValueError("axis names must be unique")
        self.axes = tuple(axes)
        self.rival_margin, self.max_rivals = rival_margin, max_rivals
        self.path = Path(path) if path else None
        self._cells: dict[str, dict] = {}
        if self.path and self.path.exists():
            self._cells = json.loads(self.path.read_text()).get("cells", {})

    # -- keys ---------------------------------------------------------------
    def cell_key(self, descriptor: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
        missing = [a.name for a in self.axes if a.name not in descriptor]
        if missing:
            raise ValueError(f"descriptor missing axes: {missing}")
        return tuple((a.name, a.bucket(descriptor[a.name])) for a in self.axes)

    @staticmethod
    def _id(key: tuple[tuple[str, str], ...]) -> str:
        return "|".join(f"{n}={b}" for n, b in key)

    # -- update -------------------------------------------------------------
    def insert(self, sha256: str, fitness: float, descriptor: Mapping[str, Any],
               parent_sha256: str | None = None, meta: Mapping[str, Any] | None = None) -> str:
        """Insert a certified candidate. Returns elite | replaced | rival | dominated."""
        if fitness != fitness or fitness in (float("inf"), float("-inf")):
            raise ValueError("fitness must be finite")
        cid = self._id(self.cell_key(descriptor))
        e = {"sha256": sha256, "fitness": float(fitness), "parent_sha256": parent_sha256,
             "meta": dict(meta or {})}
        cell = self._cells.setdefault(cid, {"elite": None, "rivals": []})
        el = cell["elite"]
        if el is None:
            cell["elite"], status = e, ELITE
        elif el["sha256"] == sha256:
            status = DOMINATED if fitness <= el["fitness"] else REPLACED
            if status == REPLACED:
                cell["elite"] = e
        elif fitness > el["fitness"]:
            cell["rivals"].append(el)
            cell["elite"], status = e, REPLACED
        elif el["fitness"] != 0 and (el["fitness"] - fitness) / abs(el["fitness"]) <= self.rival_margin:
            cell["rivals"].append(e)
            status = RIVAL
        else:
            status = DOMINATED
        uniq = {r["sha256"]: r for r in cell["rivals"] if r["sha256"] != cell["elite"]["sha256"]}
        cell["rivals"] = sorted(uniq.values(), key=lambda r: -r["fitness"])[: self.max_rivals]
        self.save()
        return status

    # -- queries ------------------------------------------------------------
    def cells(self) -> dict[str, dict]:
        return {k: v for k, v in self._cells.items() if v["elite"]}

    def elite(self, descriptor: Mapping[str, Any]) -> dict | None:
        c = self._cells.get(self._id(self.cell_key(descriptor)))
        return c["elite"] if c else None

    def rivals(self, descriptor: Mapping[str, Any]) -> list[dict]:
        c = self._cells.get(self._id(self.cell_key(descriptor)))
        return list(c["rivals"]) if c else []

    def best(self) -> dict | None:
        es = [c["elite"] for c in self.cells().values()]
        return max(es, key=lambda e: e["fitness"]) if es else None

    def coverage(self) -> int:
        return len(self.cells())

    # -- persistence --------------------------------------------------------
    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), prefix=self.path.name + ".")
        with os.fdopen(fd, "w") as f:
            json.dump({"schema": 1, "cells": self._cells}, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp, self.path)


# -------------------------------------------------------------------- seeds
def holdout_seeds(master: int, n: int, exclude: Sequence[int] = (), test: int = 0) -> list[int]:
    """Hash-locked Tier-B seeds, guaranteed disjoint from every ``exclude`` (tuning) seed.

    ``test`` is the index of the Tier-B test in its campaign. Every test gets its own seeds: a proposer that keeps
    building on near misses would otherwise learn the luck of one fixed set and "confirm" gains that do not exist.
    """
    out: list[int] = []
    bad = set(exclude)
    key = f"holdout:{master}:{test}" if test else f"holdout:{master}"
    i = 0
    while len(out) < n:
        h = hashlib.sha256(f"{key}:{i}".encode()).digest()
        s = int.from_bytes(h[:6], "big")
        i += 1
        if s not in bad and s not in out:
            out.append(s)
    return out


# -------------------------------------------------------------------- funnel
@dataclass
class FunnelConfig:
    scheme: str = "ABBA"
    n_blocks: int = 12
    alpha: float = 0.05
    min_effect: float = 0.0
    relative: bool = True               # Tier-B differences as a fraction of the baseline
    screen_gain: float = 0.0            # Tier-S must beat the champion by this fraction
    master_seed: int = 0
    n_boot: int = 2000
    rule: str = "fixed"                 # "fixed": n_blocks pairs | "sequential": run pairs until the evidence is in
    target_effect: float = 0.0          # sequential: the smallest gain worth having (> min_effect)
    sigma: float = 0.0                  # sequential: spread of the A/A paired differences
    max_pairs: int = 60                 # sequential: give up (INCONCLUSIVE) after this many pairs
    budget: int = 100                   # sequential: Tier-B tests that share the campaign's error budget ``alpha``


@dataclass
class FunnelResult:
    stage: str                          # "tier_s" (stopped at screen) | "tier_b"
    passed_screen: bool
    screen_reason: str = ""
    decision: Decision | None = None
    fitness: float | None = None        # Tier-B candidate mean, higher is better
    seeds: list[int] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        if self.decision is not None:
            return self.decision.verdict
        return "REJECT" if not self.passed_screen else INCONCLUSIVE


def tier_s_passes(champion: float, candidate: float, lower_is_better: bool, gain: float) -> bool:
    """Screen: the candidate must be at least ``gain`` (a fraction) better than the champion."""
    if candidate != candidate or candidate in (float("inf"), float("-inf")):
        return False
    margin = abs(champion) * gain
    return candidate <= champion - margin if lower_is_better else candidate >= champion + margin


def run_tier_b(run_champion: Callable[[int], float], run_candidate: Callable[[int], float],
               lower_is_better: bool, cfg: FunnelConfig, exclude_seeds: Sequence[int] = (), *,
               test: int = 0, promotions: int = 0) -> FunnelResult:
    """Strict holdout certification: interleaved paired runs on seed-disjoint holdout seeds, fresh per ``test``."""
    if cfg.rule == "sequential":
        return _run_sequential(run_champion, run_candidate, lower_is_better, cfg, exclude_seeds, test, promotions)
    if cfg.rule != "fixed":
        raise ValueError(f"unknown Tier-B rule {cfg.rule!r}")
    seeds = holdout_seeds(cfg.master_seed, cfg.n_blocks, exclude_seeds, test)
    obs = interleaved_run(run_champion, run_candidate, seeds, cfg.scheme)
    diffs = paired_diffs(obs, lower_is_better, relative=cfg.relative)
    dec = decide(diffs, alpha=cfg.alpha, min_effect=cfg.min_effect, n_boot=cfg.n_boot, seed=cfg.master_seed)
    cand_vals = [o.value for o in obs if o.arm == "B"]
    mean = sum(cand_vals) / len(cand_vals)
    return FunnelResult("tier_b", True, "", dec, -mean if lower_is_better else mean, seeds)


def _run_sequential(run_champion, run_candidate, lower_is_better, cfg, exclude_seeds, test, promotions) -> FunnelResult:
    if test >= cfg.budget:
        raise ValueError(f"the error budget of {cfg.budget} Tier-B tests is spent; start a new campaign")
    seeds = holdout_seeds(cfg.master_seed, cfg.max_pairs, exclude_seeds, test)
    values: list[float] = []

    def gain() -> float:
        s = seeds[len(values)]
        if s & 1:                       # the seed decides the order, so drift does not favour either side
            a, b = run_champion(s), run_candidate(s)
        else:
            b, a = run_candidate(s), run_champion(s)
        values.append(b)
        d = a - b if lower_is_better else b - a
        if not cfg.relative:
            return d
        return d / abs(a) if a else float("nan")
    dec = decide_sequential(gain, alpha=cfg.alpha * (promotions + 1) / cfg.budget, min_effect=cfg.min_effect,
                            target_effect=cfg.target_effect, sigma=cfg.sigma, max_pairs=cfg.max_pairs,
                            n_boot=cfg.n_boot, seed=cfg.master_seed)
    mean = sum(values) / len(values)
    return FunnelResult("tier_b", True, "", dec, -mean if lower_is_better else mean, seeds[:len(values)])


class Funnel:
    """Tier-S screen then Tier-B certification, with one config and one direction."""

    def __init__(self, cfg: FunnelConfig | None = None, lower_is_better: bool = True):
        self.cfg = cfg or FunnelConfig()
        self.lower_is_better = lower_is_better

    def screen(self, champion: float, candidate: float) -> bool:
        return tier_s_passes(champion, candidate, self.lower_is_better, self.cfg.screen_gain)

    def certify(self, run_champion: Callable[[int], float], run_candidate: Callable[[int], float],
                exclude_seeds: Sequence[int] = (), *, test: int = 0, promotions: int = 0) -> FunnelResult:
        return run_tier_b(run_champion, run_candidate, self.lower_is_better, self.cfg, exclude_seeds,
                          test=test, promotions=promotions)
