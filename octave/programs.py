"""Typed inference-program genome, Pareto surrogate, and structural ProgramProposer (Octave-X).

Replaces local numeric knob perturbation with non-local computational-program search over
{model_tier, deploy_precision, adapter_sha, budget_policy, k_samples, verifier, solver_binding,
escalation_policy, cache_policy}. Pure Python stdlib.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from ._canon import canon_json, sha256_text
from .archive import Axis
from .items import FailureBucket, HeadroomAllocator, HeadroomReport, ProposalSpec


class ProgramError(Exception):
    """Malformed or invalid ProgramGenome."""


VALID_VERIFIERS = ("none", "calibrated", "mechanical", "counterexample")
VALID_CACHES = ("none", "verifier_gated_l1a")


@dataclass(frozen=True)
class ProgramGenome:
    """Canonical typed inference program describing the full deployed execution architecture."""
    model_tier: str
    deploy_precision: str = "q4"                      # e.g. "q4", "q4+fp16_lora", "bf16"
    adapter_sha: str | None = None                    # unmerged overlay adapter SHA-256
    budget_policy: Mapping[str, Any] = field(default_factory=lambda: {"mode": "raw"})
    k_samples: int = 1
    verifier: str = "none"
    solver_binding: str | None = None                 # e.g. "exact_spec_solver", "python_tir"
    escalation_policy: Mapping[str, Any] = field(default_factory=lambda: {"mode": "none"})
    cache_policy: str = "none"

    def __post_init__(self) -> None:
        if not isinstance(self.model_tier, str) or not self.model_tier.strip():
            raise ProgramError("model_tier must be a non-empty string")
        if not isinstance(self.deploy_precision, str) or not self.deploy_precision.strip():
            raise ProgramError("deploy_precision must be a non-empty string")
        if isinstance(self.k_samples, bool) or not isinstance(self.k_samples, int) or self.k_samples < 1:
            raise ProgramError("k_samples must be an integer >= 1")
        if self.verifier not in VALID_VERIFIERS:
            raise ProgramError(f"verifier must be one of {VALID_VERIFIERS}, got {self.verifier!r}")
        if self.cache_policy not in VALID_CACHES:
            raise ProgramError(f"cache_policy must be one of {VALID_CACHES}, got {self.cache_policy!r}")
        if not isinstance(self.budget_policy, Mapping) or "mode" not in self.budget_policy:
            raise ProgramError("budget_policy must be a mapping containing 'mode'")
        if not isinstance(self.escalation_policy, Mapping) or "mode" not in self.escalation_policy:
            raise ProgramError("escalation_policy must be a mapping containing 'mode'")

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_tier": self.model_tier,
            "deploy_precision": self.deploy_precision,
            "adapter_sha": self.adapter_sha,
            "budget_policy": dict(self.budget_policy),
            "k_samples": self.k_samples,
            "verifier": self.verifier,
            "solver_binding": self.solver_binding,
            "escalation_policy": dict(self.escalation_policy),
            "cache_policy": self.cache_policy,
        }

    def encode(self) -> bytes:
        return canon_json(self.to_dict()).encode("utf-8")

    def sha256(self) -> str:
        return sha256_text(canon_json(self.to_dict()))

    @classmethod
    def decode(cls, blob: bytes) -> "ProgramGenome":
        try:
            d = json.loads(blob.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ProgramError(f"invalid ProgramGenome JSON: {e}") from None
        if not isinstance(d, Mapping):
            raise ProgramError("ProgramGenome payload must be a JSON object")
        try:
            return cls(
                model_tier=d["model_tier"],
                deploy_precision=d.get("deploy_precision", "q4"),
                adapter_sha=d.get("adapter_sha"),
                budget_policy=d.get("budget_policy", {"mode": "raw"}),
                k_samples=int(d.get("k_samples", 1)),
                verifier=d.get("verifier", "none"),
                solver_binding=d.get("solver_binding"),
                escalation_policy=d.get("escalation_policy", {"mode": "none"}),
                cache_policy=d.get("cache_policy", "none"),
            )
        except (KeyError, TypeError, ValueError) as e:
            raise ProgramError(f"malformed ProgramGenome: {e}") from None

    def feature_vector(self) -> list[float]:
        """Compact numeric feature representation for the stdlib Ridge surrogate."""
        bmode = str(self.budget_policy.get("mode", "raw"))
        emode = str(self.escalation_policy.get("mode", "none"))
        return [
            1.0,
            1.0 if self.adapter_sha else 0.0,
            1.0 if "lora" in self.deploy_precision.lower() else 0.0,
            1.0 if bmode == "calm_close" else 0.0,
            1.0 if bmode == "anytime_probe" else 0.0,
            math.log2(float(self.k_samples)),
            1.0 if self.verifier in ("mechanical", "counterexample") else 0.0,
            1.0 if self.verifier == "counterexample" else 0.0,
            1.0 if self.solver_binding else 0.0,
            1.0 if emode != "none" else 0.0,
            1.0 if self.cache_policy == "verifier_gated_l1a" else 0.0,
        ]


def pareto_axes(
    *,
    cost_edges: Sequence[float] = (0.001, 0.003, 0.008, 0.02),
    latency_edges: Sequence[float] = (1.0, 5.0, 20.0),
) -> tuple[Axis, ...]:
    """Standard MAP-Elites axes turning the archive into a deployed Pareto frontier."""
    return (
        Axis.numeric("cost_per_correct", cost_edges),
        Axis.numeric("p95_latency_s", latency_edges),
        Axis.categorical("deploy_target"),
    )


# ---------------------------------------------------------- stdlib ridge solver
def _solve_linear(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (stdlib only)."""
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[piv][col]) < 1e-12:
            continue
        mat[col], mat[piv] = mat[piv], mat[col]
        div = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= div
        for r in range(n):
            if r == col:
                continue
            fac = mat[r][col]
            if fac != 0.0:
                for j in range(col, n + 1):
                    mat[r][j] -= fac * mat[col][j]
    return [mat[i][n] for i in range(n)]


def _fit_ridge(xs: Sequence[Sequence[float]], ys: Sequence[float], ridge: float = 1.0) -> list[float]:
    d = len(xs[0])
    xtx = [[0.0] * d for _ in range(d)]
    xty = [0.0] * d
    for x, y in zip(xs, ys):
        for i in range(d):
            xty[i] += x[i] * y
            for j in range(d):
                xtx[i][j] += x[i] * x[j]
    for i in range(d):
        xtx[i][i] += ridge if i > 0 else 1e-4
    return _solve_linear(xtx, xty)


class ParetoSurrogate:
    """Lightweight stdlib Ridge surrogate predicting (accuracy, cost_usd) for ProgramGenomes."""

    def __init__(self, *, ridge: float = 1.0, cost_weight: float = 10.0):
        self.ridge = ridge
        self.cost_weight = cost_weight
        self._xs: list[list[float]] = []
        self._accs: list[float] = []
        self._costs: list[float] = []
        self._w_acc: list[float] | None = None
        self._w_cost: list[float] | None = None

    def observe(self, genome: ProgramGenome, accuracy: float, cost_usd: float) -> None:
        if not (math.isfinite(accuracy) and math.isfinite(cost_usd)):
            raise ProgramError("surrogate observations must be finite")
        self._xs.append(genome.feature_vector())
        self._accs.append(float(accuracy))
        self._costs.append(float(cost_usd))
        self._w_acc = _fit_ridge(self._xs, self._accs, ridge=self.ridge)
        self._w_cost = _fit_ridge(self._xs, self._costs, ridge=self.ridge)

    def predict(self, genome: ProgramGenome) -> tuple[float, float]:
        if self._w_acc is None or self._w_cost is None:
            return 0.5, 0.005
        fv = genome.feature_vector()
        acc = max(0.0, min(1.0, sum(w * v for w, v in zip(self._w_acc, fv))))
        cost = max(1e-6, sum(w * v for w, v in zip(self._w_cost, fv)))
        return acc, cost

    def acquisition(self, genome: ProgramGenome, *, eval_cost_usd: float = 1.0) -> float:
        acc, cost = self.predict(genome)
        return (acc - self.cost_weight * cost) / max(eval_cost_usd, 1e-6)


# ----------------------------------------------------------- structural proposer
@dataclass(frozen=True)
class CandidateProposal:
    genome: ProgramGenome
    spec: ProposalSpec
    score: float


class ProgramProposer:
    """Headroom-driven structural proposer replacing local numeric perturbation.

    Inspects the champion's :class:`HeadroomReport`, enumerates non-local structural
    interventions aimed at the largest actionable failure buckets, filters out every
    underpowered candidate via :class:`HeadroomAllocator`, and ranks survivors using
    :class:`ParetoSurrogate`.
    """

    def __init__(
        self,
        *,
        allocator: HeadroomAllocator | None = None,
        surrogate: ParetoSurrogate | None = None,
        escalation_tier: str = "tier_large",
        solver_name: str = "exact_spec_solver",
        adapter_candidates: Sequence[str] = (),
        seed: int = 0,
    ):
        self.allocator = allocator or HeadroomAllocator()
        self.surrogate = surrogate or ParetoSurrogate()
        self.escalation_tier = escalation_tier
        self.solver_name = solver_name
        self.adapter_candidates = tuple(adapter_candidates)
        self.rng = random.Random(seed)
        self._report: HeadroomReport | None = None
        self._tried: set[str] = set()

    def update_diagnostics(self, report: HeadroomReport, champion: ProgramGenome | None = None) -> None:
        self._report = report
        if champion is not None:
            self.surrogate.observe(champion, report.pooled_accuracy, report.total_cost_usd / max(report.n_items, 1))

    def enumerate_interventions(self, base: ProgramGenome, report: HeadroomReport) -> list[CandidateProposal]:
        raw: list[tuple[ProgramGenome, ProposalSpec]] = []
        d = base.to_dict()

        # 1. Truncated failures -> calm-close or anytime-probe compute control
        if report.bucket_counts.get(FailureBucket.TRUNCATED.value, 0) > 0:
            if base.budget_policy.get("mode") == "raw":
                g1 = ProgramGenome(**{**d, "budget_policy": {"mode": "calm_close", "think_cap": 12000, "answer_cap": 4000}})
                raw.append((g1, ProposalSpec("add_calm_close", FailureBucket.TRUNCATED, 0.45)))
            g2 = ProgramGenome(**{**d, "budget_policy": {"mode": "anytime_probe", "probe_interval": 4000}})
            raw.append((g2, ProposalSpec("add_anytime_probe", FailureBucket.TRUNCATED, 0.55)))

        # 2. Unclosed / unparsed -> bind native-grammar deterministic solver
        if report.bucket_counts.get(FailureBucket.UNCLOSED_UNPARSED.value, 0) > 0 and not base.solver_binding:
            g = ProgramGenome(**{**d, "solver_binding": self.solver_name})
            raw.append((g, ProposalSpec("bind_exact_solver", FailureBucket.UNCLOSED_UNPARSED, 0.70)))

        # 3. Selection gap -> widen sampling + upgrade to mechanical/counterexample verifier
        if report.bucket_counts.get(FailureBucket.SELECTION_GAP.value, 0) > 0:
            next_k = min(16, max(4, base.k_samples * 2))
            if base.verifier not in ("mechanical", "counterexample"):
                g1 = ProgramGenome(**{**d, "k_samples": next_k, "verifier": "mechanical", "cache_policy": "verifier_gated_l1a"})
                raw.append((g1, ProposalSpec("mechanical_verifier_k", FailureBucket.SELECTION_GAP, 0.50)))
            if base.verifier != "counterexample":
                g2 = ProgramGenome(**{**d, "k_samples": next_k, "verifier": "counterexample", "cache_policy": "verifier_gated_l1a"})
                raw.append((g2, ProposalSpec("counterexample_verifier", FailureBucket.SELECTION_GAP, 0.60)))

        # 4. Transfer gap -> per-item vote-margin escalation OR unmerged FP16 LoRA overlay
        if report.bucket_counts.get(FailureBucket.TRANSFER_GAP.value, 0) > 0:
            if base.escalation_policy.get("mode") == "none":
                g1 = ProgramGenome(**{
                    **d,
                    "k_samples": max(4, base.k_samples),
                    "escalation_policy": {"mode": "vote_margin", "margin_tau": 0.5, "closed_tau": 0.75, "target_tier": self.escalation_tier},
                })
                raw.append((g1, ProposalSpec("vote_margin_escalation", FailureBucket.TRANSFER_GAP, 0.55)))
            for asha in self.adapter_candidates:
                if asha != base.adapter_sha:
                    g2 = ProgramGenome(**{**d, "adapter_sha": asha, "deploy_precision": "q4+fp16_lora"})
                    raw.append((g2, ProposalSpec(f"attach_unmerged_lora_{asha[:8]}", FailureBucket.TRANSFER_GAP, 0.40)))

        # 5. Knowledge-bound -> bind exact external table/solver or escalate tier
        if report.bucket_counts.get(FailureBucket.KNOWLEDGE_BOUND.value, 0) > 0:
            if not base.solver_binding:
                g1 = ProgramGenome(**{**d, "solver_binding": self.solver_name})
                raw.append((g1, ProposalSpec("externalize_knowledge_solver", FailureBucket.KNOWLEDGE_BOUND, 0.50)))
            if base.escalation_policy.get("mode") == "none":
                g2 = ProgramGenome(**{**d, "escalation_policy": {"mode": "knowledge_route", "target_tier": self.escalation_tier}})
                raw.append((g2, ProposalSpec("escalate_knowledge_tier", FailureBucket.KNOWLEDGE_BOUND, 0.45)))

        admitted: list[CandidateProposal] = []
        seen_shas: set[str] = {base.sha256()}
        for g, spec in raw:
            sha = g.sha256()
            if sha in seen_shas or sha in self._tried:
                continue
            dec = self.allocator.gate_proposal(spec, report)
            if not dec.admitted:
                continue
            seen_shas.add(sha)
            score = self.surrogate.acquisition(g, eval_cost_usd=max(spec.eval_cost_usd, 1.0)) + dec.predicted_lift
            admitted.append(CandidateProposal(g, spec, score))

        admitted.sort(key=lambda c: (-c.score, c.genome.sha256()))
        return admitted

    def __call__(self, champion_source: bytes, iteration: int, octave) -> bytes | None:
        base = ProgramGenome.decode(champion_source)
        if self._report is None:
            return None
        cands = self.enumerate_interventions(base, self._report)
        if not cands:
            return None
        pick = cands[0]
        self._tried.add(pick.genome.sha256())
        return pick.genome.encode()
