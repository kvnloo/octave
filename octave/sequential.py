"""Always-valid sequential testing and deployed-artifact Pareto certification (Octave-X).

Prevents BF16-proxy illusions and macro-weighting distortion by certifying ONLY the
actual deployed artifact on pooled per-item outcomes (with optional avg@k) and
anytime-valid sequential stopping. Pure Python stdlib.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .evidence import INCONCLUSIVE, KEEP, REJECT, paired_bootstrap_ci, sign_test_pvalue
from .items import ItemLedgerError, ItemRecord, records_digest


class DeployedCertError(Exception):
    """Fail-closed deployed certification error."""


@dataclass(frozen=True)
class SequentialResult:
    verdict: str                    # KEEP | REJECT | INCONCLUSIVE
    n_items: int
    baseline_acc: float
    candidate_acc: float
    acc_delta: float
    acc_ci_low: float
    acc_ci_high: float
    sign_p: float
    e_value: float                  # always-valid e-process wealth (>= 1/alpha certifies KEEP)
    baseline_cost_per_correct: float
    candidate_cost_per_correct: float
    cost_reduction_frac: float
    deploy_precision: str
    baseline_digest: str
    candidate_digest: str
    reason: str


def _always_valid_evalue(diffs: Sequence[float], *, min_effect: float = 0.0) -> float:
    """Ville-inequality-valid betting e-process over bounded paired diffs in [-1, 1].

    For each paired difference d_i in [-1, 1], let x_i = (d_i - min_effect) / (1 + abs(min_effect)) in [-1, 1].
    Under H0: E[x_i] <= 0, for any fixed betting fraction lam in (0, 1):
      1 + lam * x_i > 0  and  E[1 + lam * x_i] <= 1,
    so M_t(lam) = prod_{i=1..t} (1 + lam * x_i) is an exact nonnegative supermartingale
    with zero penalty on ties (d_i == 0). Mixing over a fixed grid stays valid at all stopping times.
    """
    if not diffs:
        return 1.0
    denom = 1.0 + abs(min_effect)
    lambdas = (0.05, 0.15, 0.30, 0.50, 0.70)
    log_terms: list[float] = []
    for lam in lambdas:
        s = 0.0
        for d in diffs:
            x = max(-1.0, min(1.0, (d - min_effect) / denom))
            s += math.log(max(1e-12, 1.0 + lam * x))
        log_terms.append(s)
    m = max(log_terms)
    avg = sum(math.exp(lt - m) for lt in log_terms) / len(log_terms)
    return math.exp(min(700.0, m + math.log(max(avg, 1e-300))))


class SequentialDeployedGate:
    """Certify a candidate on deployed per-item records using pooled accuracy and cost Pareto rules."""

    def __init__(
        self,
        *,
        required_deploy_precision: str,
        alpha: float = 0.05,
        min_items: int = 20,
        min_acc_gain: float = 0.0,
        max_acc_loss_for_cost_win: float = 0.01,
        min_cost_reduction: float = 0.20,
        n_boot: int = 4000,
        seed: int = 0,
    ):
        if not isinstance(required_deploy_precision, str) or not required_deploy_precision.strip():
            raise DeployedCertError("required_deploy_precision must be non-empty")
        if not (0.0 < alpha < 0.5):
            raise DeployedCertError("alpha must be in (0, 0.5)")
        if min_items < 1:
            raise DeployedCertError("min_items must be >= 1")
        self.required_deploy_precision = required_deploy_precision
        self.alpha = alpha
        self.min_items = min_items
        self.min_acc_gain = min_acc_gain
        self.max_acc_loss_for_cost_win = max_acc_loss_for_cost_win
        self.min_cost_reduction = min_cost_reduction
        self.n_boot = n_boot
        self.seed = seed

    def evaluate(
        self,
        baseline: Sequence[ItemRecord],
        candidate: Sequence[ItemRecord],
        *,
        candidate_deploy_precision: str,
        mode: str = "accuracy_or_pareto",
    ) -> SequentialResult:
        """Certify matched records via accuracy, Pareto cost, or either path."""
        if mode not in ("accuracy_only", "pareto_only", "accuracy_or_pareto"):
            raise DeployedCertError(f"unknown deployed certification mode: {mode!r}")
        if candidate_deploy_precision != self.required_deploy_precision:
            raise DeployedCertError(
                f"proxy artifact refused: got deploy_precision={candidate_deploy_precision!r}, "
                f"required {self.required_deploy_precision!r}"
            )
        if not baseline or not candidate:
            raise DeployedCertError("baseline and candidate record lists must be non-empty")
        b_dig = records_digest(baseline)
        c_dig = records_digest(candidate)
        b_map = {r.item_id: r for r in baseline}
        c_map = {r.item_id: r for r in candidate}
        if set(b_map) != set(c_map):
            raise DeployedCertError("baseline and candidate must cover the exact same item_id set")

        ids = sorted(b_map)
        n = len(ids)
        b_acc = sum(b_map[i].outcome for i in ids) / n
        c_acc = sum(c_map[i].outcome for i in ids) / n
        diffs = [c_map[i].outcome - b_map[i].outcome for i in ids]
        acc_delta = c_acc - b_acc

        b_cost = sum(b_map[i].cost_usd for i in ids)
        c_cost = sum(c_map[i].cost_usd for i in ids)
        b_ok = sum(b_map[i].outcome for i in ids)
        c_ok = sum(c_map[i].outcome for i in ids)
        b_cpc = (b_cost / b_ok) if b_ok > 0 else float("inf")
        c_cpc = (c_cost / c_ok) if c_ok > 0 else float("inf")
        cost_red = (1.0 - c_cpc / b_cpc) if (math.isfinite(b_cpc) and b_cpc > 0 and math.isfinite(c_cpc)) else 0.0

        lo, hi = paired_bootstrap_ci(diffs, alpha=self.alpha, n_boot=self.n_boot, seed=self.seed)
        p = sign_test_pvalue(diffs, alternative="greater")
        eval_e = _always_valid_evalue(diffs, min_effect=self.min_acc_gain)

        if n < self.min_items:
            return SequentialResult(
                INCONCLUSIVE, n, b_acc, c_acc, acc_delta, lo, hi, p, eval_e,
                b_cpc, c_cpc, cost_red, candidate_deploy_precision, b_dig, c_dig,
                f"need >= {self.min_items} matched items (got {n})",
            )

        # Path 1: Strict accuracy improvement (paired CI + sign test OR always-valid e-process)
        acc_win = (lo > self.min_acc_gain and p < self.alpha) or (eval_e >= 1.0 / self.alpha and lo > self.min_acc_gain)
        # Path 2: Pareto cost-per-correct improvement at non-inferior pooled accuracy
        pareto_win = (
            mode != "accuracy_only"
            and cost_red > 0.0
            and cost_red >= self.min_cost_reduction
            and lo >= -self.max_acc_loss_for_cost_win
            and acc_delta >= -self.max_acc_loss_for_cost_win
        )

        if mode != "pareto_only" and acc_win:
            verdict, reason = KEEP, "pooled deployed accuracy gain certified"
        elif pareto_win:
            verdict, reason = KEEP, f"deployed Pareto cost reduction {cost_red:.1%} at non-inferior accuracy"
        elif hi <= -self.max_acc_loss_for_cost_win:
            verdict, reason = REJECT, "candidate regresses deployed pooled accuracy"
        elif mode == "accuracy_only" and hi <= self.min_acc_gain:
            verdict, reason = REJECT, "CI upper bound does not clear min_acc_gain"
        else:
            verdict, reason = INCONCLUSIVE, "insufficient evidence to promote or reject"

        return SequentialResult(
            verdict, n, b_acc, c_acc, acc_delta, lo, hi, p, eval_e,
            b_cpc, c_cpc, cost_red, candidate_deploy_precision, b_dig, c_dig, reason,
        )
