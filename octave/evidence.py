"""Interleaved ABBA/ABAB benchmarking, paired statistics and the witness ledger.

Pure stdlib. The decision gate is deliberately conservative:

* ``KEEP``         only when the paired bootstrap CI excludes the required effect
                   AND the one-sided exact sign test passes AND enough pairs exist.
* ``REJECT``       when the CI shows the candidate does not reach the required effect.
* ``INCONCLUSIVE`` for everything else (noise, too few pairs, non-finite data).
Only ``KEEP`` can ever lead to promotion.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from ._canon import norm_num

KEEP, REJECT, INCONCLUSIVE = "KEEP", "REJECT", "INCONCLUSIVE"
VERDICTS = (KEEP, REJECT, INCONCLUSIVE)
SCHEMES = ("ABBA", "ABAB")


# ----------------------------------------------------------------- interleaving
def abba_schedule(n_blocks: int, scheme: str = "ABBA") -> list[tuple[int, str]]:
    """Return ``(block, arm)`` slots. ABBA cancels linear drift; ABAB cancels periodic drift."""
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}")
    if n_blocks < 1:
        raise ValueError("n_blocks must be >= 1")
    return [(b, arm) for b in range(n_blocks) for arm in scheme]


@dataclass(frozen=True)
class Observation:
    block: int
    slot: int
    arm: str            # "A" (baseline) or "B" (candidate)
    seed: int
    value: float


def interleaved_run(run_a: Callable[[int], float], run_b: Callable[[int], float],
                    seeds: Sequence[int], scheme: str = "ABBA") -> list[Observation]:
    """Run both arms interleaved. Each block uses one seed for all of its slots (CRN)."""
    out: list[Observation] = []
    for slot, (b, arm) in enumerate(abba_schedule(len(seeds), scheme)):
        seed = seeds[b]
        out.append(Observation(b, slot, arm, seed, float(run_a(seed) if arm == "A" else run_b(seed))))
    return out


def paired_diffs(obs: Iterable[Observation], lower_is_better: bool = True, relative: bool = False) -> list[float]:
    """One signed difference per block. Positive always means the candidate (B) is better."""
    blocks: dict[int, dict[str, list[float]]] = {}
    for o in obs:
        blocks.setdefault(o.block, {"A": [], "B": []})[o.arm].append(o.value)
    out = []
    for b in sorted(blocks):
        a, c = blocks[b]["A"], blocks[b]["B"]
        if not a or not c:
            raise ValueError(f"block {b} is missing an arm")
        ma, mc = sum(a) / len(a), sum(c) / len(c)
        d = (ma - mc) if lower_is_better else (mc - ma)
        if relative:
            if ma == 0:
                raise ValueError("relative difference needs a non-zero baseline")
            d /= abs(ma)
        out.append(d)
    return out


# ------------------------------------------------------------------- statistics
def _finite(xs: Sequence[float]) -> bool:
    return all(isinstance(x, (int, float)) and math.isfinite(x) for x in xs)


def paired_bootstrap_ci(diffs: Sequence[float], alpha: float = 0.05, n_boot: int = 4000,
                        seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean paired difference (deterministic for a seed)."""
    n = len(diffs)
    if n == 0 or not _finite(diffs):
        raise ValueError("need a non-empty list of finite differences")
    if not (0 < alpha < 1):
        raise ValueError("alpha must be in (0,1)")
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[max(0, int(math.floor(alpha / 2 * n_boot)))]
    hi = means[min(n_boot - 1, int(math.ceil((1 - alpha / 2) * n_boot)) - 1)]
    return lo, hi


def sign_test_pvalue(diffs: Sequence[float], alternative: str = "greater") -> float:
    """Exact paired sign test. Ties are dropped. ``greater``: candidate better (d > 0)."""
    if alternative not in ("greater", "less"):
        raise ValueError("alternative must be 'greater' or 'less'")
    if not _finite(diffs):
        raise ValueError("differences must be finite")
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    n = pos + neg
    if n == 0:
        return 1.0
    k = pos if alternative == "greater" else neg
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


def permutation_pvalue(diffs: Sequence[float], n_mc: int = 20000, seed: int = 0) -> float:
    """One-sided Monte-Carlo sign-flip test of mean(d) > 0 (use when magnitudes matter)."""
    if not diffs or not _finite(diffs):
        raise ValueError("need a non-empty list of finite differences")
    rng = random.Random(seed)
    obs = sum(diffs)
    ge = sum(1 for _ in range(n_mc) if sum(d if rng.getrandbits(1) else -d for d in diffs) >= obs - 1e-12)
    return (ge + 1) / (n_mc + 1)


@dataclass(frozen=True)
class Decision:
    verdict: str
    n: int
    mean: float
    ci_low: float
    ci_high: float
    p_value: float
    wins: int
    losses: int
    ties: int
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["reasons"] = list(self.reasons)
        return d


def decide(diffs: Sequence[float], *, alpha: float = 0.05, min_pairs: int = 8,
           min_effect: float = 0.0, n_boot: int = 4000, seed: int = 0) -> Decision:
    """Fail-closed KEEP / REJECT / INCONCLUSIVE gate over paired differences."""
    n = len(diffs)
    nan = float("nan")
    if n == 0 or not _finite(diffs):
        return Decision(INCONCLUSIVE, n, nan, nan, nan, 1.0, 0, 0, 0, ("no data or non-finite values",))
    wins = sum(d > 0 for d in diffs)
    losses = sum(d < 0 for d in diffs)
    mean = sum(diffs) / n
    lo, hi = paired_bootstrap_ci(diffs, alpha=alpha, n_boot=n_boot, seed=seed)  # 95% two-sided at alpha=0.05
    p = sign_test_pvalue(diffs, "greater")
    reasons: list[str] = []
    if n < min_pairs:
        reasons.append(f"only {n} pairs < min_pairs {min_pairs}")
        return Decision(INCONCLUSIVE, n, mean, lo, hi, p, wins, losses, n - wins - losses, tuple(reasons))
    if lo > min_effect and p < alpha:
        v = KEEP
    elif hi <= min_effect:
        v = REJECT
        reasons.append(f"CI upper bound {hi:.6g} <= required effect {min_effect:.6g}")
    else:
        v = INCONCLUSIVE
        reasons.append(f"CI [{lo:.6g}, {hi:.6g}] / p={p:.4g} does not clear effect {min_effect:.6g} at alpha {alpha}")
    return Decision(v, n, mean, lo, hi, p, wins, losses, n - wins - losses, tuple(reasons))


def _log_e(s: float, v: float, rho: float) -> float:
    """Log e-value against "the paired gain is symmetric around a value <= 0"; ``s`` = sum x, ``v`` = sum x^2.

    ``exp(lx - (lx)^2 / 2)`` has mean <= 1 for such x because ``cosh(a) <= exp(a^2 / 2)``. This is its average over
    a half-normal prior on ``l`` with precision ``rho``, so it may be checked after every pair.
    """
    z = s / math.sqrt(rho + v)
    phi = 0.5 * math.erfc(-z / math.sqrt(2))
    if phi <= 0.0:
        return -math.inf
    return math.log(2) + 0.5 * math.log(rho / (rho + v)) + z * z / 2 + math.log(phi)


def decide_sequential(next_gain: Callable[[], float], *, alpha: float, min_effect: float, target_effect: float,
                      sigma: float, beta: float = 0.05, max_pairs: int = 60, n_boot: int = 2000,
                      seed: int = 0) -> Decision:
    """KEEP / REJECT as soon as the paired evidence allows, INCONCLUSIVE at ``max_pairs``.

    ``next_gain()`` runs ONE fresh pair (candidate and live champion) and returns its gain, positive = better.
    KEEP rejects "gain <= min_effect" at level ``alpha``; REJECT rejects "gain >= target_effect" at ``beta``.
    Looking after every pair is allowed, unlike with a bootstrap interval. Give each candidate a share of the
    campaign's error budget as ``alpha`` (e-LOND: ``total * (promotions + 1) / budget``). ``sigma`` is the A/A
    spread; it tunes speed, not validity. A rare large stall breaks symmetry, so pair this with a tail guard.
    """
    alpha, beta = _check_alpha(alpha), _check_alpha(beta)
    if not all(map(math.isfinite, (min_effect, target_effect, sigma))) or target_effect <= min_effect or sigma < 0:
        raise ValueError("need finite min_effect < target_effect and sigma >= 0")
    _check_count(max_pairs, "max_pairs")
    rho = 4 * max(sigma, (target_effect - min_effect) / 10) ** 2
    diffs: list[float] = []
    up = vu = dn = vd = 0.0
    verdict, reason = INCONCLUSIVE, f"no clear answer after {max_pairs} pairs"
    while len(diffs) < max_pairs:
        d = next_gain()
        diffs.append(d)
        if not math.isfinite(d):
            nan = float("nan")
            return Decision(REJECT, len(diffs), nan, nan, nan, 1.0, 0, 0, 0, ("non-finite paired gain",))
        a, b = d - min_effect, target_effect - d
        up, vu, dn, vd = up + a, vu + a * a, dn + b, vd + b * b
        if _log_e(up, vu, rho) >= -math.log(alpha):
            verdict, reason = KEEP, ""
            break
        if _log_e(dn, vd, rho) >= -math.log(beta):
            verdict, reason = REJECT, f"gain is below the {target_effect:.6g} worth having"
            break
    n = len(diffs)
    lo, hi = paired_bootstrap_ci(diffs, n_boot=n_boot, seed=seed)
    wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    p = min(1.0, math.exp(-_log_e(up, vu, rho)))
    return Decision(verdict, n, sum(diffs) / n, lo, hi, p, wins, losses, n - wins - losses,
                    (reason,) if reason else ())


# ------------------------------------------------------- clustered paired statistics
# Items drawn from the same source group are correlated. Resampling them as if independent understates the
# variance and overstates confidence, so decisions here are made on one value per cluster (equal weight).
_M64 = (1 << 64) - 1


class _SplitMix64:
    """Deterministic 64-bit PRNG (SplitMix64) with an unbiased bounded draw (Lemire multiply-shift)."""

    __slots__ = ("_s",)

    def __init__(self, seed: int) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an int")
        self._s = seed & _M64

    def next64(self) -> int:
        self._s = (self._s + 0x9E3779B97F4A7C15) & _M64
        z = self._s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
        return z ^ (z >> 31)

    def below(self, n: int) -> int:
        """Uniform integer in ``[0, n)`` by multiply-shift with rejection of the biased low band."""
        m = self.next64() * n
        low = m & _M64
        if low < n:
            thresh = ((1 << 64) - n) % n
            while low < thresh:
                m = self.next64() * n
                low = m & _M64
        return m >> 64


def _check_alpha(alpha) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (0 < alpha < 1):
        raise ValueError("alpha must be in (0,1)")
    return float(alpha)


def _check_count(v, what: str, minimum: int = 1) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < minimum:
        raise ValueError(f"{what} must be an int >= {minimum}")
    return v


def _check_vals(vals: Sequence[float], what: str = "cluster values") -> list[float]:
    if isinstance(vals, (str, bytes)) or not isinstance(vals, Sequence) or len(vals) == 0:
        raise ValueError(f"{what} must be a non-empty sequence")
    return [norm_num(v, what) for v in vals]


def _quantile7(sorted_x: Sequence[float], p: float) -> float:
    """Hyndman-Fan type 7 quantile of an ascending list (linear interpolation of order statistics)."""
    n = len(sorted_x)
    h = (n - 1) * p
    lo = min(max(int(math.floor(h)), 0), n - 1)
    hi = min(lo + 1, n - 1)
    return sorted_x[lo] + (h - lo) * (sorted_x[hi] - sorted_x[lo])


def _group_pairs(pairs: Sequence[tuple[str, float]]) -> dict[str, list[float]]:
    if isinstance(pairs, (str, bytes)) or not isinstance(pairs, Sequence) or len(pairs) == 0:
        raise ValueError("pairs must be a non-empty sequence of (group_id, gain)")
    groups: dict[str, list[float]] = {}
    for p in pairs:
        if not isinstance(p, (tuple, list)) or len(p) != 2:
            raise ValueError("each pair must be (group_id, gain)")
        g, v = p
        if not isinstance(g, str) or not g.strip():
            raise ValueError("group_id must be a non-blank string")
        groups.setdefault(g, []).append(norm_num(v, "gain"))
    return groups


def cluster_means(pairs: Sequence[tuple[str, float]]) -> list[tuple[str, float, int]]:
    """``(group_id, mean_gain, n_items)`` per group, sorted by ``group_id``; each group counts once."""
    groups = _group_pairs(pairs)
    return [(g, math.fsum(v) / len(v), len(v)) for g, v in sorted(groups.items())]


def cluster_bootstrap_ci(cluster_vals: Sequence[float], *, alpha: float = 0.05, n_boot: int = 4000,
                         seed: int = 0) -> tuple[float, float]:
    """Percentile CI of the mean over clusters: resample clusters (not items) with a SplitMix64 stream."""
    vals = _check_vals(cluster_vals)
    alpha = _check_alpha(alpha)
    n_boot = _check_count(n_boot, "n_boot")
    rng = _SplitMix64(seed)
    s = len(vals)
    means = sorted(math.fsum(vals[rng.below(s)] for _ in range(s)) / s for _ in range(n_boot))
    return _quantile7(means, alpha / 2), _quantile7(means, 1 - alpha / 2)


def exact_signflip_pvalue(cluster_vals: Sequence[float], *, theta: float = 0.0, exact_max: int = 22,
                          n_mc: int = 20000, seed: int = 0) -> tuple[float, str]:
    """One-sided sign-flip test of H0 mean <= ``theta``. Returns ``(p, "exact" | "mc")``.

    With ``S <= exact_max`` clusters every one of the 2^S sign patterns is visited (Gray-code walk, one
    update per step). Above that, ``(hits + 1) / (n_mc + 1)`` over a deterministic SplitMix64 stream.
    """
    vals = _check_vals(cluster_vals)
    theta = norm_num(theta, "theta")
    exact_max = _check_count(exact_max, "exact_max", 0)
    n_mc = _check_count(n_mc, "n_mc")
    d = [v - theta for v in vals]
    s = len(d)
    obs = math.fsum(d)
    tol = 1e-9 * max(1.0, math.fsum(abs(x) for x in d))
    if s <= exact_max:
        sign = [1] * s
        cur = obs
        hits = 1  # the all-positive pattern is the observed statistic itself
        for i in range(1, 1 << s):
            b = (i & -i).bit_length() - 1
            cur -= 2 * sign[b] * d[b]
            sign[b] = -sign[b]
            if cur >= obs - tol:
                hits += 1
        return hits / (1 << s), "exact"
    rng = _SplitMix64(seed)
    hits = 0
    for _ in range(n_mc):
        tot, word, left = 0.0, 0, 0
        for x in d:
            if left == 0:
                word, left = rng.next64(), 64
            tot += x if word & 1 else -x
            word >>= 1
            left -= 1
        if tot >= obs - tol:
            hits += 1
    return (hits + 1) / (n_mc + 1), "mc"


def holm_adjust(pvals: Mapping[str, float], *, family_size: int | None = None) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values (controls family-wise error).

    ``m = max(family_size or 0, len(pvals))``: members of the declared family that were never tested count
    as ``p = 1.0``, so testing only the winners cannot shrink the correction.
    """
    if not isinstance(pvals, Mapping) or not pvals:
        raise ValueError("pvals must be a non-empty mapping")
    for k, p in pvals.items():
        if not isinstance(k, str) or not k:
            raise ValueError("p-value names must be non-empty strings")
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not (0.0 <= p <= 1.0):
            raise ValueError(f"p-value {k!r} must be finite and in [0,1]")
    if family_size is not None:
        _check_count(family_size, "family_size")
    m = max(family_size or 0, len(pvals))
    out: dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(sorted(pvals.items(), key=lambda kv: (kv[1], kv[0]))):
        running = max(running, min(1.0, (m - i) * float(p)))
        out[k] = running
    return {k: out[k] for k in pvals}


def leave_largest_cluster_out(pairs: Sequence[tuple[str, float]], *, alpha: float = 0.05, n_boot: int = 4000,
                              seed: int = 0) -> dict | None:
    """Re-estimate without the cluster that contributes the most items (a dominance check).

    Tie-break: largest ``|cluster_mean - overall_mean|``, then smallest ``group_id``. Also reports the range of
    the estimate when each cluster is dropped in turn. ``None`` when fewer than 3 clusters exist.
    """
    cm = cluster_means(pairs)
    if len(cm) < 3:
        return None
    overall = math.fsum(m for _, m, _ in cm) / len(cm)
    drop = min(cm, key=lambda c: (-c[2], -abs(c[1] - overall), c[0]))
    rest = [m for g, m, _ in cm if g != drop[0]]
    lo, hi = cluster_bootstrap_ci(rest, alpha=alpha, n_boot=n_boot, seed=seed)
    total = math.fsum(m for _, m, _ in cm)
    loo = [(total - m) / (len(cm) - 1) for _, m, _ in cm]
    return {"dropped_group": drop[0], "dropped_items": drop[2], "n_clusters": len(cm) - 1,
            "estimate": math.fsum(rest) / len(rest), "ci_low": lo, "ci_high": hi,
            "loo_min": min(loo), "loo_max": max(loo)}


@dataclass(frozen=True)
class ClusteredDecision:
    verdict: str
    n_items: int
    n_clusters: int
    estimate: float
    ci_low: float
    ci_high: float
    p_value: float
    p_adjusted: float
    p_method: str
    p_alpha: float
    llso: dict | None = None
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["reasons"] = list(self.reasons)
        return d


def decide_clustered(pairs: Sequence[tuple[str, float]], *, alpha: float = 0.05, min_clusters: int = 8,
                     min_effect: float = 0.0, n_boot: int = 4000, seed: int = 0,
                     family_size: int | None = None, p_alpha: float | None = None,
                     with_llso: bool = True) -> ClusteredDecision:
    """Fail-closed KEEP / REJECT / INCONCLUSIVE on ``(group_id, gain)`` pairs, one vote per cluster.

    ``KEEP`` needs ``n_clusters >= min_clusters``, a cluster-bootstrap ``ci_low > min_effect`` AND a Holm-adjusted
    one-sided sign-flip ``p < p_alpha`` (default ``alpha``) for H0 mean <= ``min_effect``. The leave-largest-
    cluster-out result is reported for audit and never upgrades a verdict. Unusable data is ``INCONCLUSIVE``.
    """
    alpha = _check_alpha(alpha)
    p_alpha = alpha if p_alpha is None else _check_alpha(p_alpha)
    min_clusters = _check_count(min_clusters, "min_clusters")
    min_effect = norm_num(min_effect, "min_effect")
    nan = float("nan")
    try:
        cm = cluster_means(pairs)
    except ValueError as e:
        return ClusteredDecision(INCONCLUSIVE, 0, 0, nan, nan, nan, 1.0, 1.0, "none", p_alpha, None, (str(e),))
    vals = [m for _, m, _ in cm]
    n_items = sum(c for _, _, c in cm)
    est = math.fsum(vals) / len(vals)
    lo, hi = cluster_bootstrap_ci(vals, alpha=alpha, n_boot=n_boot, seed=seed)
    p, method = exact_signflip_pvalue(vals, theta=min_effect, seed=seed)
    adj = holm_adjust({"primary": p}, family_size=family_size)["primary"]
    llso = leave_largest_cluster_out(pairs, alpha=alpha, n_boot=n_boot, seed=seed) if with_llso else None
    reasons: list[str] = []
    if len(vals) < min_clusters:
        v = INCONCLUSIVE
        reasons.append(f"only {len(vals)} clusters < min_clusters {min_clusters} ({n_items} items do not count)")
    elif lo > min_effect and adj < p_alpha:
        v = KEEP
    elif hi <= min_effect:
        v = REJECT
        reasons.append(f"CI upper bound {hi:.6g} <= required effect {min_effect:.6g}")
    else:
        v = INCONCLUSIVE
        reasons.append(f"CI [{lo:.6g}, {hi:.6g}] / adjusted p={adj:.4g} does not clear effect {min_effect:.6g}")
    return ClusteredDecision(v, n_items, len(vals), est, lo, hi, p, adj, method, p_alpha, llso, tuple(reasons))


# --------------------------------------------------------------- A/A null calibration
@dataclass(frozen=True)
class AACalibrationResult:
    ok: bool
    n_clusters: int
    mean_diff: float
    ci_low: float
    ci_high: float
    noise_half_width: float
    noise_limit: float
    identity_ok: bool
    noise_ok: bool
    null_verdict: str
    null_not_keep: bool
    mde_half_width: float | None = None
    mde_ok: bool | None = None
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["reasons"] = list(self.reasons)
        return d


def aa_calibrate(pairs_a: Sequence[tuple[str, float]], pairs_b: Sequence[tuple[str, float]] | None = None, *,
                 min_effect: float, alpha: float = 0.05, max_noise_ratio: float = 0.1, n_boot: int = 4000,
                 seed: int = 0, reference_pairs: Sequence[tuple[str, float]] | None = None) -> AACalibrationResult:
    """Check the measurement itself on an A/A comparison (same thing on both sides) before trusting a real one.

    ``pairs_b is None``: each ``(group, v)`` in ``pairs_a`` is already an A/A difference. Otherwise both arms must
    cover the identical cluster set and the cluster differences are ``a - b``. Passes only when the mean
    difference and the CI half-width are each at most ``max_noise_ratio * min_effect``, ``decide_clustered``
    does not emit ``KEEP`` in either arm order (using ``alpha`` per direction), and (when ``reference_pairs``
    gives A/A differences from a larger pool)
    the empirical half-width of an S-cluster mean, ``mde_half_width``, is below ``min_effect``.
    """
    min_effect = norm_num(min_effect, "min_effect")
    if min_effect <= 0:
        raise ValueError("min_effect must be > 0")
    alpha = _check_alpha(alpha)
    ratio = norm_num(max_noise_ratio, "max_noise_ratio")
    if ratio <= 0:
        raise ValueError("max_noise_ratio must be > 0")
    n_boot = _check_count(n_boot, "n_boot")
    if pairs_b is None:
        diffs = [(g, m) for g, m, _ in cluster_means(pairs_a)]
    else:
        ca, cb = cluster_means(pairs_a), cluster_means(pairs_b)
        if [g for g, _, _ in ca] != [g for g, _, _ in cb]:
            raise ValueError("A and B must cover identical cluster sets")
        diffs = [(g, ma - mb) for (g, ma, _), (_, mb, _) in zip(ca, cb)]
    if len(diffs) < 2:
        raise ValueError("A/A calibration needs at least 2 clusters")
    vals = [d for _, d in diffs]
    s = len(vals)
    mean = math.fsum(vals) / s
    lo, hi = cluster_bootstrap_ci(vals, alpha=alpha, n_boot=n_boot, seed=seed)
    half = (hi - lo) / 2
    limit = ratio * min_effect
    identity_ok = abs(mean) <= limit
    noise_ok = half <= limit
    null_verdict = decide_clustered(diffs, alpha=alpha, min_clusters=2, min_effect=0.0, n_boot=n_boot,
                                    seed=seed, with_llso=False).verdict
    if null_verdict != KEEP:
        reverse = decide_clustered([(g, -d) for g, d in diffs], alpha=alpha, min_clusters=2, min_effect=0.0,
                                   n_boot=n_boot, seed=seed, with_llso=False)
        if reverse.verdict == KEEP:
            null_verdict = KEEP
    null_not_keep = null_verdict != KEEP
    reasons: list[str] = []
    if not identity_ok:
        reasons.append(f"|mean A/A difference| {abs(mean):.6g} > noise limit {limit:.6g}")
    if not noise_ok:
        reasons.append(f"A/A CI half-width {half:.6g} > noise limit {limit:.6g}")
    if not null_not_keep:
        reasons.append("decision rule emitted KEEP on an A/A null in at least one arm order")
    mde_half = mde_ok = None
    if reference_pairs is not None:
        ref = [m for _, m, _ in cluster_means(reference_pairs)]
        rref = _SplitMix64(seed ^ 0x5DEECE66D)
        n = len(ref)
        ms = sorted(math.fsum(ref[rref.below(n)] for _ in range(s)) / s for _ in range(n_boot))
        mde_half = (_quantile7(ms, 1 - alpha / 2) - _quantile7(ms, alpha / 2)) / 2
        mde_ok = mde_half < min_effect
        if not mde_ok:
            reasons.append(f"{s} clusters give half-width {mde_half:.6g} >= min_effect {min_effect:.6g}: "
                           "cannot detect the required effect")
    ok = identity_ok and noise_ok and null_not_keep and mde_ok is not False
    return AACalibrationResult(ok, s, mean, lo, hi, half, limit, identity_ok, noise_ok, null_verdict,
                               null_not_keep, mde_half, mde_ok, tuple(reasons))


# --------------------------------------------------------------------- ledgers
TSV_COLUMNS = ("ts", "candidate_sha256", "baseline_sha256", "octave", "split", "seed", "metric",
               "n", "mean", "ci_low", "ci_high", "p_value", "verdict", "reason")


def _cell(v) -> str:
    return str(v).replace("\t", " ").replace("\n", " ")


class DecisionTSV:
    """Append-only human-readable decision log. Never rewritten, only appended and fsynced."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists() or self.path.stat().st_size == 0:
            self._write("\t".join(TSV_COLUMNS) + "\n")

    def _write(self, line: str) -> None:
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line.encode())
            os.fsync(fd)
        finally:
            os.close(fd)

    def append(self, **row) -> None:
        row.setdefault("ts", f"{time.time():.3f}")
        unknown = set(row) - set(TSV_COLUMNS)
        if unknown:
            raise ValueError(f"unknown columns: {sorted(unknown)}")
        self._write("\t".join(_cell(row.get(c, "")) for c in TSV_COLUMNS) + "\n")

    def rows(self) -> list[dict]:
        lines = self.path.read_text().splitlines()
        return [dict(zip(TSV_COLUMNS, ln.split("\t"))) for ln in lines[1:]]


class LedgerConflict(Exception):
    """An immutable ledger row already exists with different content."""


_SCHEMA = """
CREATE TABLE IF NOT EXISTS evidence(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  candidate_sha256 TEXT NOT NULL,
  baseline_sha256 TEXT NOT NULL,
  octave TEXT NOT NULL,
  split TEXT NOT NULL,
  seed INTEGER NOT NULL,
  metric TEXT NOT NULL,
  ci_low REAL,
  ci_high REAL,
  verdict TEXT NOT NULL CHECK (verdict IN ('KEEP','REJECT','INCONCLUSIVE')),
  receipt_json TEXT NOT NULL,
  receipt_sha256 TEXT NOT NULL,
  UNIQUE(candidate_sha256, baseline_sha256, octave, split, seed, metric)
);
CREATE INDEX IF NOT EXISTS evidence_cand ON evidence(candidate_sha256);
CREATE TRIGGER IF NOT EXISTS evidence_no_update BEFORE UPDATE ON evidence
  BEGIN SELECT RAISE(ABORT, 'evidence ledger is immutable'); END;
CREATE TRIGGER IF NOT EXISTS evidence_no_delete BEFORE DELETE ON evidence
  BEGIN SELECT RAISE(ABORT, 'evidence ledger is immutable'); END;
"""


class CertError(Exception):
    """A certification panel or attempt is invalid (pinned-identity mismatch, orphan completion, ...)."""


class CertBudgetExhausted(CertError):
    """The panel's attempt budget is spent. Raised BEFORE the target runs."""


_HEX = frozenset("0123456789abcdef")


def _hex64(v, what: str) -> str:
    if not isinstance(v, str) or len(v) != 64 or not set(v) <= _HEX:
        raise CertError(f"{what} must be a lowercase 64-char sha256 hex digest")
    return v


@dataclass(frozen=True)
class CertPanel:
    """A hidden certification panel. ``max_cert_attempts`` is shared by all candidates and pinned forever."""
    panel_id: str
    panel_digest: str
    max_cert_attempts: int = 1

    def __post_init__(self) -> None:
        if not self.panel_id or not isinstance(self.panel_id, str):
            raise CertError("panel_id must be a non-empty string")
        _hex64(self.panel_digest, "panel_digest")
        if isinstance(self.max_cert_attempts, bool) or not isinstance(self.max_cert_attempts, int) \
                or self.max_cert_attempts < 1:
            raise CertError("max_cert_attempts must be an integer >= 1")


@dataclass(frozen=True)
class CertResult:
    """All a proposer ever learns about a certification: the verdict and the remaining budget."""
    verdict: str            # "PASS" | "FAIL"
    attempts_remaining: int


# Additive, idempotent migration: nothing here touches the ``evidence`` table, so pre-existing ledgers open as-is.
# Reservation (``cert_attempts``) and completion (``cert_completions``) are separate append-only rows, so a crash
# between them leaves a consumed-but-uncertified attempt rather than a refundable one.
_CERT_DDL = (
    """CREATE TABLE IF NOT EXISTS cert_panels(
      panel_id TEXT PRIMARY KEY NOT NULL CHECK(length(panel_id)>0),
      panel_digest TEXT NOT NULL UNIQUE CHECK(length(panel_digest)=64),
      max_cert_attempts INTEGER NOT NULL DEFAULT 1
        CHECK(typeof(max_cert_attempts)='integer' AND max_cert_attempts>0))""",
    """CREATE TABLE IF NOT EXISTS cert_attempts(
      attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
      panel_id TEXT NOT NULL REFERENCES cert_panels(panel_id),
      candidate_sha256 TEXT NOT NULL CHECK(length(candidate_sha256)=64),
      eval_split TEXT NOT NULL CHECK(eval_split='cert'),
      spec_digest TEXT NOT NULL CHECK(length(spec_digest)=64),
      attempt_no INTEGER NOT NULL CHECK(attempt_no>0),
      created_at REAL NOT NULL,
      UNIQUE(panel_id, attempt_no))""",
    """CREATE TABLE IF NOT EXISTS cert_completions(
      attempt_id INTEGER PRIMARY KEY REFERENCES cert_attempts(attempt_id),
      verdict TEXT NOT NULL CHECK(verdict IN ('PASS','FAIL')),
      raw_digest TEXT CHECK(raw_digest IS NULL OR length(raw_digest)=64),
      receipt_json TEXT NOT NULL,
      completed_at REAL NOT NULL) WITHOUT ROWID""",
    """CREATE TRIGGER IF NOT EXISTS cert_budget BEFORE INSERT ON cert_attempts
      WHEN NEW.attempt_no != 1 + (SELECT count(*) FROM cert_attempts WHERE panel_id=NEW.panel_id)
        OR NEW.attempt_no > COALESCE((SELECT max_cert_attempts FROM cert_panels WHERE panel_id=NEW.panel_id),0)
      BEGIN SELECT RAISE(ABORT,'invalid certification reservation'); END""",
) + tuple(
    f"CREATE TRIGGER IF NOT EXISTS {t}_{op[:3].lower()} BEFORE {op} ON {tbl} "
    f"BEGIN SELECT RAISE(ABORT,'certification ledger is immutable'); END"
    for t, tbl in (("cert_panels", "cert_panels"), ("cert_attempts", "cert_attempts"),
                   ("cert_completions", "cert_completions")) for op in ("UPDATE", "DELETE"))
_CERT_COLUMNS = {
    "cert_panels": {"panel_id", "panel_digest", "max_cert_attempts"},
    "cert_attempts": {"attempt_id", "panel_id", "candidate_sha256", "eval_split", "spec_digest", "attempt_no",
                      "created_at"},
    "cert_completions": {"attempt_id", "verdict", "raw_digest", "receipt_json", "completed_at"},
}


class EvidenceLedger:
    """SQLite WAL ledger. Rows are immutable (triggers abort UPDATE/DELETE)."""

    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._closed = False
        self._conn = sqlite3.connect(str(path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")   # a cert reservation must survive a crash
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA recursive_triggers=ON")
        self._conn.executescript(_SCHEMA)
        self._migrate_cert()

    def _migrate_cert(self) -> None:
        """Create the certification tables if absent (pure addition), then validate any pre-existing shape."""
        with self._conn:   # one transaction; individual executes, no implicit commits
            for stmt in _CERT_DDL:
                self._conn.execute(stmt)
        for tbl, want in _CERT_COLUMNS.items():
            have = {r[1] for r in self._conn.execute(f"PRAGMA table_info({tbl})")}
            if have != want:
                raise CertError(f"existing {tbl} table has an unexpected shape")
        names = {r[0] for r in self._conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'")}
        if not {"cert_budget", "cert_panels_upd", "cert_attempts_del", "cert_completions_upd"} <= names:
            raise CertError("certification triggers missing")

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def conn(self) -> sqlite3.Connection:
        if self._closed:
            raise RuntimeError("evidence ledger is closed")
        return self._conn

    def close(self) -> None:
        """Roll back any open transaction, checkpoint the WAL (PASSIVE) and release the connection. Idempotent."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._conn.in_transaction:
                self._conn.rollback()
            self._conn.execute("PRAGMA wal_checkpoint(PASSIVE)")  # busy readers are not a close failure
        except sqlite3.Error:  # pragma: no cover (read-only or already broken db: still release the handle)
            pass
        finally:
            self._conn.close()

    def __enter__(self) -> "EvidenceLedger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:  # last-resort release; explicit close() / `with` is the contract
        try:
            self.close()
        except Exception:
            pass

    def record(self, *, candidate_sha256: str, baseline_sha256: str, octave: str, split: str,
               seed: int, metric: str, verdict: str, receipt: dict,
               ci_low: float | None = None, ci_high: float | None = None) -> int:
        if verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {VERDICTS}")
        for nm, h in (("candidate_sha256", candidate_sha256), ("baseline_sha256", baseline_sha256)):
            if len(h) != 64:
                raise ValueError(f"{nm} must be a 64-char sha256 hex digest")
        blob = json.dumps(receipt, sort_keys=True, default=str, allow_nan=False)
        rsha = hashlib.sha256(blob.encode()).hexdigest()
        key = (candidate_sha256, baseline_sha256, octave, split, int(seed), metric)
        row = self.conn.execute(
            "SELECT id, receipt_sha256 FROM evidence WHERE candidate_sha256=? AND baseline_sha256=? "
            "AND octave=? AND split=? AND seed=? AND metric=?", key).fetchone()
        if row:
            if row["receipt_sha256"] == rsha:
                return row["id"]
            raise LedgerConflict(f"row {key[0][:12]}/{split}/{seed} already recorded with a different receipt")
        cur = self.conn.execute(
            "INSERT INTO evidence(ts,candidate_sha256,baseline_sha256,octave,split,seed,metric,ci_low,ci_high,"
            "verdict,receipt_json,receipt_sha256) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (time.time(), *key, ci_low, ci_high, verdict, blob, rsha))
        self.conn.commit()
        return int(cur.lastrowid)

    def rows(self, candidate_sha256: str | None = None) -> list[sqlite3.Row]:
        q, a = "SELECT * FROM evidence", ()
        if candidate_sha256:
            q, a = q + " WHERE candidate_sha256=?", (candidate_sha256,)
        return self.conn.execute(q + " ORDER BY id", a).fetchall()

    def count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM evidence").fetchone()[0])

    def verdict_counts(self) -> dict[str, int]:
        return {r[0]: r[1] for r in self.conn.execute("SELECT verdict, COUNT(*) FROM evidence GROUP BY verdict")}

    def has_keep(self, candidate_sha256: str, baseline_sha256: str | None = None, split: str = "tier_b") -> bool:
        q = "SELECT 1 FROM evidence WHERE candidate_sha256=? AND split=? AND verdict='KEEP'"
        a: tuple = (candidate_sha256, split)
        if baseline_sha256:
            q, a = q + " AND baseline_sha256=?", a + (baseline_sha256,)
        return self.conn.execute(q, a).fetchone() is not None

    # ------------------------------------------------------- certification
    def reserve_cert(self, panel: CertPanel, *, candidate_sha256: str, spec_digest: str) -> int:
        """Atomically register/verify the panel and consume one attempt. Commits BEFORE the target runs.

        Raises :class:`CertBudgetExhausted` when the budget is spent and :class:`CertError` when the panel
        id, digest or cap disagree with what is pinned. The budget is per panel across all candidates.
        """
        _hex64(candidate_sha256, "candidate_sha256")
        _hex64(spec_digest, "spec_digest")
        conn = self.conn
        if conn.in_transaction:
            raise CertError("cannot reserve inside an open transaction")
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute("SELECT panel_digest, max_cert_attempts FROM cert_panels WHERE panel_id=?",
                               (panel.panel_id,)).fetchone()
            if row is None:
                try:
                    conn.execute("INSERT INTO cert_panels(panel_id,panel_digest,max_cert_attempts) VALUES(?,?,?)",
                                 (panel.panel_id, panel.panel_digest, panel.max_cert_attempts))
                except sqlite3.IntegrityError:
                    raise CertError("panel content is already registered under another panel id") from None
            elif (row[0], row[1]) != (panel.panel_digest, panel.max_cert_attempts):
                raise CertError("panel digest or attempt cap differs from the pinned panel")
            used = conn.execute("SELECT count(*) FROM cert_attempts WHERE panel_id=?",
                                (panel.panel_id,)).fetchone()[0]
            if used >= panel.max_cert_attempts:
                raise CertBudgetExhausted("certification budget for this panel is exhausted")
            cur = conn.execute(
                "INSERT INTO cert_attempts(panel_id,candidate_sha256,eval_split,spec_digest,attempt_no,created_at) "
                "VALUES(?,?,?,?,?,?)",
                (panel.panel_id, candidate_sha256, "cert", spec_digest, used + 1, time.time()))
            conn.commit()
            return int(cur.lastrowid)
        except BaseException:
            if conn.in_transaction:
                conn.rollback()
            raise

    def complete_cert(self, attempt_id: int, *, verdict: str, raw_digest: str | None, receipt: dict) -> CertResult:
        """Record the single completion of a reserved attempt (never overwrites) and return the public result."""
        if verdict not in ("PASS", "FAIL"):
            raise CertError("verdict must be PASS or FAIL")
        if raw_digest is not None:
            _hex64(raw_digest, "raw_digest")
        blob = json.dumps(receipt, sort_keys=True, default=str, allow_nan=False)
        conn = self.conn
        att = conn.execute("SELECT panel_id FROM cert_attempts WHERE attempt_id=?", (attempt_id,)).fetchone()
        if att is None:
            raise CertError("no such reserved attempt")
        try:
            conn.execute("INSERT INTO cert_completions(attempt_id,verdict,raw_digest,receipt_json,completed_at) "
                         "VALUES(?,?,?,?,?)", (attempt_id, verdict, raw_digest, blob, time.time()))
            conn.commit()
        except sqlite3.IntegrityError:
            conn.rollback()
            raise CertError("attempt already completed") from None
        return CertResult(verdict, self.cert_remaining(att["panel_id"]))

    def cert_remaining(self, panel_id: str) -> int:
        row = self.conn.execute("SELECT max_cert_attempts FROM cert_panels WHERE panel_id=?", (panel_id,)).fetchone()
        if row is None:
            return 0
        used = self.conn.execute("SELECT count(*) FROM cert_attempts WHERE panel_id=?", (panel_id,)).fetchone()[0]
        return max(0, int(row[0]) - int(used))

    def cert_attempts(self, panel_id: str | None = None) -> list[sqlite3.Row]:
        """Restricted view (reservation joined to completion). Never hand rows to a proposer."""
        q = ("SELECT a.attempt_id, a.panel_id, p.panel_digest, a.candidate_sha256, a.eval_split, a.spec_digest, "
             "a.attempt_no, a.created_at, c.verdict, c.raw_digest FROM cert_attempts a "
             "JOIN cert_panels p ON p.panel_id=a.panel_id LEFT JOIN cert_completions c ON c.attempt_id=a.attempt_id")
        if panel_id is not None:
            return self.conn.execute(q + " WHERE a.panel_id=? ORDER BY a.attempt_id", (panel_id,)).fetchall()
        return self.conn.execute(q + " ORDER BY a.attempt_id").fetchall()

    def cert_completion(self, attempt_id: int) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM cert_completions WHERE attempt_id=?", (attempt_id,)).fetchone()
