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
from typing import Callable, Iterable, Sequence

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


class EvidenceLedger:
    """SQLite WAL ledger. Rows are immutable (triggers abort UPDATE/DELETE)."""

    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._closed = False
        self._conn = sqlite3.connect(str(path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(_SCHEMA)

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
