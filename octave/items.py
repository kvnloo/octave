"""Per-item failure-bucket ledger and statistical headroom/power allocator (Octave-X).

Replaces scalar-only evaluation with append-only per-item outcome rows so the optimizer
can classify where failures live, compute the paired minimum detectable effect (MDE),
and fail-closed refuse proposals whose expected lift sits below the noise floor.
Pure Python stdlib.
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from ._canon import canon_json, sha256_text


class ItemLedgerError(Exception):
    """Raised when per-item evidence is malformed, incomplete, or fails a power gate."""


class FailureBucket(str, Enum):
    SOLVED = "solved"
    TRUNCATED = "truncated"
    UNCLOSED_UNPARSED = "unclosed_unparsed"
    SELECTION_GAP = "selection_gap"
    TRANSFER_GAP = "transfer_gap"
    KNOWLEDGE_BOUND = "knowledge_bound"
    FRONTIER = "frontier"


def _req_finite(val: float, name: str, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ItemLedgerError(f"{name} must be a finite number")
    f = float(val)
    if lo is not None and f < lo:
        raise ItemLedgerError(f"{name} must be >= {lo}, got {f}")
    if hi is not None and f > hi:
        raise ItemLedgerError(f"{name} must be <= {hi}, got {f}")
    return f


def _req_str(val: str, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ItemLedgerError(f"{name} must be a non-empty string")
    return val


@dataclass(frozen=True)
class ItemRecord:
    """One immutable per-item evaluation outcome on a declared split and deployed artifact."""
    item_id: str
    group_id: str
    split: str
    artifact_sha: str
    program_sha: str
    outcome: float                  # [0.0, 1.0]: exact pass or avg@k pass rate
    finish_reason: str              # "stop" | "length" | "error" | "timeout"
    tokens: int
    cost_usd: float
    latency_s: float = 0.0
    k_samples: int = 1
    parsed_ok: bool = True
    oracle_outcome: float | None = None        # best-of-k outcome on this model
    fleet_oracle_outcome: float | None = None  # best outcome across companion tiers
    knowledge_bound: bool = False
    probe_outcomes: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        _req_str(self.item_id, "item_id")
        _req_str(self.group_id, "group_id")
        _req_str(self.split, "split")
        _req_str(self.artifact_sha, "artifact_sha")
        _req_str(self.program_sha, "program_sha")
        _req_str(self.finish_reason, "finish_reason")
        _req_finite(self.outcome, "outcome", lo=0.0, hi=1.0)
        if isinstance(self.tokens, bool) or not isinstance(self.tokens, int) or self.tokens < 0:
            raise ItemLedgerError("tokens must be a non-negative integer")
        _req_finite(self.cost_usd, "cost_usd", lo=0.0)
        _req_finite(self.latency_s, "latency_s", lo=0.0)
        if isinstance(self.k_samples, bool) or not isinstance(self.k_samples, int) or self.k_samples < 1:
            raise ItemLedgerError("k_samples must be an integer >= 1")
        if self.oracle_outcome is not None:
            _req_finite(self.oracle_outcome, "oracle_outcome", lo=0.0, hi=1.0)
        if self.fleet_oracle_outcome is not None:
            _req_finite(self.fleet_oracle_outcome, "fleet_oracle_outcome", lo=0.0, hi=1.0)
        for p in self.probe_outcomes:
            _req_finite(p, "probe_outcome", lo=0.0, hi=1.0)

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "group_id": self.group_id,
            "split": self.split,
            "artifact_sha": self.artifact_sha,
            "program_sha": self.program_sha,
            "outcome": self.outcome,
            "finish_reason": self.finish_reason,
            "tokens": self.tokens,
            "cost_usd": self.cost_usd,
            "latency_s": self.latency_s,
            "k_samples": self.k_samples,
            "parsed_ok": bool(self.parsed_ok),
            "oracle_outcome": self.oracle_outcome,
            "fleet_oracle_outcome": self.fleet_oracle_outcome,
            "knowledge_bound": bool(self.knowledge_bound),
            "probe_outcomes": list(self.probe_outcomes),
        }

    @classmethod
    def from_dict(cls, d: Mapping) -> "ItemRecord":
        if not isinstance(d, Mapping):
            raise ItemLedgerError("item record must be a mapping")
        try:
            probes = tuple(float(x) for x in d.get("probe_outcomes", ()))
            return cls(
                item_id=d["item_id"],
                group_id=d.get("group_id", d["item_id"]),
                split=d["split"],
                artifact_sha=d["artifact_sha"],
                program_sha=d["program_sha"],
                outcome=float(d["outcome"]),
                finish_reason=d["finish_reason"],
                tokens=int(d["tokens"]),
                cost_usd=float(d["cost_usd"]),
                latency_s=float(d.get("latency_s", 0.0)),
                k_samples=int(d.get("k_samples", 1)),
                parsed_ok=bool(d.get("parsed_ok", True)),
                oracle_outcome=None if d.get("oracle_outcome") is None else float(d["oracle_outcome"]),
                fleet_oracle_outcome=None if d.get("fleet_oracle_outcome") is None else float(d["fleet_oracle_outcome"]),
                knowledge_bound=bool(d.get("knowledge_bound", False)),
                probe_outcomes=probes,
            )
        except (KeyError, TypeError, ValueError) as e:
            raise ItemLedgerError(f"malformed ItemRecord: {e}") from None


def classify_failure(rec: ItemRecord, *, solve_threshold: float = 0.5) -> FailureBucket:
    """Classify one ItemRecord into a mutually exclusive actionable failure bucket."""
    if rec.outcome >= solve_threshold:
        return FailureBucket.SOLVED
    if rec.finish_reason in ("length", "truncated", "max_tokens"):
        return FailureBucket.TRUNCATED
    if not rec.parsed_ok or rec.finish_reason in ("unclosed", "parse_error", "error", "timeout"):
        return FailureBucket.UNCLOSED_UNPARSED
    if rec.oracle_outcome is not None and rec.oracle_outcome >= solve_threshold:
        return FailureBucket.SELECTION_GAP
    if rec.fleet_oracle_outcome is not None and rec.fleet_oracle_outcome >= solve_threshold:
        return FailureBucket.TRANSFER_GAP
    if rec.knowledge_bound:
        return FailureBucket.KNOWLEDGE_BOUND
    return FailureBucket.FRONTIER


def records_digest(records: Sequence[ItemRecord]) -> str:
    """Deterministic SHA-256 digest over sorted canonical ItemRecord rows."""
    if not records:
        raise ItemLedgerError("cannot hash empty ItemRecord sequence")
    seen: set[str] = set()
    ordered = sorted(records, key=lambda r: r.item_id)
    for r in ordered:
        if r.item_id in seen:
            raise ItemLedgerError(f"duplicate item_id in record set: {r.item_id}")
        seen.add(r.item_id)
    return sha256_text(canon_json([r.to_dict() for r in ordered]))


# ------------------------------------------------------------ append-only ledger
_SCHEMA = """
CREATE TABLE IF NOT EXISTS item_outcomes (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              REAL    NOT NULL,
    run_id          TEXT    NOT NULL,
    split           TEXT    NOT NULL,
    artifact_sha    TEXT    NOT NULL,
    program_sha     TEXT    NOT NULL,
    item_id         TEXT    NOT NULL,
    group_id        TEXT    NOT NULL,
    outcome         REAL    NOT NULL,
    finish_reason   TEXT    NOT NULL,
    bucket          TEXT    NOT NULL,
    tokens          INTEGER NOT NULL,
    cost_usd        REAL    NOT NULL,
    latency_s       REAL    NOT NULL,
    k_samples       INTEGER NOT NULL,
    record_json     TEXT    NOT NULL,
    UNIQUE(run_id, item_id)
);
CREATE TRIGGER IF NOT EXISTS item_outcomes_no_update BEFORE UPDATE ON item_outcomes
BEGIN SELECT RAISE(ABORT, 'item_outcomes ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS item_outcomes_no_delete BEFORE DELETE ON item_outcomes
BEGIN SELECT RAISE(ABORT, 'item_outcomes ledger is append-only'); END;
"""


class ItemLedger:
    """Append-only SQLite WAL ledger of per-item outcomes and failure buckets."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.executescript(_SCHEMA)
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._conn.rollback()
            self._conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
        finally:
            self._conn.close()

    def __enter__(self) -> "ItemLedger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("ItemLedger is closed")

    def append(self, run_id: str, records: Sequence[ItemRecord]) -> str:
        """Append all ItemRecord rows for ``run_id`` atomically. Returns records_digest."""
        self._require_open()
        _req_str(run_id, "run_id")
        digest = records_digest(records)
        now = time.time()
        with self._conn:
            for r in records:
                bucket = classify_failure(r).value
                self._conn.execute(
                    "INSERT INTO item_outcomes (ts, run_id, split, artifact_sha, program_sha, "
                    "item_id, group_id, outcome, finish_reason, bucket, tokens, cost_usd, "
                    "latency_s, k_samples, record_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (now, run_id, r.split, r.artifact_sha, r.program_sha,
                     r.item_id, r.group_id, r.outcome, r.finish_reason, bucket,
                     r.tokens, r.cost_usd, r.latency_s, r.k_samples, canon_json(r.to_dict())),
                )
        return digest

    def load_run(self, run_id: str) -> list[ItemRecord]:
        self._require_open()
        rows = self._conn.execute(
            "SELECT record_json FROM item_outcomes WHERE run_id=? ORDER BY item_id",
            (run_id,),
        ).fetchall()
        return [ItemRecord.from_dict(json.loads(r[0])) for r in rows]

    def runs(self) -> list[str]:
        self._require_open()
        return [r[0] for r in self._conn.execute("SELECT run_id FROM item_outcomes GROUP BY run_id ORDER BY MIN(id)")]


# ---------------------------------------------------- headroom & power allocator
def _norm_ppf(p: float) -> float:
    """Acklam-style / rational approx for standard normal quantile (stdlib only, accuracy < 4e-4)."""
    if not (0.0 < p < 1.0):
        raise ItemLedgerError("probability must be in (0, 1)")
    # Bisection over math.erf is exact to 1e-10 and trivial in stdlib!
    lo, hi = -8.0, 8.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        cdf = 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0)))
        if cdf < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def paired_mde(
    n_items: int,
    *,
    k_samples: int = 1,
    discordant_rate: float = 0.11,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float:
    """Minimum detectable pooled accuracy delta (fraction in [0, 1]) for a paired eval.

    Under paired McNemar / paired-mean comparison with discordant flip rate ``p_d``:
      Var(mean_diff) ~= p_d / (n_items * k_samples)
      MDE = (z_{1 - alpha/2} + z_power) * sqrt(p_d / (n_items * k_samples))
    Using ``avg@k`` per item reduces sampling variance by ~1/k (capped conservatively at sqrt(k) on SD).
    """
    if isinstance(n_items, bool) or not isinstance(n_items, int) or n_items < 1:
        raise ItemLedgerError("n_items must be an integer >= 1")
    if isinstance(k_samples, bool) or not isinstance(k_samples, int) or k_samples < 1:
        raise ItemLedgerError("k_samples must be an integer >= 1")
    _req_finite(discordant_rate, "discordant_rate", lo=1e-6, hi=1.0)
    _req_finite(alpha, "alpha", lo=1e-6, hi=0.5)
    _req_finite(power, "power", lo=0.5, hi=0.9999)
    z = _norm_ppf(1.0 - alpha / 2.0) + _norm_ppf(power)
    return min(1.0, z * math.sqrt(discordant_rate / (n_items * k_samples)))


@dataclass(frozen=True)
class HeadroomReport:
    n_items: int
    pooled_accuracy: float
    total_cost_usd: float
    cost_per_correct: float
    mean_tokens: float
    p95_latency_s: float
    mde: float
    bucket_counts: Mapping[str, int]
    bucket_fractions: Mapping[str, float]
    digest: str

    def top_actionable_buckets(self) -> list[tuple[FailureBucket, int]]:
        actionable = (
            FailureBucket.TRUNCATED,
            FailureBucket.UNCLOSED_UNPARSED,
            FailureBucket.SELECTION_GAP,
            FailureBucket.TRANSFER_GAP,
            FailureBucket.KNOWLEDGE_BOUND,
            FailureBucket.FRONTIER,
        )
        pairs = [(b, self.bucket_counts.get(b.value, 0)) for b in actionable]
        return sorted([p for p in pairs if p[1] > 0], key=lambda x: -x[1])


@dataclass(frozen=True)
class ProposalSpec:
    """A structured proposal declaring its target failure bucket and expected conversion."""
    name: str
    target_bucket: FailureBucket
    expected_conversion_rate: float    # fraction of target bucket expected to convert (0, 1]
    eval_cost_usd: float = 0.0
    k_samples: int = 1


@dataclass(frozen=True)
class PowerDecision:
    admitted: bool
    reason: str
    bucket_fraction: float
    predicted_lift: float
    required_mde: float


class HeadroomAllocator:
    """Diagnose failure headroom from per-item records and power-gate candidate proposals."""

    def __init__(self, *, discordant_rate: float = 0.11, alpha: float = 0.05, power: float = 0.80):
        self.discordant_rate = _req_finite(discordant_rate, "discordant_rate", lo=1e-6, hi=1.0)
        self.alpha = _req_finite(alpha, "alpha", lo=1e-6, hi=0.5)
        self.power = _req_finite(power, "power", lo=0.5, hi=0.9999)

    def analyze(self, records: Sequence[ItemRecord], *, k_samples: int | None = None) -> HeadroomReport:
        if not records:
            raise ItemLedgerError("HeadroomAllocator.analyze requires at least one ItemRecord")
        digest = records_digest(records)
        n = len(records)
        eff_k = k_samples if k_samples is not None else min(r.k_samples for r in records)
        acc = sum(r.outcome for r in records) / n
        tot_cost = sum(r.cost_usd for r in records)
        correct_sum = sum(r.outcome for r in records)
        cpc = (tot_cost / correct_sum) if correct_sum > 0 else float("inf")
        mean_tok = sum(r.tokens for r in records) / n
        lats = sorted(r.latency_s for r in records)
        p95_lat = lats[min(n - 1, int(math.floor(0.95 * (n - 1))))]
        counts: dict[str, int] = {b.value: 0 for b in FailureBucket}
        for r in records:
            counts[classify_failure(r).value] += 1
        fracs = {k: v / n for k, v in counts.items()}
        mde = paired_mde(n, k_samples=eff_k, discordant_rate=self.discordant_rate,
                         alpha=self.alpha, power=self.power)
        return HeadroomReport(
            n_items=n,
            pooled_accuracy=acc,
            total_cost_usd=tot_cost,
            cost_per_correct=cpc,
            mean_tokens=mean_tok,
            p95_latency_s=p95_lat,
            mde=mde,
            bucket_counts=counts,
            bucket_fractions=fracs,
            digest=digest,
        )

    def gate_proposal(self, proposal: ProposalSpec, report: HeadroomReport) -> PowerDecision:
        """Fail-closed: refuse proposals targeting empty/solved buckets or predicted lift < MDE."""
        if not isinstance(proposal.target_bucket, FailureBucket) or proposal.target_bucket == FailureBucket.SOLVED:
            return PowerDecision(False, "invalid or already-solved target bucket", 0.0, 0.0, report.mde)
        try:
            conv = _req_finite(proposal.expected_conversion_rate, "expected_conversion_rate", lo=1e-6, hi=1.0)
            req_mde = paired_mde(
                report.n_items,
                k_samples=proposal.k_samples,
                discordant_rate=self.discordant_rate,
                alpha=self.alpha,
                power=self.power,
            )
        except ItemLedgerError as e:
            return PowerDecision(False, f"invalid proposal: {e}", 0.0, 0.0, report.mde)

        bfrac = report.bucket_fractions.get(proposal.target_bucket.value, 0.0)
        if bfrac <= 0.0:
            return PowerDecision(False, f"zero headroom in bucket '{proposal.target_bucket.value}'", 0.0, 0.0, req_mde)
        lift = bfrac * conv
        if lift < req_mde:
            return PowerDecision(
                False,
                f"underpowered: predicted lift {lift:.4f} < MDE {req_mde:.4f} (n={report.n_items}, k={proposal.k_samples})",
                bfrac,
                lift,
                req_mde,
            )
        return PowerDecision(True, "ok", bfrac, lift, req_mde)
