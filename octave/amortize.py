"""Amortization ratchet: distill certified multi-stage wins into deployed overlay adapters (Octave-X).

Closes the expert-iteration loop:
  search (ProgramProposer) -> certify (SequentialDeployedGate) -> amortize (unmerged overlay) -> ratchet.
Strictly enforces train-only target extraction (never val/cert/sealed), SHA-256 adapter verification,
and deployed cost-per-correct dominance before ratcheting the search base. Pure Python stdlib.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .admission import sha256_file
from .evidence import KEEP
from .items import ItemLedgerError, ItemRecord, classify_failure
from .programs import ProgramGenome
from .sequential import DeployedCertError, SequentialDeployedGate, SequentialResult
from .splits import EvalSplit
from .timescales import WriteBack


class AmortizationError(Exception):
    """Fail-closed amortization or ratchet error."""


@dataclass(frozen=True)
class AmortizationTarget:
    """One verified training item where a certified program beat the base single-shot model."""
    item_id: str
    group_id: str
    split: str
    base_bucket: str
    source_program_sha: str
    base_outcome: float
    program_outcome: float


@dataclass(frozen=True)
class AmortizationReceipt:
    admitted: bool
    adapter_sha256: str
    base_program_sha: str
    ratcheted_program: ProgramGenome
    cert: SequentialResult
    write_back: WriteBack
    reason: str
    ts: float


def extract_amortization_targets(
    base_records: Sequence[ItemRecord],
    program_records: Sequence[ItemRecord],
    *,
    min_gain: float = 0.5,
) -> list[AmortizationTarget]:
    """Extract TRAIN-only items solved by a certified program where the base model failed.

    Fail-closed: refuses any record from ``val``, ``cert``, or ``sealed`` splits so evaluation
    data can never leak into adapter training.
    """
    if not base_records or not program_records:
        raise AmortizationError("base_records and program_records must be non-empty")
    def index_train(records: Sequence[ItemRecord]) -> dict[str, ItemRecord]:
        by_id: dict[str, ItemRecord] = {}
        for record in records:
            if record.split != EvalSplit.TRAIN:
                raise AmortizationError(f"amortization extraction is strictly train-only; got split={record.split!r}")
            if record.item_id in by_id:
                raise AmortizationError(f"duplicate training item_id: {record.item_id}")
            by_id[record.item_id] = record
        return by_id

    b_map, p_map = index_train(base_records), index_train(program_records)
    if set(b_map) != set(p_map):
        raise AmortizationError("base_records and program_records must cover identical item_ids")

    targets: list[AmortizationTarget] = []
    for iid in sorted(b_map):
        br, pr = b_map[iid], p_map[iid]
        if pr.outcome - br.outcome >= min_gain:
            targets.append(AmortizationTarget(
                item_id=iid,
                group_id=br.group_id,
                split=br.split,
                base_bucket=classify_failure(br).value,
                source_program_sha=pr.program_sha,
                base_outcome=br.outcome,
                program_outcome=pr.outcome,
            ))
    return targets


def admit_amortized_adapter(
    adapter_path: str | Path,
    *,
    expected_adapter_sha256: str,
    base_genome: ProgramGenome,
    champion_program_records: Sequence[ItemRecord],
    amortized_records: Sequence[ItemRecord],
    deployed_precision: str = "q4+fp16_lora",
    min_cost_reduction: float = 0.15,
    max_acc_loss: float = 0.01,
    min_items: int = 20,
    src_octave: str = "O3_MACRO",
    dst_octave: str = "O1_MICRO",
) -> AmortizationReceipt:
    """Admit an unmerged overlay adapter ONLY if it lowers deployed $/correct at non-inferior accuracy."""
    p = Path(adapter_path)
    if not p.is_file():
        raise AmortizationError(f"adapter file missing: {p}")
    actual_sha = sha256_file(p)
    if actual_sha != expected_adapter_sha256:
        raise AmortizationError(f"adapter SHA mismatch: expected {expected_adapter_sha256}, got {actual_sha}")

    held_out = (EvalSplit.VAL, EvalSplit.CERT)
    if any(r.split not in held_out for records in (champion_program_records, amortized_records) for r in records):
        raise AmortizationError("adapter admission requires val or cert records in both arms")
    if {r.item_id: r.split for r in champion_program_records} != {r.item_id: r.split for r in amortized_records}:
        raise AmortizationError("adapter admission requires identical item_ids and splits in both arms")

    gate = SequentialDeployedGate(
        required_deploy_precision=deployed_precision,
        min_items=min_items,
        min_acc_gain=0.0,
        max_acc_loss_for_cost_win=max_acc_loss,
        min_cost_reduction=min_cost_reduction,
    )
    try:
        cert = gate.evaluate(
            champion_program_records,
            amortized_records,
            candidate_deploy_precision=deployed_precision,
            mode="pareto_only",
        )
    except (DeployedCertError, ItemLedgerError) as e:
        raise AmortizationError(f"deployed certification failed: {e}") from None

    if cert.verdict != KEEP:
        raise AmortizationError(
            f"amortization refused ({cert.verdict}): {cert.reason} "
            f"(acc_delta={cert.acc_delta:+.4f}, cost_red={cert.cost_reduction_frac:+.1%})"
        )

    # Ratchet: produce the new base ProgramGenome with the unmerged overlay adapter attached
    d = base_genome.to_dict()
    d["adapter_sha"] = actual_sha
    d["deploy_precision"] = deployed_precision
    ratcheted = ProgramGenome(**d)
    wb = WriteBack(
        src=src_octave,
        dst=dst_octave,
        artifact_sha256=actual_sha,
        kind="amortized_adapter_ratchet",
        evidence_ref=cert.candidate_digest,
    )
    return AmortizationReceipt(
        admitted=True,
        adapter_sha256=actual_sha,
        base_program_sha=base_genome.sha256(),
        ratcheted_program=ratcheted,
        cert=cert,
        write_back=wb,
        reason=cert.reason,
        ts=time.time(),
    )
