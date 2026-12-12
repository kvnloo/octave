"""SHA-256 admission and atomic symlink promotion.

Layout under ``root``::

    releases/<sha256>/<name>   immutable, content-addressed copies
    current -> releases/<sha>  atomic symlink (tmp symlink + os.replace)
    manifest.json              admitted artifacts and their evidence binding
    history.jsonl              append-only promote / rollback log

Fail closed: a promotion needs ``KEEP`` evidence bound to this exact hash AND a passing
cut-list report AND matching bytes AND (when guards are declared) every hard guard re-verified. Rollback re-verifies the target hash before swapping.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .guards import ConstraintSpec, GuardError, reverify_receipt_guards
from .reducer import RawObservation, ReducerError, ReducerSpec, raw_digest, reduce_metrics
from .splits import OPTIMIZABLE, SplitPlan

try:
    import fcntl
except ImportError:  # pragma: no cover (non-POSIX)
    fcntl = None


class AdmissionError(Exception):
    """Admission refused. The message says which gate failed."""


class TamperError(AdmissionError):
    """Bytes on disk no longer match their recorded SHA-256."""


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class AdmissionDecision:
    sha256: str
    name: str
    baseline_sha256: str
    evidence_ref: str
    admitted_at: float


def _verdict_of(evidence) -> tuple[str, str | None, str | None]:
    """Accept a dict receipt: ``{verdict, candidate_sha256, baseline_sha256}``."""
    if isinstance(evidence, dict):
        return evidence.get("verdict", ""), evidence.get("candidate_sha256"), evidence.get("baseline_sha256")
    raise AdmissionError("evidence must be a receipt dict")


def _reverify_reducer(evidence: dict, reducer: ReducerSpec, plan: SplitPlan | None,
                      guards: Sequence[ConstraintSpec]) -> None:
    """Recompute every reduction from the receipt's raw rows; metrics must match exactly, nothing is trusted."""
    block = evidence.get("reducer")
    if not isinstance(block, dict) or block.get("id") != reducer.id or block.get("identity") != reducer.identity():
        raise AdmissionError("receipt carries no evidence from the configured trusted reducer")
    tiers = block.get("tiers")
    if not isinstance(tiers, dict) or not tiers.get("tier_b"):
        raise AdmissionError("receipt carries no reduced tier_b evidence")
    need = {"tier_b"} | {g.split for g in guards}
    gobs = (evidence.get("guards") or {}).get("observations") if isinstance(evidence.get("guards"), dict) else None
    for tier in sorted(need | set(tiers)):
        evals = tiers.get(tier) or []
        if tier in need and not evals:
            raise AdmissionError(f"receipt carries no reduced {tier} evidence")
        reduced = []
        for e in evals:
            try:
                obs = tuple(RawObservation.from_dict(r) for r in e["raw"])
                if raw_digest(obs) != e.get("raw_digest"):
                    raise AdmissionError("raw digest mismatch")
                if plan is not None and sorted((o.item_id, o.group_id) for o in obs) != list(plan.manifest().pairs()):
                    raise AdmissionError("raw observations do not cover the declared split exactly")
                metrics = reduce_metrics(obs, reducer)
            except (ReducerError, KeyError, TypeError) as ex:
                raise AdmissionError(f"reducer evidence unusable: {type(ex).__name__}") from None
            if metrics != e.get("metrics"):
                raise AdmissionError("reported metrics differ from the host reduction of the raw observations")
            reduced.append(metrics)
        if tier in need:
            seen = gobs.get(tier) if isinstance(gobs, dict) else None
            ok = (isinstance(seen, list) and len(seen) == len(reduced) and all(
                isinstance(o, dict) and all(k in r and o[k] == r[k] for k in o) for o, r in zip(seen, reduced)))
            if not ok:   # receipts keep only guard-relevant metrics, each of which must equal the reduction exactly
                raise AdmissionError(f"guard observations for {tier} differ from the host reduction")


def admit(artifact: str | Path, *, evidence: dict, cutlist_report, expected_sha256: str | None = None,
          evidence_ref: str = "", guards: Sequence[ConstraintSpec] = (),
          reducer: ReducerSpec | None = None, plan: SplitPlan | None = None) -> AdmissionDecision:
    """The admission gate. Raises :class:`AdmissionError` unless every condition holds.

    With ``guards`` the receipt's recorded observations are re-judged here against the caller's own
    constraint set (the receipt's own ``passed`` flag is never trusted), so a hand-built KEEP receipt
    cannot bypass a hard guard. A receipt that records a failed guard block is refused even without ``guards``.

    With ``reducer`` every reduction in the receipt is recomputed from its raw rows (exact equality) and the guard
    observations must equal the recomputed metrics; self-reported summaries cannot pass. With ``plan`` the receipt
    must name the plan's split and manifest digest and the split must be optimizable (never ``cert``/``sealed``).
    A configured ``reducer``/``plan`` is never satisfied by a receipt that omits the corresponding metadata.
    """
    p = Path(artifact)
    if not p.is_file():
        raise AdmissionError(f"artifact not found: {p.name}")
    sha = sha256_file(p)
    if expected_sha256 is not None and sha != expected_sha256:
        raise TamperError(f"hash mismatch: expected {expected_sha256[:12]}, got {sha[:12]}")
    if cutlist_report is None or getattr(cutlist_report, "passed", False) is not True:
        raise AdmissionError("cut-list report missing or failed")
    verdict, cand, base = _verdict_of(evidence)
    if verdict != "KEEP":
        raise AdmissionError(f"evidence verdict is {verdict or 'missing'}, need KEEP")
    if cand != sha:
        raise AdmissionError("evidence is not bound to this artifact hash")
    if not base:
        raise AdmissionError("evidence names no baseline hash")
    if plan is not None:
        if plan.split not in OPTIMIZABLE:
            raise AdmissionError(f"the {plan.split.value} split can never admit a champion")
        if evidence.get("eval_split") != plan.split.value or evidence.get("manifest_digest") != plan.manifest_digest:
            raise AdmissionError("evidence was not gathered on the declared split manifest")
    if reducer is not None:
        _reverify_reducer(evidence, reducer, plan, guards)
    block = evidence.get("guards")
    if isinstance(block, dict) and block.get("passed") is not True:
        raise AdmissionError("evidence records a failed hard guard")
    if guards:
        try:
            res = reverify_receipt_guards(evidence, guards)
        except GuardError as e:
            raise AdmissionError(f"guard evidence unusable: {e}") from None
        if not res.passed:
            raise AdmissionError("hard guard violated: " + ", ".join(res.names()))
    return AdmissionDecision(sha, p.name, base, evidence_ref, time.time())


class Promoter:
    """Content-addressed releases with an atomic ``current`` symlink and rollback."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.releases = self.root / "releases"
        self.releases.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "manifest.json"
        self.history_path = self.root / "history.jsonl"

    # -- locking ------------------------------------------------------------
    @contextmanager
    def _lock(self):
        lf = open(self.root / ".lock", "a")
        try:
            if fcntl:
                fcntl.flock(lf, fcntl.LOCK_EX)
            yield
        finally:
            if fcntl:
                fcntl.flock(lf, fcntl.LOCK_UN)
            lf.close()

    # -- manifest / history -------------------------------------------------
    def manifest(self) -> dict:
        try:
            return json.loads(self.manifest_path.read_text())
        except FileNotFoundError:
            return {"schema": 1, "artifacts": {}}

    def _save_manifest(self, m: dict) -> None:
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, self.manifest_path)

    def history(self) -> list[dict]:
        if not self.history_path.exists():
            return []
        return [json.loads(ln) for ln in self.history_path.read_text().splitlines() if ln.strip()]

    def _log(self, **row) -> None:
        row["ts"] = time.time()
        fd = os.open(self.history_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, (json.dumps(row, sort_keys=True) + "\n").encode())
            os.fsync(fd)
        finally:
            os.close(fd)

    def stack(self) -> list[str]:
        """Champion stack by replaying history: promote pushes, rollback pops. Top = current."""
        st: list[str] = []
        for h in self.history():
            if h["op"] == "promote":
                if not st or st[-1] != h["sha256"]:
                    st.append(h["sha256"])
            elif h["op"] == "rollback" and len(st) > 1:
                st.pop()
        return st

    # -- release dirs -------------------------------------------------------
    def release_path(self, sha: str) -> Path:
        d = self.releases / sha
        try:
            files = [f for f in d.iterdir() if f.is_file()]
        except FileNotFoundError:
            raise AdmissionError(f"no release for {sha[:12]}") from None
        if len(files) != 1:
            raise AdmissionError(f"release {sha[:12]} is malformed")
        return files[0]

    def verify_release(self, sha: str) -> Path:
        p = self.release_path(sha)
        actual = sha256_file(p)
        if actual != sha:
            raise TamperError(f"release {sha[:12]} content hash is {actual[:12]}")
        return p

    def _swap(self, sha: str) -> None:
        tmp = self.root / "current.tmp"
        if tmp.is_symlink() or tmp.exists():
            tmp.unlink()
        os.symlink(os.path.join("releases", sha), tmp)
        os.replace(tmp, self.root / "current")

    # -- public API ---------------------------------------------------------
    def current_sha(self) -> str | None:
        link = self.root / "current"
        return os.path.basename(os.readlink(link)) if link.is_symlink() else None

    def current_path(self) -> Path | None:
        sha = self.current_sha()
        return self.verify_release(sha) if sha else None

    def verify_current(self) -> str:
        sha = self.current_sha()
        if sha is None:
            raise AdmissionError("no current champion")
        self.verify_release(sha)
        return sha

    def promote(self, artifact: str | Path, decision: AdmissionDecision) -> str:
        """Stage the artifact, re-verify its hash, then swap ``current`` atomically."""
        src = Path(artifact)
        with self._lock():
            if sha256_file(src) != decision.sha256:
                raise TamperError("artifact changed between admission and promotion")
            rdir = self.releases / decision.sha256
            if not rdir.exists():
                stage = self.releases / f".stage-{decision.sha256[:12]}-{os.getpid()}"
                if stage.exists():
                    shutil.rmtree(stage)
                stage.mkdir()
                shutil.copy2(src, stage / decision.name)
                if sha256_file(stage / decision.name) != decision.sha256:
                    shutil.rmtree(stage)
                    raise TamperError("staged copy hash mismatch")
                os.replace(stage, rdir)
            self.verify_release(decision.sha256)
            m = self.manifest()
            m["artifacts"][decision.sha256] = {
                "name": decision.name, "baseline_sha256": decision.baseline_sha256,
                "evidence_ref": decision.evidence_ref, "admitted_at": decision.admitted_at}
            self._save_manifest(m)
            self._swap(decision.sha256)
            self._log(op="promote", sha256=decision.sha256, baseline_sha256=decision.baseline_sha256,
                      evidence_ref=decision.evidence_ref)
        return decision.sha256

    def bootstrap(self, artifact: str | Path) -> str:
        """Install the very first champion (no baseline to beat). Marked as genesis."""
        src = Path(artifact)
        sha = sha256_file(src)
        dec = AdmissionDecision(sha, src.name, sha, "genesis", time.time())
        return self.promote(src, dec)

    def rollback(self) -> str:
        """Swap ``current`` back to the previous champion after re-verifying its bytes."""
        with self._lock():
            st = self.stack()
            if len(st) < 2:
                raise AdmissionError("nothing to roll back to")
            target = st[-2]
            self.verify_release(target)
            self._swap(target)
            self._log(op="rollback", sha256=target, from_sha256=st[-1])
        return target
