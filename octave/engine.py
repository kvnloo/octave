"""OctaveEngine: cut-list -> build -> Tier-S -> ABBA Tier-B -> archive -> admission -> ledger."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from .adapter import EvaluationError, Measurement, TargetAdapter
from .admission import AdmissionError, Promoter, admit, sha256_bytes
from .archive import Axis, Funnel, FunnelConfig, MapElitesArchive
from .cutlist import CutList, default_cutlist
from .guards import ConstraintSpec, check_unique, evaluate_guards, guard_receipt, specs_sha256
from .evidence import (CertBudgetExhausted, CertError, CertPanel, CertResult, DecisionTSV, EvidenceLedger,
                       INCONCLUSIVE, KEEP, REJECT)
from ._canon import canon_json, sha256_text
from .reducer import RawObservation, ReducerError, ReducerSpec, raw_digest, reduce_metrics
from .splits import OPTIMIZABLE, EvalSplit, SplitPlan, SplitPolicyError, verify_disjoint
from .timescales import Ladder, Scheduler

def _clean(x):
    """JSON-safe copy: non-finite floats become None so receipts always serialize."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


Proposer = Callable[[bytes, int, "object"], "bytes | None"]


@dataclass
class StepResult:
    stage: str                      # cutlist | build | duplicate | tier_s | guard | tier_b | admission
    verdict: str
    promoted: bool = False
    candidate_sha256: str | None = None
    reason: str = ""
    decision: dict | None = None
    archive_status: str | None = None


class OctaveEngine:
    def __init__(self, adapter: TargetAdapter, workdir: str | Path, *, cutlist: CutList | None = None,
                 funnel: FunnelConfig | None = None, ladder: Ladder | None = None,
                 scheduler: Scheduler | None = None, tier_s_octave: str | None = None,
                 tier_b_octave: str | None = None, tuning_seeds: Sequence[int] = (0,),
                 constraints: Sequence[ConstraintSpec] | None = None, reducer: ReducerSpec | None = None,
                 split_plan: SplitPlan | None = None, eval_split: EvalSplit | str = EvalSplit.TRAIN):
        self.adapter = adapter
        self.reducer = reducer
        self.plan = split_plan
        self.eval_split = EvalSplit(split_plan.split if split_plan is not None else eval_split)
        self.constraints = check_unique(constraints if constraints is not None
                                        else getattr(adapter, "constraints", ()))
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.cutlist = cutlist if cutlist is not None else default_cutlist()
        self.funnel = Funnel(funnel or FunnelConfig(), adapter.lower_is_better)
        self.sched = scheduler or Scheduler(ladder)
        if ladder is not None and self.sched.ladder.octaves != ladder.octaves:
            raise ValueError("scheduler and ladder disagree")
        octs = list(self.ladder)
        self.tier_s_octave = tier_s_octave or octs[min(1, len(octs) - 1)].name
        self.tier_b_octave = tier_b_octave or octs[min(2, len(octs) - 1)].name
        self.level = self.tier_s_octave
        self.tuning_seeds = tuple(tuning_seeds)
        self.promoter = Promoter(self.workdir / "champion")
        self.ledger = EvidenceLedger(self.workdir / "evidence.db")
        self.tsv = DecisionTSV(self.workdir / "decision.tsv")
        self.archive = MapElitesArchive(adapter.axes, path=self.workdir / "archive.json")
        self._sources = self.workdir / "sources"
        self._sources.mkdir(exist_ok=True)
        self._staging = self.workdir / "staging"
        self._staging.mkdir(exist_ok=True)
        self._champ_s: float | None = None
        if self.promoter.current_sha():
            self._refresh_champion()

    @property
    def ladder(self) -> Ladder:
        return self.sched.ladder

    # ------------------------------------------------------------ lifecycle
    def close(self) -> None:
        """Release the evidence ledger's SQLite handle. Idempotent."""
        self.ledger.close()

    def __enter__(self) -> "OctaveEngine":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------- champion
    @property
    def started(self) -> bool:
        return self.promoter.current_sha() is not None

    def champion_sha(self) -> str:
        sha = self.promoter.current_sha()
        if sha is None:
            raise AdmissionError("engine not started; call start(baseline_source)")
        return sha

    def champion_artifact(self) -> bytes:
        return self.promoter.verify_release(self.champion_sha()).read_bytes()  # hash-verified every read

    def champion_source(self) -> bytes:
        return (self._sources / self.champion_sha()).read_bytes()

    def _refresh_champion(self) -> None:
        self._champ_s = self.adapter.eval_tier_s(self.champion_artifact()).require()

    def _require_optimizable(self) -> None:
        """``sealed`` is never evaluated and ``cert`` only through :meth:`certify`; neither feeds the search loop."""
        if self.eval_split not in OPTIMIZABLE:
            raise SplitPolicyError(f"optimization is not allowed on the {self.eval_split.value} split")

    def _trusted(self, m: Measurement, plan: SplitPlan | None) -> tuple[dict, dict | None]:
        """Metrics the guards may judge. With a reducer they come ONLY from the host reduction of ``m.raw``."""
        if self.reducer is None:
            return dict(m.metrics), None
        try:
            if not m.ok or m.raw is None:
                raise ReducerError("measurement carries no raw observations")
            obs = tuple(m.raw)
            if plan is not None and sorted((o.item_id, o.group_id) for o in obs) != list(plan.manifest().pairs()):
                raise ReducerError("raw observations do not cover the declared split exactly")
            metrics = reduce_metrics(obs, self.reducer)
            vk = self.reducer.value_key
            if vk is not None and not (isinstance(m.value, (int, float)) and m.value == metrics[vk]):
                raise ReducerError("reported value differs from the host reduction")
        except ReducerError as e:
            raise EvaluationError(f"trusted reduction failed: {e}") from None
        return metrics, {"raw_digest": raw_digest(obs), "raw": [o.to_dict() for o in obs], "metrics": metrics}

    def start(self, baseline_source: bytes) -> str:
        self._require_optimizable()
        if self.started:
            raise AdmissionError("engine already started")
        rep = self.cutlist.check(*self._inspect(baseline_source))
        if not rep.passed:
            raise AdmissionError("baseline violates the cut-list: " + ", ".join(v.rule_id for v in rep.violations))
        b = self.adapter.build(baseline_source)
        if not b.ok:
            raise AdmissionError("baseline failed to build")
        sha = sha256_bytes(b.artifact)
        path = self._stage(sha, b.artifact)
        (self._sources / sha).write_bytes(baseline_source)
        meas = self.adapter.eval_tier_s(b.artifact)
        self._champ_s = meas.require()
        try:
            base_metrics, _ = self._trusted(meas, self.plan)
        except EvaluationError as e:
            raise AdmissionError(f"baseline evidence unusable: {e}") from None
        gres = self._guards({"tier_s": [base_metrics]}, "tier_s")
        if not gres.passed:
            raise AdmissionError("baseline violates hard guards: " + ", ".join(gres.names()))
        self.promoter.bootstrap(path)
        self.archive.insert(sha, self._fitness(self._champ_s), self.adapter.descriptor(b.artifact, meas), None,
                            {"genesis": True})
        return sha

    # ------------------------------------------------------------- helpers
    def _inspect(self, source: bytes):
        i = self.adapter.inspect_source(source)
        return i.text, i.flags

    def _stage(self, sha: str, artifact: bytes) -> Path:
        p = self._staging / f"artifact-{sha[:12]}"
        p.write_bytes(artifact)
        return p

    def _guards(self, observations: dict, *splits: str):
        """Judge the declared constraints whose split is in ``splits`` (fail-closed on missing evidence)."""
        return evaluate_guards([c for c in self.constraints if c.split in splits], observations)

    def _fitness(self, value: float) -> float:
        return -value if self.adapter.lower_is_better else value

    def _log(self, cand: str, base: str, octave: str, split: str, verdict: str, receipt: dict,
             seed: int = 0, ci: tuple[float, float] | None = None, reason: str = "", n: int = 0,
             mean: float | str = "", p: float | str = "") -> None:
        lo, hi = (_clean(ci[0]), _clean(ci[1])) if ci else (None, None)
        self.ledger.record(candidate_sha256=cand, baseline_sha256=base, octave=octave, split=split, seed=seed,
                           metric=self.adapter.metric, verdict=verdict, receipt=_clean(receipt),
                           ci_low=lo, ci_high=hi)
        self.tsv.append(candidate_sha256=cand, baseline_sha256=base, octave=octave, split=split, seed=seed,
                        metric=self.adapter.metric, n=n, mean=mean, ci_low=ci[0] if ci else "",
                        ci_high=ci[1] if ci else "", p_value=p, verdict=verdict, reason=reason)

    def _finish(self, res: StepResult) -> StepResult:
        """Scheduler bookkeeping: a promotion resets the search octave, a miss may escalate it."""
        if res.promoted:
            self.sched.record(self.level, True)
            self.level = self.tier_s_octave
        else:
            up = self.sched.record(self.level, False)
            if up is not None:
                self.level = up.name
        return res

    # ----------------------------------------------------------------- step
    def step(self, source: bytes, parent_sha256: str | None = None) -> StepResult:
        self._require_optimizable()
        base = self.champion_sha()
        src_sha = sha256_bytes(source)
        self.sched.begin_cycle(self.tier_s_octave)
        screen_elapsed = self.sched.start_interval()
        # 1. cut-list (before any compile or benchmark spend)
        rep = self.cutlist.check(*self._inspect(source))
        if not rep.passed:
            self._log(src_sha, base, self.tier_s_octave, "cutlist", REJECT, rep.to_dict(),
                      reason=",".join(v.rule_id for v in rep.violations))
            return self._finish(StepResult("cutlist", REJECT, candidate_sha256=src_sha,
                                           reason=",".join(v.rule_id for v in rep.violations)))
        # 2. build
        b = self.adapter.build(source)
        if not b.ok:
            self._log(src_sha, base, self.tier_s_octave, "build", REJECT, {"log": b.log[-200:]}, reason="build failed")
            return self._finish(StepResult("build", REJECT, candidate_sha256=src_sha, reason="build failed"))
        sha = sha256_bytes(b.artifact)
        if sha == base or any(r["baseline_sha256"] == base and r["split"] in ("tier_s", "tier_b")
                              for r in self.ledger.rows(sha)):
            return self._finish(StepResult("duplicate", REJECT, candidate_sha256=sha, reason="already evaluated"))
        (self._sources / sha).write_bytes(source)
        # 3. Tier-S screen (hard guards first: a guard breach is fatal however good the primary metric looks)
        ms = self.adapter.eval_tier_s(b.artifact)
        screen_s = screen_elapsed()
        self.sched.charge(self.tier_s_octave, screen_s)
        if ms.ok:
            self.sched.observe(self.tier_s_octave, screen_s)
        ms_metrics: dict = {}
        ms_ev = None
        if ms.ok and (self.constraints or self.reducer is not None):
            try:
                ms_metrics, ms_ev = self._trusted(ms, self.plan)
            except EvaluationError as e:
                self._log(sha, base, self.tier_s_octave, "tier_s", REJECT, {"error": str(e)}, reason="eval failure")
                return self._finish(StepResult("tier_s", REJECT, candidate_sha256=sha,
                                               reason="eval failure (fail-closed)"))
        if ms.ok and self.constraints:
            gs = self._guards({"tier_s": [ms_metrics]}, "tier_s")
            if not gs.passed:
                why = "hard guard violated: " + ", ".join(gs.names())  # names only: the proposer never sees values
                self._log(sha, base, self.tier_s_octave, "tier_s", REJECT,
                          {"champion": self._champ_s, "candidate": ms.value, "guards": guard_receipt(
                              [c for c in self.constraints if c.split == "tier_s"], {"tier_s": [ms_metrics]}, gs),
                           "reason": why}, reason=why)
                return self._finish(StepResult("guard", REJECT, candidate_sha256=sha, reason=why))
        if not ms.ok or not self.funnel.screen(self._champ_s, ms.value):
            why = ms.detail or (f"tier-S {ms.value:.6g} is not {self.funnel.cfg.screen_gain:.2%} better than "
                                f"champion {self._champ_s:.6g}")
            self._log(sha, base, self.tier_s_octave, "tier_s", REJECT,
                      {"champion": self._champ_s, "candidate": ms.value if ms.ok else None, "reason": why},
                      reason=why)
            return self._finish(StepResult("tier_s", REJECT, candidate_sha256=sha, reason=why))
        # 4. Tier-B: interleaved ABBA/ABAB on holdout seeds, vs the live (hash-verified) champion
        if self.tier_b_octave != self.tier_s_octave:
            self.sched.begin_cycle(self.tier_b_octave)
        paired_elapsed = self.sched.start_interval()
        champ_art = self.champion_artifact()
        champ_metrics: list = []
        cand_metrics: list = []
        cand_ev: list = []

        def run_champion(seed: int) -> float:
            m = self.adapter.eval_tier_b(champ_art, seed)
            v = m.require()
            champ_metrics.append(m.metrics)
            return v

        def run_candidate(seed: int) -> float:
            m = self.adapter.eval_tier_b(b.artifact, seed)
            v = m.require()
            met, ev = self._trusted(m, self.plan)
            cand_metrics.append(met)
            if ev is not None:
                cand_ev.append(ev)
            return v
        try:
            fr = self.funnel.certify(run_champion, run_candidate, self.tuning_seeds,
                                     test=sum(r["split"] == "tier_b" for r in self.ledger.rows()),
                                     promotions=len(self.promoter.stack()) - 1)
        except EvaluationError as e:
            self._log(sha, base, self.tier_b_octave, "tier_b", REJECT, {"error": str(e)}, reason="eval failure")
            return self._finish(StepResult("tier_b", REJECT, candidate_sha256=sha, reason="eval failure (fail-closed)"))
        paired_s = paired_elapsed()
        self.sched.charge(self.tier_b_octave, paired_s)
        if self.tier_b_octave != self.tier_s_octave:
            self.sched.observe(self.tier_b_octave, paired_s)
        if self.reducer is None:  # both arms ran side by side: guards may bound a ratio, which drift cannot move
            for c, m in zip(champ_metrics, cand_metrics):
                m.update({f"{k}_vs_champion": m[k] / c[k] for k in tuple(m) if c.get(k)})
        d = fr.decision
        verdict, reasons = d.verdict, list(d.reasons)
        receipt = {"verdict": verdict, "candidate_sha256": sha, "baseline_sha256": base,
                   "scheme": self.funnel.cfg.scheme, "seeds": fr.seeds, "tier_s": ms.value,
                   "champion_tier_s": self._champ_s, "eval_split": self.eval_split.value, **d.to_dict()}
        if self.plan is not None:
            receipt["manifest_digest"] = self.plan.manifest_digest
        if self.reducer is not None:
            receipt["reducer"] = {"id": self.reducer.id, "identity": self.reducer.identity(),
                                  "tiers": {"tier_s": [ms_ev] if ms_ev else [], "tier_b": cand_ev}}
        stage = "tier_b"
        if self.constraints:
            obs = {"tier_s": [ms_metrics], "tier_b": cand_metrics}
            gres = self._guards(obs, "tier_s", "tier_b")
            receipt["guards"] = guard_receipt(self.constraints, obs, gres)
            if not gres.passed:  # fail closed: a statistical KEEP never survives a hard-guard breach
                # holdout diagnostics stay in the ledger: the proposer learns only that a hard guard was violated
                reasons.append("hard guard violated on the holdout (details in the ledger)")
                if verdict == KEEP:
                    receipt["stat_verdict"], verdict, stage = KEEP, REJECT, "guard"
                    receipt["verdict"] = REJECT
        self._log(sha, base, self.tier_b_octave, "tier_b", verdict, receipt, seed=self.funnel.cfg.master_seed,
                  ci=(d.ci_low, d.ci_high), reason="; ".join(reasons), n=d.n, mean=d.mean, p=d.p_value)
        if verdict != KEEP:
            return self._finish(StepResult(stage, verdict, candidate_sha256=sha,
                                           reason="; ".join(reasons), decision=d.to_dict()))
        # 5. archive, 6. admission + atomic promotion, 7. ledger
        status = self.archive.insert(sha, fr.fitness, self.adapter.descriptor(b.artifact, ms), parent_sha256 or base,
                                     {"tier_s": ms.value})
        try:
            path = self._stage(sha, b.artifact)
            dec = admit(path, evidence=receipt, cutlist_report=rep, expected_sha256=sha,
                        evidence_ref=f"tier_b:{self.funnel.cfg.master_seed}", guards=self.constraints,
                        reducer=self.reducer, plan=self.plan)
            self.promoter.promote(path, dec)
        except AdmissionError as e:
            self._log(sha, base, self.tier_b_octave, "admission", REJECT, {"error": str(e)}, reason=str(e))
            return self._finish(StepResult("admission", REJECT, candidate_sha256=sha, reason=str(e),
                                           decision=d.to_dict(), archive_status=status))
        self._champ_s = ms.value
        if self.tier_b_octave != self.tier_s_octave:  # slow-octave win becomes the fast octave's baseline
            wb = self.sched.write_back(self.tier_b_octave, self.tier_s_octave, sha, "champion_baseline", receipt_ref(receipt))
            self.sched.ack(wb)
        self._log(sha, base, self.tier_b_octave, "admission", KEEP, {"promoted": True, "archive": status},
                  reason="promoted")
        return self._finish(StepResult("admission", KEEP, True, sha, "promoted", d.to_dict(), status))

    # ------------------------------------------------------------------ run
    def run(self, proposer: Proposer, iterations: int,
            on_step: Callable[[int, StepResult], None] | None = None) -> list[StepResult]:
        self._require_optimizable()
        out = []
        for i in range(iterations):
            src = proposer(self.champion_source(), i, self.ladder.get(self.level))
            if src is None:
                r = self._finish(StepResult("build", REJECT, reason="proposer returned nothing"))
            else:
                r = self.step(src)
            out.append(r)
            if on_step:
                on_step(i, r)
        return out

    # ---------------------------------------------------------- certification
    def certify(self, source: bytes, panel: CertPanel, plan: SplitPlan, *, seed: int = 0) -> CertResult:
        """Run a candidate once on a hidden ``cert`` panel under a budgeted, ledger-reserved attempt.

        Every policy check and the build happen first (none touches the panel). Then one attempt is reserved
        and committed; only then does the target run, so an exhausted panel never sees the target and a crash
        consumes the attempt. The caller receives only a verdict and the remaining budget; margins, guard
        names, raw digests and errors go to the restricted ledger and never into the search loop.
        """
        if plan.split != EvalSplit.CERT or plan.tier != "tier_b":
            raise SplitPolicyError("certification requires a tier_b plan on the cert split")
        if panel.panel_digest != plan.manifest_digest:
            raise SplitPolicyError("panel digest does not match the cert manifest")
        if self.plan is not None:  # the optimization plan and the cert plan must be one consistent family
            mine = {m.split: m for m in self.plan.manifests}
            if mine.get(EvalSplit.CERT, plan.manifest()).digest != plan.manifest().digest:
                raise SplitPolicyError("cert manifest differs from the engine's split plan")
            verify_disjoint([*(m for m in self.plan.manifests if m.split != EvalSplit.CERT), plan.manifest()])
        specs = [c for c in self.constraints if c.split == "tier_b"]
        if not specs:
            raise SplitPolicyError("certification needs at least one tier_b constraint")
        ev = getattr(self.adapter, "eval_split", None)
        if not callable(ev):
            raise SplitPolicyError("adapter has no eval_split")
        base = self.champion_sha()
        rep = self.cutlist.check(*self._inspect(source))
        b = self.adapter.build(source) if rep.passed else None
        if b is None or not b.ok:
            raise AdmissionError("candidate rejected before certification (cut-list or build)")
        sha = sha256_bytes(b.artifact)
        spec_digest = sha256_text(canon_json({
            "specs": specs_sha256(specs), "reducer": self.reducer.identity() if self.reducer else None,
            "tier": plan.tier, "split": plan.split.value, "baseline": base, "seed": int(seed),
            "manifests": sorted(m.digest for m in plan.manifests)}))
        attempt = self.ledger.reserve_cert(panel, candidate_sha256=sha, spec_digest=spec_digest)  # may raise Exhausted
        receipt: dict = {"candidate_sha256": sha, "baseline_sha256": base, "panel_id": panel.panel_id,
                         "panel_digest": panel.panel_digest, "spec_digest": spec_digest, "seed": int(seed)}
        verdict, rdigest = "FAIL", None
        try:
            m = ev(b.artifact, EvalSplit.CERT.value, int(seed))
            receipt["value"] = _clean(m.value) if m.ok else None
            met, rev = self._trusted(m, plan)
            if rev is not None:
                rdigest = rev["raw_digest"]
                receipt["reducer"] = {"id": self.reducer.id, "identity": self.reducer.identity(), **rev}
            if not m.ok:
                receipt["error"] = "measurement not ok"
            else:
                gres = evaluate_guards(specs, {"tier_b": [met]})
                receipt["guards"] = guard_receipt(specs, {"tier_b": [met]}, gres)
                verdict = "PASS" if gres.passed else "FAIL"
        except Exception as e:  # noqa: BLE001 - any failure is a FAIL, never a retry; detail stays private
            receipt["error"] = type(e).__name__
        return self.ledger.complete_cert(attempt, verdict=verdict, raw_digest=rdigest, receipt=_clean(receipt))

    def rollback(self) -> str:
        sha = self.promoter.rollback()
        self._refresh_champion()
        self.tsv.append(candidate_sha256=sha, baseline_sha256=sha, octave=self.tier_b_octave, split="rollback",
                        seed=0, metric=self.adapter.metric, verdict=REJECT, reason="rollback to previous champion")
        return sha

    def status(self) -> dict:
        return {"champion": self.promoter.current_sha(), "promotions": self.promoter.stack(),
                "ledger_rows": self.ledger.count(), "verdicts": self.ledger.verdict_counts(),
                "archive_cells": self.archive.coverage(), "archive_best": self.archive.best(),
                "level": self.level, "champion_tier_s": self._champ_s, "timescales": self.sched.timing()}


def receipt_ref(receipt: dict) -> str:
    return hashlib.sha256(json.dumps(receipt, sort_keys=True, default=str).encode()).hexdigest()[:16]
