"""Tests for Octave-X modules: items, programs, sequential deployed certification, and amortization."""
from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from octave import (
    AmortizationError,
    DeployedCertError,
    FailureBucket,
    HeadroomAllocator,
    INCONCLUSIVE,
    ItemLedger,
    ItemLedgerError,
    ItemRecord,
    KEEP,
    MapElitesArchive,
    ParetoSurrogate,
    ProgramError,
    ProgramGenome,
    ProgramProposer,
    ProposalSpec,
    REJECT,
    SequentialDeployedGate,
    admit_amortized_adapter,
    classify_failure,
    extract_amortization_targets,
    paired_mde,
    pareto_axes,
    sha256_file,
)


def _rec(
    i: int,
    *,
    split: str = "val",
    outcome: float = 0.0,
    finish: str = "stop",
    tokens: int = 500,
    cost: float = 0.004,
    latency: float = 1.2,
    k_samples: int = 1,
    parsed_ok: bool = True,
    oracle: float | None = None,
    fleet_oracle: float | None = None,
    knowledge_bound: bool = False,
    artifact_sha: str = "art_base",
    program_sha: str = "prog_base",
) -> ItemRecord:
    return ItemRecord(
        item_id=f"item_{i:04d}",
        group_id=f"grp_{i // 5:03d}",
        split=split,
        artifact_sha=artifact_sha,
        program_sha=program_sha,
        outcome=outcome,
        finish_reason=finish,
        tokens=tokens,
        cost_usd=cost,
        latency_s=latency,
        k_samples=k_samples,
        parsed_ok=parsed_ok,
        oracle_outcome=oracle,
        fleet_oracle_outcome=fleet_oracle,
        knowledge_bound=knowledge_bound,
    )


class ItemLedgerAndHeadroomTests(unittest.TestCase):
    def test_fail_closed_validation(self):
        with self.assertRaises(ItemLedgerError):
            _rec(0, outcome=float("nan"))
        with self.assertRaises(ItemLedgerError):
            _rec(0, outcome=1.5)
        with self.assertRaises(ItemLedgerError):
            _rec(0, cost=-0.01)
        with self.assertRaises(ItemLedgerError):
            _rec(0, k_samples=0)

    def test_failure_bucketing_precedence(self):
        self.assertEqual(classify_failure(_rec(1, outcome=1.0)), FailureBucket.SOLVED)
        self.assertEqual(classify_failure(_rec(2, outcome=0.0, finish="length")), FailureBucket.TRUNCATED)
        self.assertEqual(classify_failure(_rec(3, outcome=0.0, parsed_ok=False)), FailureBucket.UNCLOSED_UNPARSED)
        self.assertEqual(classify_failure(_rec(4, outcome=0.0, oracle=1.0)), FailureBucket.SELECTION_GAP)
        self.assertEqual(classify_failure(_rec(5, outcome=0.0, fleet_oracle=1.0)), FailureBucket.TRANSFER_GAP)
        self.assertEqual(classify_failure(_rec(6, outcome=0.0, knowledge_bound=True)), FailureBucket.KNOWLEDGE_BOUND)
        self.assertEqual(classify_failure(_rec(7, outcome=0.0)), FailureBucket.FRONTIER)

    def test_append_only_sqlite_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "items.db"
            recs = [_rec(i, outcome=1.0 if i % 2 == 0 else 0.0) for i in range(10)]
            with ItemLedger(db) as led:
                dig = led.append("run_0", recs)
                self.assertEqual(len(dig), 64)
                loaded = led.load_run("run_0")
                self.assertEqual(len(loaded), 10)
                self.assertEqual(led.runs(), ["run_0"])
                # Duplicate run_id/item_id fails closed
                with self.assertRaises(sqlite3.IntegrityError):
                    led.append("run_0", recs)
                # Direct UPDATE / DELETE aborted by triggers
                with self.assertRaises(sqlite3.IntegrityError):
                    led._conn.execute("UPDATE item_outcomes SET outcome=1.0")
                with self.assertRaises(sqlite3.IntegrityError):
                    led._conn.execute("DELETE FROM item_outcomes")

    def test_headroom_power_gate_and_avg_at_k_mde(self):
        mde_k1 = paired_mde(400, k_samples=1)
        mde_k4 = paired_mde(400, k_samples=4)
        self.assertAlmostEqual(mde_k4, mde_k1 / 2.0, places=4)

        recs = (
            [_rec(i, outcome=1.0) for i in range(300)]
            + [_rec(i, outcome=0.0, finish="length") for i in range(300, 380)]       # 20% truncated
            + [_rec(i, outcome=0.0, fleet_oracle=1.0) for i in range(380, 385)]     # 1.25% transfer
            + [_rec(i, outcome=0.0) for i in range(385, 400)]
        )
        alloc = HeadroomAllocator()
        rep = alloc.analyze(recs)
        self.assertEqual(rep.n_items, 400)
        self.assertAlmostEqual(rep.pooled_accuracy, 0.75)

        # Strong truncation fix clears MDE (0.20 * 0.50 = 0.10 >= MDE ~0.046)
        ok_dec = alloc.gate_proposal(ProposalSpec("calm_close", FailureBucket.TRUNCATED, 0.50), rep)
        self.assertTrue(ok_dec.admitted)

        # Tiny 1.25% bucket refused as underpowered (0.0125 * 0.5 = 0.00625 < MDE)
        low_dec = alloc.gate_proposal(ProposalSpec("tiny_nudge", FailureBucket.TRANSFER_GAP, 0.50), rep)
        self.assertFalse(low_dec.admitted)
        self.assertIn("underpowered", low_dec.reason)

        # Empty bucket refused fail-closed
        empty_dec = alloc.gate_proposal(ProposalSpec("empty", FailureBucket.SELECTION_GAP, 0.90), rep)
        self.assertFalse(empty_dec.admitted)
        self.assertIn("zero headroom", empty_dec.reason)


class ProgramGenomeAndProposerTests(unittest.TestCase):
    def test_genome_roundtrip_and_fail_closed(self):
        g = ProgramGenome(
            model_tier="slm_small",
            deploy_precision="q4+fp16_lora",
            adapter_sha="a" * 64,
            budget_policy={"mode": "calm_close", "think_cap": 12000, "answer_cap": 4000},
            k_samples=4,
            verifier="mechanical",
            solver_binding="exact_spec_solver",
            escalation_policy={"mode": "vote_margin", "margin_tau": 0.5, "target_tier": "tier_large"},
            cache_policy="verifier_gated_l1a",
        )
        g2 = ProgramGenome.decode(g.encode())
        self.assertEqual(g, g2)
        self.assertEqual(g.sha256(), g2.sha256())

        with self.assertRaises(ProgramError):
            ProgramGenome(model_tier="slm", verifier="unverified_magic")
        with self.assertRaises(ProgramError):
            ProgramGenome(model_tier="slm", cache_policy="unsafe_consensus")

    def test_proposer_targets_dominant_buckets_and_feeds_pareto_archive(self):
        base = ProgramGenome(model_tier="slm_small", deploy_precision="q4")
        recs = (
            [_rec(i, outcome=1.0) for i in range(120)]
            + [_rec(i, outcome=0.0, finish="length") for i in range(120, 180)]      # 24% truncated
            + [_rec(i, outcome=0.0, oracle=1.0) for i in range(180, 220)]           # 16% selection
            + [_rec(i, outcome=0.0, fleet_oracle=1.0) for i in range(220, 250)]     # 12% transfer
        )
        alloc = HeadroomAllocator()
        rep = alloc.analyze(recs)
        surrogate = ParetoSurrogate(cost_weight=20.0)
        surrogate.observe(base, rep.pooled_accuracy, 0.004)
        proposer = ProgramProposer(allocator=alloc, surrogate=surrogate, adapter_candidates=("b" * 64,))
        proposer.update_diagnostics(rep, base)

        cands = proposer.enumerate_interventions(base, rep)
        self.assertGreaterEqual(len(cands), 4)
        names = {c.spec.name for c in cands}
        self.assertIn("add_calm_close", names)
        self.assertIn("mechanical_verifier_k", names)
        self.assertIn("vote_margin_escalation", names)

        # Proposer returns canonical ProgramGenome bytes and avoids repeats
        b1 = proposer(base.encode(), 0, None)
        b2 = proposer(base.encode(), 1, None)
        self.assertIsNotNone(b1)
        self.assertIsNotNone(b2)
        self.assertNotEqual(b1, b2)

        # Pareto MAP-Elites archive works with pareto_axes()
        arch = MapElitesArchive(pareto_axes())
        st = arch.insert(ProgramGenome.decode(b1).sha256(), 0.72, {"cost_per_correct": 0.002, "p95_latency_s": 2.5, "deploy_target": "local_q4"})
        self.assertEqual(st, "elite")


class SequentialDeployedCertAndAmortizationTests(unittest.TestCase):
    def test_proxy_precision_refused_fail_closed(self):
        gate = SequentialDeployedGate(required_deploy_precision="q4+fp16_lora", min_items=20)
        base = [_rec(i, outcome=0.0) for i in range(30)]
        cand = [_rec(i, outcome=1.0) for i in range(30)]
        with self.assertRaises(DeployedCertError):
            gate.evaluate(base, cand, candidate_deploy_precision="bf16")

    def test_sequential_accuracy_keep_and_pareto_cost_keep(self):
        gate = SequentialDeployedGate(
            required_deploy_precision="q4",
            min_items=40,
            min_acc_gain=0.0,
            max_acc_loss_for_cost_win=0.01,
            min_cost_reduction=0.25,
        )
        # Case 1: clear accuracy lift -> KEEP (both bootstrap and e-process fire)
        base = [_rec(i, outcome=1.0 if i < 60 else 0.0, cost=0.005) for i in range(100)]
        better = [_rec(i, outcome=1.0 if i < 82 else 0.0, cost=0.005) for i in range(100)]
        res = gate.evaluate(base, better, candidate_deploy_precision="q4")
        self.assertEqual(res.verdict, KEEP)
        self.assertGreater(res.e_value, 20.0)

        # Case 2: identical accuracy at -50% cost/correct -> KEEP via Pareto rule
        cheaper = [_rec(i, outcome=1.0 if i < 60 else 0.0, cost=0.0025) for i in range(100)]
        res2 = gate.evaluate(base, cheaper, candidate_deploy_precision="q4", mode="accuracy_or_pareto")
        self.assertEqual(res2.verdict, KEEP)
        self.assertAlmostEqual(res2.cost_reduction_frac, 0.50, places=3)

        # Case 3: regression -> REJECT
        worse = [_rec(i, outcome=1.0 if i < 40 else 0.0, cost=0.001) for i in range(100)]
        res3 = gate.evaluate(base, worse, candidate_deploy_precision="q4")
        self.assertEqual(res3.verdict, REJECT)

        # Case 4: under min_items -> INCONCLUSIVE
        res4 = gate.evaluate(base[:10], better[:10], candidate_deploy_precision="q4")
        self.assertEqual(res4.verdict, INCONCLUSIVE)

    def test_amortization_ratchet_train_only_and_sha_verified(self):
        # Train extraction refuses non-train splits (anti-leakage!)
        val_base = [_rec(i, split="val", outcome=0.0) for i in range(10)]
        val_prog = [_rec(i, split="val", outcome=1.0, program_sha="prog_esc") for i in range(10)]
        with self.assertRaises(AmortizationError):
            extract_amortization_targets(val_base, val_prog)

        tr_base = [_rec(i, split="train", outcome=0.0, fleet_oracle=1.0) for i in range(10)]
        tr_prog = [_rec(i, split="train", outcome=1.0 if i < 6 else 0.0, program_sha="prog_esc") for i in range(10)]
        targets = extract_amortization_targets(tr_base, tr_prog)
        self.assertEqual(len(targets), 6)
        self.assertTrue(all(t.base_bucket == FailureBucket.TRANSFER_GAP.value for t in targets))

        with tempfile.TemporaryDirectory() as d:
            adapter = Path(d) / "overlay_fp16.bin"
            adapter.write_bytes(b"unmerged-fp16-lora-weights-v1")
            sha = sha256_file(adapter)
            champ_genome = ProgramGenome(
                model_tier="slm_small",
                deploy_precision="q4",
                k_samples=8,
                escalation_policy={"mode": "vote_margin", "margin_tau": 0.5, "target_tier": "tier_large"},
            )
            champ_val = [_rec(i, split="val", outcome=1.0 if i < 80 else 0.0, cost=0.010) for i in range(100)]
            amort_val = [_rec(i, split="val", outcome=1.0 if i < 80 else 0.0, cost=0.004, artifact_sha=sha) for i in range(100)]

            # Bad SHA fails closed
            with self.assertRaises(AmortizationError):
                admit_amortized_adapter(
                    adapter,
                    expected_adapter_sha256="0" * 64,
                    base_genome=champ_genome,
                    champion_program_records=champ_val,
                    amortized_records=amort_val,
                )

            # Train split records refused for admission
            amort_train = [_rec(i, split="train", outcome=1.0 if i < 80 else 0.0, cost=0.004) for i in range(100)]
            with self.assertRaises(AmortizationError):
                admit_amortized_adapter(
                    adapter,
                    expected_adapter_sha256=sha,
                    base_genome=champ_genome,
                    champion_program_records=champ_val,
                    amortized_records=amort_train,
                )

            # Valid held-out Pareto win -> admitted + ratchets ProgramGenome to q4+fp16_lora!
            receipt = admit_amortized_adapter(
                adapter,
                expected_adapter_sha256=sha,
                base_genome=champ_genome,
                champion_program_records=champ_val,
                amortized_records=amort_val,
            )
            self.assertTrue(receipt.admitted)
            self.assertEqual(receipt.ratcheted_program.adapter_sha, sha)
            self.assertEqual(receipt.ratcheted_program.deploy_precision, "q4+fp16_lora")
            self.assertEqual(receipt.write_back.kind, "amortized_adapter_ratchet")

    def test_amortization_rejects_duplicate_training_items(self):
        base = _rec(0, split="train")
        program = _rec(0, split="train", outcome=1.0)
        for inputs in (
            ([_rec(0, split="val"), base], [program]),
            ([base], [_rec(0, split="val"), program]),
            ([base, base], [program]),
            ([base], [program, program]),
        ):
            with self.subTest(inputs=inputs), self.assertRaises(AmortizationError):
                extract_amortization_targets(*inputs)

    def test_amortization_requires_matched_held_out_cost_win(self):
        with tempfile.TemporaryDirectory() as d:
            adapter = Path(d) / "overlay.bin"
            adapter.write_bytes(b"overlay")
            sha = sha256_file(adapter)
            genome = ProgramGenome(model_tier="small", deploy_precision="q4")
            base = [_rec(i, outcome=float(i < 20), cost=1.0) for i in range(40)]
            cheaper = [_rec(i, outcome=float(i < 20), cost=0.5, artifact_sha=sha) for i in range(40)]
            costly = [_rec(i, outcome=1.0, cost=4.0, artifact_sha=sha) for i in range(40)]
            equal_cost = [_rec(i, outcome=1.0, cost=2.0, artifact_sha=sha) for i in range(40)]
            cases = {
                "higher cost per correct": (base, costly),
                "no cost reduction": (base, equal_cost),
                "training champion": ([_rec(i, split="train", outcome=float(i < 20), cost=1.0)
                                       for i in range(40)], cheaper),
                "different held-out split": ([_rec(i, split="cert", outcome=float(i < 20), cost=1.0)
                                             for i in range(40)], cheaper),
                "unknown split": (base, [_rec(i, split="unknown", outcome=float(i < 20), cost=0.5,
                                              artifact_sha=sha) for i in range(40)]),
            }
            for label, (champion, candidate) in cases.items():
                with self.subTest(label=label), self.assertRaises(AmortizationError):
                    admit_amortized_adapter(
                        adapter, expected_adapter_sha256=sha, base_genome=genome,
                        champion_program_records=champion, amortized_records=candidate,
                        min_cost_reduction=0.0,
                    )
            winner = admit_amortized_adapter(
                adapter, expected_adapter_sha256=sha, base_genome=genome,
                champion_program_records=base, amortized_records=cheaper,
            )
            self.assertTrue(winner.admitted)
            self.assertEqual(winner.cert.cost_reduction_frac, 0.5)


if __name__ == "__main__":
    unittest.main()
