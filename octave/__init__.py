"""octave: logarithmic multi-timescale AutoKernel optimization engine (stdlib only).

Cut-List gating, ABBA evidence ledgers, fail-closed hard guards, trusted metric reduction, explicit evaluation
splits with budgeted certification, cluster-level evidence with A/A calibration, canary-verified preflight,
niche-protected multi-fidelity screening, MAP-Elites archive and SHA-256 atomic admission, for any target
that implements :class:`TargetAdapter`.
"""
from .adapter import (BuildResult, CommandProposer, CommandTargetAdapter, EvaluationError, InMemoryTargetAdapter,
                      Inspection, Measurement, PerturbProposer, SplitEvaluator, TargetAdapter)
from .admission import AdmissionDecision, AdmissionError, Promoter, TamperError, admit, sha256_bytes, sha256_file
from .archive import Axis, Funnel, FunnelConfig, MapElitesArchive, holdout_seeds
from .cutlist import CutList, CutListError, CutListViolation, CutReport, Rule, Violation, default_cutlist
from .engine import OctaveEngine, StepResult
from .evidence import (AACalibrationResult, CertBudgetExhausted, ClusteredDecision, CertError, CertPanel, CertResult, INCONCLUSIVE, KEEP, REJECT, Decision, DecisionTSV, EvidenceLedger, LedgerConflict, decide,
                       interleaved_run, paired_bootstrap_ci, sign_test_pvalue, aa_calibrate, cluster_bootstrap_ci,
                       cluster_means, decide_clustered, exact_signflip_pvalue, holm_adjust,
                       leave_largest_cluster_out)
from .guards import (ConstraintSpec, GuardError, GuardOutcome, GuardResult, evaluate_guards, guard_receipt,
                     reverify_receipt_guards, specs_sha256)
from .multifidelity import (Elimination, MultiFidelityCandidate, MultiFidelityError, MultiFidelityResult,
                            NicheCoverage, NicheProtectedFunnel, RankInversion, RungDecision, RungObservation,
                            RungSpec, Scored, kendall_tau)
from .preflight import (CanaryCase, PreflightCanaryError, PreflightGate, PreflightGateOutcome, PreflightReport,
                        run_preflight)
from .reducer import (MetricReducer, RawObservation, ReducerError, ReducerSpec, raw_digest, reduce_metrics, sign_fixture,
                      verify_fixture, verify_reducer_fixture)
from .splits import EvalSplit, SplitManifest, SplitPlan, SplitPolicyError, verify_disjoint
from .presets import (PRESETS, certified_constraints, ceiling, constraints_from_config, exact, floor,
                      kernel_constraints, leakage_constraints, mixture_guards, substitution_guards)
from .timing import BatchTimer, BatchTiming, UnresolvedTiming, format_duration
from .timescales import DEFAULT_LADDER, Ladder, Octave, Scheduler, WriteBack, default_ladder
from .items import (FailureBucket, HeadroomAllocator, HeadroomReport, ItemLedger, ItemLedgerError,
                    ItemRecord, PowerDecision, ProposalSpec, classify_failure, paired_mde, records_digest)
from .programs import (CandidateProposal, ParetoSurrogate, ProgramError, ProgramGenome, ProgramProposer,
                       VALID_CACHES, VALID_VERIFIERS, pareto_axes)
from .sequential import DeployedCertError, SequentialDeployedGate, SequentialResult
from .amortize import (AmortizationError, AmortizationReceipt, AmortizationTarget,
                       admit_amortized_adapter, extract_amortization_targets)

__version__ = "0.2.0"
__all__ = [n for n in dir() if not n.startswith("_")]
