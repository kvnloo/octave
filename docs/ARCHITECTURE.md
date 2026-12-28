# octave architecture

## Idea

The cost of a screen or a paired comparison depends on the counter, runtime, target and input. octave puts them on one **log-spaced ladder** so each loop
runs at its natural cadence, spends a bounded budget, escalates upward when it stalls, and hands verified
results back downward.

## 1. Timescales (`timescales.py`)

`Ladder` is an ordered, non-overlapping set of `Octave(name, index, min_s, max_s, period_s, budget_s,
stall_after)`. `O0_NANO, O1_MICRO, O2_MESO, O3_MACRO, O4_META` are stable role IDs, **not** units or
claims about hardware. `Scheduler()` and `OctaveEngine()` fit bands locally; pass `ladder=DEFAULT_LADDER`
to pin the legacy policy, or `Ladder.logarithmic(n, start_s, ratio)` for custom bands. An explicit
seconds `clock=` also pins policy. For adaptive timing on another counter, supply `Scheduler(timer=
BatchTimer(counter, tick_s=seconds_per_unit))`. Counter values must be monotonic integers.

1. Sample 4,096 consecutive deltas (default `perf_counter_ns`). The minimum positive step and median read
   spacing are empirical, not physical resolution. Use **100 times the larger** as a minimum observation
   window, a signal heuristic, not a precision guarantee. A failed initial probe leaves policy in place
   with mode `unresolved`, not a measured result.
2. O0 starts at that window. A cold higher role uses its policy period until it has evidence. During
   ordinary steps the engine observes successful Tier-S evaluations (including checks/build) and completed
   Tier-B paired runs (including analysis), not individual operations. A shared role fits S only. No added
   target calls, hidden certification reads or new admission criteria. For other roles call
   `sched.observe(name, elapsed_s)` on **complete** cycles. A higher role without samples is not evidence
   that a slower meta loop ran.
3. Fit the rolling median of five durations, each at least the window, with the middle three spanning at
   most 20% of the median. Hold the last stable fit on noise. Preserve order: bring cold faster neighbours
   down if needed, then space effective periods by at least a factor of two, with geometric boundaries.
   This constrains scheduling, not the measured values. Never enlarge budget ceilings to match a period.
4. `sched.timing()` or `engine.status()["timescales"]` separates clock, recent and fitted samples,
   medians, sources and effective periods. Fits are instance-local; a fresh process starts cold. `due()`
   uses the fitted periods. `run()` remains caller-paced and passes the current band to the proposer;
   neither sleeps nor adjusts external job timers.

For a repeatable inner loop, warm up and check correctness separately, then use a **bounded** probe:

```python
from octave import Scheduler

sched = Scheduler()
# run_batch(n) does exactly n operations; pass sync=completion_fence for asynchronous work.
result = sched.measure("O0_NANO", run_batch, max_ops=65536)
print(result.to_dict(), sched.timing())
```

This explicit probe spends the caller's experimental budget (not an implicit scheduler charge). It tries
five runs per size, doubling from `start_ops=1` to `max_ops` **per call**. A fence runs before timing and
again inside the interval at completion. Short or noisy batches at the cap raise `UnresolvedTiming`;
do not rank them. Use `BatchTimer.measure` directly for diagnostics without fitting a scheduler.
`batch_s` is measured; `per_op_s` for a batch is **amortized throughput** including overhead. Even if
it formats as ps or fs, it is not a directly timed event, an instruction latency or a scheduling period.
Never repeat stateful operations or held-out evaluations just to calibrate.

`Scheduler`:

- **Cadence:** `due()` returns octaves whose period elapsed, slowest first.
- **Budget:** `charge(octave, seconds)` returns False and logs `over_budget` when a cycle overspends.
- **Escalation (up):** `record(octave, win)` counts consecutive misses; at `stall_after` it returns the next
  slower octave and logs an `escalate` event. A win resets the counter. The top octave cannot escalate.
- **Write-back (down):** `write_back(src, dst, sha, kind, evidence_ref)` registers a contract that a verified
  slow-octave artifact becomes a fast-octave input (a new baseline, a tuned constant, a new cut rule).
  `dst` must be strictly faster than `src`; `ack` closes it.

The engine uses it as follows: the search octave starts at the Tier-S octave, a stall escalates it (the
proposer widens its search with the octave index), a promotion resets it and writes the new champion back
down to the Tier-S octave.

## 2. Cut-list (`cutlist.py`)

A pre-compile gate. A `Rule` is `(id, kind, pattern, reason, evidence)` with kind `regex | token | flag |
policy`. A rule without a reason or evidence citation cannot be constructed. Invalid regexes fail at
definition time. At check time a rule that raises counts as a violation (a broken rule never becomes a
pass). Rules load from JSON or a Markdown table. Presets:

- `introspection_rules()`: bans reading harness env vars, ledger/holdout state, tampering with timers or the
  loader, and branching on benchmark/seed identity.
- `bitexact_rules()`: bans fast-math, per-function optimize attributes and similar for bit-exact targets.
- `cpu_metric_rules()`: bans offloading tricks for CPU-time metrics.

The engine runs the cut-list before any build or benchmark, and the resulting `CutReport` is required again
at admission.

## 3. Evidence (`evidence.py`)

- **Interleaving:** `ABBA` cancels linear drift, `ABAB` cancels periodic drift. Each block uses one seed for
  all its slots (common random numbers), so per-block paired differences cancel shared noise.
- **Statistics:** percentile paired-bootstrap CI (two-sided, 95% at alpha 0.05), exact paired sign test,
  Monte-Carlo sign-flip permutation test.
- **Gate (`decide`)**: KEEP only if the CI lower bound clears `min_effect` AND the sign test p < alpha AND
  there are at least `min_pairs` pairs. REJECT if the CI upper bound is at or below `min_effect`. Everything
  else, including empty or non-finite data, is INCONCLUSIVE.
- **Records:** `DecisionTSV` is an append-only, fsynced human log. `EvidenceLedger` is SQLite in WAL mode
  with `(candidate_sha256, baseline_sha256, octave, split, seed, metric, ci_low, ci_high, verdict,
  receipt_json)`; UPDATE and DELETE abort via triggers, the key is UNIQUE, re-recording an identical receipt
  is idempotent and a differing one raises `LedgerConflict`.

## 4. Admission (`admission.py`)

`admit(artifact, evidence=, cutlist_report=, expected_sha256=)` returns an `AdmissionDecision` only if:
the file exists; its SHA-256 equals `expected_sha256`; the cut-list report passed; the evidence verdict is
exactly `KEEP`; the evidence names this same hash and a baseline hash. Otherwise it raises.

`Promoter` keeps content-addressed `releases/<sha>/`, a `manifest.json`, an append-only `history.jsonl` and
a `current` symlink. `promote` re-hashes at swap time (closes the admit-to-promote race), copies into a
staging dir, renames into place, then replaces the symlink with `os.replace` (atomic), all under an
`fcntl` lock. `rollback` replays the history stack, re-verifies the target bytes, and swaps back.
`verify_current` / `verify_release` detect on-disk tampering; the engine reads its baseline through
`verify_release`, so a modified champion is never benchmarked against.

## 5. Archive and funnel (`archive.py`)

`MapElitesArchive` keeps one elite per behavior cell (axes are numeric-bucketed or categorical) plus a few
near-miss rivals within `rival_margin`. Insert returns `elite | replaced | rival | dominated`. Fitness is
always higher-is-better; the funnel converts a lower-is-better metric by negation.

`Funnel` is Tier-S then Tier-B. Tier-S is a cheap deterministic screen (`screen_gain` margin). Tier-B runs
the interleaved holdout on seeds from `holdout_seeds(master, n, exclude=tuning_seeds)`: hash-derived,
deterministic, and provably disjoint from the seeds used while tuning. Every Tier-B test gets its own seeds
(`test=`, the engine passes the number of tier_b ledger rows): with one fixed set, a proposer that keeps
building on near misses learns the luck of that set and "confirms" gains that do not exist.

`FunnelConfig(rule="fixed")` runs `n_blocks` blocks and calls `decide`. `rule="sequential"` runs one fresh pair at
a time until `decide_sequential` has an answer. It may look after every pair without inflating false KEEPs, and
all candidates of a campaign share one error budget (`alpha * (promotions + 1) / budget`, e-LOND). It refuses to
start a test once `budget` tests are spent.

## 6. Adapters (`adapter.py`)

`TargetAdapter`: `inspect_source`, `build`, `eval_tier_s`, `eval_tier_b`, `descriptor`, plus `name`,
`metric`, `lower_is_better`, `axes`. octave exchanges only `bytes` and numbers with it. An adapter may also
implement `eval_split(artifact, split, seed)` (`SplitEvaluator`) to serve certification panels, and
`Measurement.raw` to feed a trusted reducer (see section 9).

- `CommandTargetAdapter`: argv commands with `{src} {out} {artifact} {seed}` placeholders, no shell,
  timeouts, JSON object on the last stdout line. Non-zero exit, timeout, bad JSON, `ok:false` or a
  non-finite value all become a failed `Measurement`.
- `InMemoryTargetAdapter`: deterministic synthetic target with shared and per-artifact seeded noise and
  optional drift, for tests and simulation.

## 7. Engine (`engine.py`)

`OctaveEngine.step(source)`:

1. cut-list on source and flags (REJECT logged, nothing built);
2. build (failure logged);
3. duplicate check against the ledger;
4. Tier-S guards, then the Tier-S screen against the champion (REJECT logged);
5. Tier-B interleaved holdout against the hash-verified champion (any evaluation error is REJECT);
6. on KEEP: archive insert, `admit`, `Promoter.promote`, write-back, ledger row;
7. scheduler bookkeeping (win resets the search octave, a miss may escalate it).

Every stage that decides something writes a ledger row and a TSV line. The engine resumes from disk.

## 8. Hard guards (`guards.py`, `presets.py`)

A single scalar cannot protect side constraints, so a candidate may also be judged on named
constraints. A `ConstraintSpec` is `metric op bound` on a split (`tier_s` or `tier_b`), aggregated
by `worst` or `mean`, with an optional tolerance. Adapters report side metrics in
`Measurement.metrics` (command adapters: a numeric `metrics` object in the JSON line).
On Tier-B the engine adds `<metric>_vs_champion`, the ratio to the champion's run on the same seed, so a noisy
clock can be bounded without a fixed number that machine load would break.

* **Fail closed.** A missing, NaN, infinite, boolean or non-numeric observation fails the guard.
  An empty spec set passes; a declared guard never passes without evidence.
* **Any hard guard blocks.** The engine checks Tier-S guards before the screen and Tier-B guards
  after the statistical verdict. A primary-metric KEEP that breaks a guard becomes a REJECT at stage
  `guard`; the receipt keeps `stat_verdict` for audit.
* **Anti-Goodhart.** Guards read Tier-B holdout seeds disjoint from tuning seeds. The proposer is
  shown only the names of failed Tier-S guards and nothing but "guard violated" for the holdout;
  observed values, margins and holdout guard names go to the ledger.
* **Re-verified at admission.** The receipt freezes the spec digest and the observations.
  `admit(..., guards=specs)` re-judges them under the caller's own specs and never trusts the
  receipt's own `passed` flag.
* **Presets.** `kernel_constraints` (latency p99, memory, greedy mismatches), `leakage_constraints`,
  `certified_constraints`, `mixture_guards`, `substitution_guards`, or `constraints_from_config` for `"constraints"` in `octave.json`.

`EvidenceLedger` and `OctaveEngine` are context managers; `close()` is idempotent and rolls back an open transaction and checkpoints the WAL (PASSIVE); use after close raises `RuntimeError`.

## 9. Trusted reduction, evaluation splits and certification (`reducer.py`, `splits.py`, `evidence.py`)

Three additions close the gaps a self-reporting target could exploit. All are optional and fail closed.

**Trusted reducer.** A target that reports its own summary metrics can forge them. With a host-owned
`ReducerSpec(id, keys, fn, value_key)` the engine ignores `Measurement.metrics` and derives every guard
metric from `Measurement.raw`, a tuple of `RawObservation(item_id, group_id, values)`.
`reduce_metrics` sorts by `item_id`, runs the pure reducer and requires output keys to equal `keys` exactly;
an exception, missing or extra key, non-finite or boolean value, duplicate or empty observation list is a
failed evaluation, never a fallback to the adapter's numbers. Floats are compared for exact equality
(`-0.0` is normalized to `0.0`; integers beyond 2^53 are refused). The reducer id is a stable, versioned,
host-chosen name; bump it when `fn` changes. The receipt stores a `reducer` block (id, identity digest, and per
tier the raw rows, `raw_digest` and reduced metrics). `admit(..., reducer=spec)` recomputes every reduction and
requires the guard observations to equal it, so a changed summary (even by one ulp), a stripped block or a
substituted reducer is refused. A digest shows consistency, not provenance: a target that fabricates raw rows
needs trusted collection or independent verification on top.

**Evaluation splits.** `EvalSplit` is `train | val | cert | sealed`, a dataset axis independent of the
`tier_s`/`tier_b` evaluation tiers that guards use. `SplitManifest(split, item_ids, group_ids)` lists
`(item, group)` pairs and has a SHA-256 `digest` over the sorted pairs. `verify_disjoint` fails closed on a
duplicate or missing split and on any shared item id or shared source group between splits (a group overlap
leaks even when item ids differ). `SplitPlan(tier, split, manifests)` is validated at construction. The engine
refuses `start`, `step` and `run` on `cert` and `sealed`; receipts record `eval_split` and `manifest_digest`,
and `admit(..., plan=plan)` requires them to match and refuses a non-optimizable split. With a plan and a
reducer, each evaluation's raw rows must cover the split's manifest exactly.

**Certification ledger.** A hidden panel is meant to be looked at once. `OctaveEngine.certify(source, panel,
plan, seed=)` does every policy check and the build first, then `EvidenceLedger.reserve_cert` registers the
panel (id, digest and attempt cap are pinned forever) and commits one attempt inside `BEGIN IMMEDIATE`. Only
then does the adapter's optional `eval_split` run. When the budget (`max_cert_attempts`, default 1, shared by
all candidates) is spent, `CertBudgetExhausted` is raised before the target is invoked. A crash after
reservation consumes the attempt. Completion is a separate append-only row (`cert_completions`); nothing is
updated or deleted (triggers abort both). The caller gets a `CertResult(verdict, attempts_remaining)` and
nothing else; margins, guard names, raw digests and errors stay in the restricted ledger and must not feed
the proposer. The tables `cert_panels`, `cert_attempts` and `cert_completions` are created with additive
`IF NOT EXISTS` DDL, so a ledger written before this feature opens unchanged and its `evidence` rows are
untouched; a table with an unexpected shape is refused.

## 10. Niche-protected multi-fidelity screening (`multifidelity.py`)

A single cheap screen, or plain successive halving that keeps the global top-k at every rung, assumes the
cheap rung ranks candidates like the expensive one. It often does not (proxy-rank inversion): a family with a
stronger inductive bias can start slow and win at full budget. Worse, when fast starters from one or two
families fill every global slot, a whole family is cut at rung 0 and never measured again (niche extinction).
Ranking measurements tie this to real runs: a slow-starting variant ranked 5th of 6 after a short screen
and 1st at fifteen times the budget, and a global top-3 rung dropped it a second time.

`NicheProtectedFunnel(cutlist, rungs, lower_is_better=, niche=, inspect=)` runs candidates through
`RungSpec(name, budget, keep_fraction | top_k, min_per_niche=1, sanity_ratio=2.0, progress_weight=0.0)`
rungs with strictly increasing budgets:

1. the cut-list runs once per candidate before rung 0, so a violation costs no build or evaluation
   (`cutlist=None` means the default cut-list, never an empty one; an inspector that raises is a violation);
2. `select_survivors` (pure and deterministic, ties broken by id) refuses, with a machine-readable reason,
   failed (`not_ok`), non-finite, bad-checkpoint, cut-list, niche-less, wrong-rung, undeclared and
   catastrophically blown-up (`sanity_blowup`: worse than `sanity_ratio` times the rung median, or the
   baseline when one is measured) candidates; slow starters inside the band are untouched;
3. feasible candidates are grouped by niche (descriptor keys, `Axis` buckets as in the MAP-Elites archive,
   or a callable), the best `min_per_niche` of every niche survive, and the remaining
   `max(0, quota - protected)` slots go to the best scores globally. `min_per_niche=0` is plain successive
   halving. `progress_weight` adds the in-rung improvement between the first and last
   `checkpoint/<budget>` metric to the score, in metric units;
4. each `RungDecision` lists protected, global and `rescued` survivors (kept only because of protection),
   eliminations with reasons, per-niche coverage and extinct niches, all scores, and `RankInversion`
   diagnostics: Kendall's tau-b (`kendall_tau`, exact, tie-corrected) and the inverted pairs between the
   previous rung and this one.

`run(candidates, eval_fn, baseline=)` calls `eval_fn(source, rung) -> Measurement`; an exception or a
non-`Measurement` return is a failed observation. An unusable baseline raises instead of silently disabling
the sanity check. The survivors of the last rung are finalists, best first. They are not certified: send them
through `OctaveEngine.step` (Tier-B and admission). `NicheProtectedFunnel.for_engine(engine, rungs)` reuses
the engine's cut-list, direction, inspector and archive axes.

## 11. Clustered evidence, A/A calibration, signed fixtures and preflight (`evidence.py`, `reducer.py`, `preflight.py`)

**Clusters are the unit of evidence.** Items from one source group are correlated, so 64 rows from 4 groups are
about 4 observations. `decide_clustered(pairs)` takes `(group_id, gain)` pairs, collapses each group to its mean
(equal weight, whatever its item count) and decides on those. `KEEP` needs `n_clusters >= min_clusters`, a
cluster-bootstrap `ci_low > min_effect` and a Holm-adjusted one-sided sign-flip `p < p_alpha`; `REJECT` needs
enough clusters and `ci_high <= min_effect`; everything else, including unusable data, is `INCONCLUSIVE`.
Pieces are public: `cluster_means`, `cluster_bootstrap_ci` (SplitMix64 + Lemire multiply-shift, type-7
quantiles, so `q(-x, p) == -q(x, 1-p)`), `exact_signflip_pvalue` (Gray-code walk over all 2^S patterns when
`S <= exact_max`, else `(hits + 1) / (n_mc + 1)` on a seeded stream), `holm_adjust` (`m = max(family_size, len)`,
so untested family members count as `p = 1`) and `leave_largest_cluster_out` (drops the biggest cluster, reports
the re-estimate and the leave-one-out range; audit only, never upgrades a verdict).

**A/A calibration.** `aa_calibrate(pairs_a, pairs_b=None, min_effect=...)` runs the measurement against itself:
`|mean difference|` and the CI half-width must each stay under `max_noise_ratio * min_effect`, and
`decide_clustered` must not emit `KEEP` on the null. With `reference_pairs` (A/A differences from a larger pool)
it also reports `mde_half_width`, the sampling half-width of an S-cluster mean, and fails when S clusters cannot
resolve `min_effect`, so an underpowered evaluation is caught before it is paid for.

**Signed replay fixtures.** `sign_fixture` is SHA-256 over the canonical JSON of every key but `signature`;
`verify_reducer_fixture(reducer, fixture, rtol=, atol=)` replays `{reducer_id, reducer_identity, raw, expected,
signature}` and raises `ReducerError` on a bad signature, a different reducer id or identity, invalid raw rows,
a key mismatch or any metric off by more than `atol + rtol * |expected|`. Like `raw_digest` it shows
consistency, not authorship.

**Canary-verified preflight.** `PreflightGate(name, check, canaries, budget_s)` must carry at least one canary
that has to pass and one that has to fail. `run_preflight` runs all canaries before the real check; a canary
that disagrees, raises, returns a non-bool or overruns marks the verifier broken (`canary_ok=False`,
`passed=False`) and the target check is not run. A constant-pass check dies on its negative canary. Budgets are
measured after each call returns (stdlib cannot preempt a stuck call); gates left unrun when the total budget is
spent fail.

## 12. Octave-X: per-item headroom, program search, deployed sequential certification and amortization (`items.py`, `programs.py`, `sequential.py`, `amortize.py`)

Four additive modules extend octave from local parameter hill-climbing into a ceiling-breaking optimization ratchet (`search -> certify -> amortize -> ratchet`) while keeping the core ABBA ledger, cut-list and SHA-256 admission untouched:

1. **Per-item failure-bucket ledger and headroom allocator (`items.py`).** `ItemRecord` records per-item outcomes (`[0, 1]` or `avg@k`), finish reason, token/cost/latency metrics, parse status and optional oracle/fleet indicators. `ItemLedger` persists rows in an append-only SQLite WAL table (`UPDATE`/`DELETE` abort triggers). `classify_failure` sorts every miss into a mutually exclusive bucket (`truncated | unclosed_unparsed | selection_gap | transfer_gap | knowledge_bound | frontier`). `HeadroomAllocator` computes the paired minimum detectable effect `paired_mde(n, k_samples=)` over pooled items (never distorted macro averages) and fail-closed refuses any `ProposalSpec` whose target bucket is empty or whose predicted lift sits below MDE.
2. **Typed inference-program genome and surrogate proposer (`programs.py`).** `ProgramGenome` represents an entire deployed computational architecture (`model_tier`, `deploy_precision`, unmerged `adapter_sha`, `budget_policy`, `k_samples`, `verifier`, `solver_binding`, `escalation_policy`, `cache_policy`) as canonical SHA-256-addressed JSON. `ProgramProposer` enumerates non-local structural interventions aimed at the largest actionable failure buckets, gates them through `HeadroomAllocator`, and ranks survivors with a pure-stdlib Ridge `ParetoSurrogate` (`expected (acc - lam * cost) / eval_cost`). `pareto_axes()` configures `MapElitesArchive` over `(cost_per_correct, p95_latency_s, deploy_target)`.
3. **Deployed-artifact sequential certification (`sequential.py`).** `SequentialDeployedGate` refuses proxy-precision artifacts (requiring `candidate_deploy_precision == required_deploy_precision`), verifies exact item-set coverage, and decides `KEEP | REJECT | INCONCLUSIVE` using pooled paired bootstrap CIs, exact sign tests, an anytime-valid exponential e-process (Ville's inequality over bounded paired diffs), and deployed cost-per-correct Pareto dominance.
4. **Amortization ratchet (`amortize.py`).** `extract_amortization_targets` harvests strictly `train`-split items solved by a certified multi-stage program where the base model failed (failing closed on any `val`/`cert`/`sealed` record). `admit_amortized_adapter` SHA-256 verifies a candidate unmerged overlay adapter and certifies on held-out deployed items that it reduces deployed cost-per-correct at non-inferior accuracy, emitting a downward `WriteBack` contract so the ratcheted base starts the next search cycle faster and stronger.

## Plugging in real targets

| Target | Adapter shape |
|---|---|
| Compiled or GPU/Metal kernels | `CommandTargetAdapter`: build command compiles the source variant, Tier-S checks bit-exactness and a short timing, Tier-B runs the full seeded benchmark. Use `bitexact_rules()` plus `introspection_rules()`; axes such as tile size and vector width. |
| Adapter / cache overlays | Source is the overlay or policy recipe, build packs it, Tier-S is a small replay for hit-rate, latency and leakage guards, Tier-B is the seeded workload replay. Ladder: O1 recipe tweak, O2 certify, O3 re-baseline per model, O4 redesign the format. |
| Combinatorial / scientific solvers | Keep domain solvers in their own repo. Write a thin adapter that shells out to existing build and bench scripts, and import octave for the gate, ledger and promotion. Existing cut-lists, MAP-Elites and admission policies become octave configuration. |

## Non-goals

No distributed scheduler, no GPU or fleet management, no model training, no network access. Those belong to
the target repos.

## 13. Goals (`goal.py`, `counters.py`)

`octave goal` puts a rubric in front of the engine so that a person decides once, in plain words.

1. **`new`** maps a sentence to `goal.json` with a fixed word table, no model: what to climb, what must not get
   worse, at most five questions. What it cannot measure stays `null` and becomes a question, never a guess.
2. **`check`** puts the rubric on trial and writes `check.json`. It refuses when: the start against itself moves so
   much that a gain of `climb.least` could not be proven within `max_pairs`; a rule does not catch the known-bad
   example that names it in `fails`; a known-good example is refused; undoing a known slowdown does not measure as
   a win; or the room left (`limit.value`, or the share of the biggest entry in `parts`) is below `climb.least`.
3. **`agree`** writes one hash over the goal, the start, every example, every `judge_files` entry and the measured
   bounds. `vs_start` limits were frozen to numbers by `check`, so many small losses cannot add up.
4. **`run`** (or `try`, one candidate at a time) re-verifies that hash before every candidate. `knobs` are swept
   exhaustively, one change at a time; otherwise `commands.propose` is called with `{champion} {notes} {out}
   {idea}`. It stops on: tries, hours, `dry` tries without a win, two breakdowns in a row, or a finished sweep.
5. **`report`** compares best and start on seeds neither `check` nor `run` used, and re-tests every rule. It is the
   only number to quote; gains of single steps are never multiplied together.

The seeds of `run` and `report` come from the trial's own hash. A rubric is often repaired and tried again, and inputs
that found the hole, or already judged an earlier version of the same candidate, are no longer unseen.

`parts` maps each part of the job to its time per occurrence, which names its timescale and the limit that rules
there (instructions, memory, kernel, frame, press, wait), and to its share of the cost.

**`next`** ranks what to climb at all. It reads a file of goals and the waits under them, and orders them by
(now - could be) x times a day x how much the goal matters: Amdahl on a person's day instead of a program. Every
number needs a `proof` of where it came from, and a wait without one is listed as unmeasured, never ranked. Keep that
file outside this repo: it describes a person.

**Counts steer, the clock confirms.** `counters` reads instructions, cycles, processor time, energy and peak memory from the kernel.
Instructions repeat to well under 1% on a loaded machine where wall time moves 5-30%, but they do not see cache
misses, bandwidth, parallelism or waiting. So a speed goal climbs on instructions and always carries a wall-time
rule measured side by side.

**Writing a judge you can trust.** `check` tells you that a ruler is bad, not why. What the first real target (a web
canvas) taught:

- *Fix the work, not the time.* Never "for N seconds". On a busy computer a browser merged two moves into one drawn
  frame, so a run looked 4% cheaper. An empty frame between moves ended that.
- *Then let noise point one way.* Once nothing can be skipped, other programs can only add work. Look again until the two
  cheapest looks agree within 1%, and keep the lower. Before the first step this would pick exactly the runs that
  skipped work, so the order matters.
- *Measure the first look.* A second pass in the same process was up to 35% cheaper, because letters were already drawn
  at that size, and it flipped between two states. Start a fresh process for every look.
- *Test the ruler on several inputs, while the computer is busy.* Two hand-picked boards looked steady when the six in
  the trial were not. `against_itself` in `check.json` holds every pair, and the refusal names the worst seed. Here the
  spread fell from 1.4-2.4% to 0.2%.
- *Ask someone else to cheat.* A reviewer who had not built the judge found that drawing only every second move would
  pass: 43% less work, every picture identical. The judge now checks that each move is on screen in the very next frame,
  and that version is one of its known-bad examples.
- *Count the way in.* Reading the "opening" cost before the data arrives lets a candidate do its work while people wait
  for the data. Read it when the thing is ready to use.
- *Send what people really send.* The judge scrolled in even steps only, so the board always came to rest on a whole dot.
  A change won 45% on twelve unseen boards. Real trackpads send odd steps too, and with those the same change won 1% to
  14%: a layer that lands between two dots is drawn again. Unseen inputs do not help when they all share the mistake.
  List how real use varies (here: size of a step, finger or trackpad, how sharp the screen is) and let the seed draw
  each. A pretended sharp screen redrew at other moments than a real one, so the browser itself is started that way.
- *Compare an input with the start on that same input.* `vs_start` is a fraction of the start's average. Once the seed drew
  sharper screens, the untouched app needed 533 MB on one board and 719 MB on another, and broke its own +15% limit;
  `check` said so. When inputs differ this much, let the judge run the start on the same input and report the ratio.
- *Do not photograph a coin flip.* Now and then a whole row of text falls right between two dots. The untouched app, moved
  by 1/5000 of a dot, then differs from itself in exactly the dots a candidate was refused for. The proof is the start
  alone; the repair is to accept any drawing the start itself gives within a hair of that spot. Whatever lies further
  off still counts, and a version with its cards one dot aside is the example that proves it.
- *The cheapest look needs a witness.* Keeping the lowest of several looks assumes other programs can only add work. One
  look in a trial came out 5% too cheap and moved the ruler from 0.2% to 1.9%. A look now counts only when another one
  repeats it. `check` caught this by refusing to lock.
- *Cover the middle.* This rubric looked at the board far out and close up. A change that won 20 of 20 boards by 22% in
  total still made moving slower at half size on some of them. Vary the input between the two ends too.
- *Take a rule's slack from the start alone.* Moved by 1/500 of a dot, an untouched picture differs from itself in
  hundreds of dots. Comparing small patches on average and large patches strictly refuses hidden shadows (which a
  dot-by-dot limit let through) and accepts rounding at the edges of letters.
- *Ask the owner where "worse" begins.* Holding the board on whole dots while it slides keeps the win on every screen, but
  puts it up to half a dot from its exact spot. No measurement can say whether that is worse. It takes one question with
  two pictures side by side, before the trial, and the answer goes into the rule's `why`.
- *A refused candidate is no reason to loosen a rule.* On very sharp screens the best version took 19% more memory, over
  the limit. A trace showed its layer drawn again on 7 of 20 moves; the browser's source showed why (it compares a
  fraction of a dot to the last bit). Fixed at the cause, it took 7% and moved with less work. But if the rule is wrong, show it on the start, restate it, add the
  cheats it must catch, and let the whole rubric earn its trial again from a fresh directory.
- *Check that a known-bad example is bad.* One "cannot be dragged" example could still be dragged; only the trial
  showed it.
