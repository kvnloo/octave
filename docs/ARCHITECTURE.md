# octave architecture

## Idea

Optimization loops run at very different speeds: a micro-benchmark tweak takes seconds, a full certification
takes minutes, a structural redesign takes days. octave puts them on one **log-spaced ladder** so each loop
runs at its natural cadence, spends a bounded budget, escalates upward when it stalls, and hands verified
results back downward.

## 1. Timescales (`timescales.py`)

`Ladder` is an ordered, non-overlapping set of `Octave(name, index, min_s, max_s, period_s, budget_s,
stall_after)`. The default ladder is `O0_NANO, O1_MICRO, O2_MESO, O3_MACRO, O4_META`; `Ladder.logarithmic(n,
start_s, ratio)` builds custom ones.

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
deterministic, and provably disjoint from the seeds used while tuning.

## 6. Adapters (`adapter.py`)

`TargetAdapter`: `inspect_source`, `build`, `eval_tier_s`, `eval_tier_b`, `descriptor`, plus `name`,
`metric`, `lower_is_better`, `axes`. octave exchanges only `bytes` and numbers with it.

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

## Plugging in real targets

| Target | Adapter shape |
|---|---|
| Compiled or Metal kernels (engram, `voltron_mlx_fast`) | `CommandTargetAdapter`: build command compiles the source variant, Tier-S checks bit-exactness and a short timing, Tier-B runs the full seeded benchmark. Use `bitexact_rules()` plus `introspection_rules()`; axes such as tile size and vector width. |
| Cache cartridges (P2) | Source is the cartridge recipe, build packs it, Tier-S is a small replay for hit-rate and latency, Tier-B is the seeded workload replay. Ladder: O1 recipe tweak, O2 certify, O3 re-baseline per model, O4 redesign the cartridge format. |
| cairn-engine | Keep its domain solvers where they are. Write a thin adapter in that repo that shells out to its existing build and bench, and import octave for the gate, ledger and promotion. Its existing cut-list, MAP-Elites and admission code then become octave configuration. |

## Non-goals

No distributed scheduler, no GPU or fleet management, no model training, no network access. Those belong to
the target repos.
