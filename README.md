# octave

Logarithmic multi-timescale AutoKernel optimization engine. Pure Python stdlib (3.11+), zero dependencies.

You give it a target (a kernel, a shader, a cache cartridge, a config, an RL recipe). It proposes candidates
on a ladder of timescales, refuses anything that fails a fail-closed **cut-list**, certifies wins with
**interleaved ABBA benchmarks and paired-bootstrap evidence**, files the elites in a **MAP-Elites archive**,
and only then **admits** a candidate by SHA-256 with an atomic, instantly reversible swap.

```
propose -> CUT-LIST -> build -> Tier-S screen -> Tier-B ABBA holdout -> MAP-Elites -> SHA-256 admit -> ledger
            (fail-closed)       (cheap)          (paired CI + sign)     (diversity)    (atomic swap)   (immutable)
```

| Module | What it owns |
|---|---|
| `octave.timescales` | [Measured runtime ladder](docs/ARCHITECTURE.md#1-timescales-timescalespy), fixed policy on explicit override, budgets, escalation and write-back |
| `octave.timing` | Counter calibration and bounded repeatable batch probes; distinguishes direct batch time from amortized throughput |
| `octave.cutlist` | Declarative regex / token / flag / policy bans, each with a reason and evidence citation; Markdown + JSON loading; introspection-cheat presets |
| `octave.evidence` | ABBA / ABAB interleaving, paired bootstrap 95% CI, exact and Monte-Carlo sign tests, KEEP / REJECT / INCONCLUSIVE gate, append-only `decision.tsv`, immutable SQLite WAL `EvidenceLedger` |
| `octave.admission` | SHA-256 admission (KEEP and cut-list passed and hash matches), content-addressed releases, atomic `current` symlink, rollback |
| `octave.archive` | MAP-Elites archive and the Tier-S to Tier-B funnel with hash-locked holdout seeds |
| `octave.multifidelity` | Niche-protected multi-fidelity successive halving: per-niche survivor guarantees, blow-up sanity filter, pre-build cut-list, Kendall-tau proxy-rank inversion diagnostics |
| `octave.adapter` | `TargetAdapter` protocol, `CommandTargetAdapter` (any command, JSON stdout), `InMemoryTargetAdapter` |
| `octave.engine` | `OctaveEngine`, the orchestrator |
| `octave.goal` | [Plain-English goal](docs/ARCHITECTURE.md#13-goals-goalpy-counterspy) to a rubric you agree once: proves the rubric on known-bad examples, locks it by hash, climbs unattended, reports best against start on unseen inputs |
| `octave.counters` | Exact instructions, cycles, energy and peak memory of a command or live process (macOS kernel counters, Linux `perf`) |
| `octave.cli` | `python3 -m octave init / check / run / status / rollback / counts / goal` |

## Quick start

```bash
python3 -m octave init ./demo --demo          # synthetic in-memory target, no setup
python3 -m octave run ./demo -n 25            # propose, gate, certify, promote
python3 -m octave status ./demo               # champion, ledger counts, archive, promotion stack
python3 -m octave rollback ./demo             # atomic revert to the previous champion
python3 -m octave check kernel.src --flag=-O2 # run only the cut-list (exit 1 on violation)
```

Start from a sentence instead of a config:

```bash
python3 -m octave goal new ./g "make this faster without making it look worse"  # drafts goal.json, asks at most 5 questions
python3 -m octave goal check ./g    # noise, known-bad examples, room to win; exit 1 until the rubric earns trust
python3 -m octave goal agree ./g    # lock it: any later change to a rule, bound, example or judge file stops the climb
python3 -m octave goal run ./g      # unattended, until a stop rule fires
python3 -m octave goal report ./g   # best against start, side by side, on inputs the climb never used
python3 -m octave goal next waits.json   # what to climb next: every wait in a person's day, ranked by the time it costs them
python3 -m octave counts -- sort big.txt   # exact work done by one command
```

Python API:

```python
from octave import OctaveEngine, InMemoryTargetAdapter, PerturbProposer

eng = OctaveEngine(InMemoryTargetAdapter(), "./work")
eng.start(InMemoryTargetAdapter.encode([0.0, 0.0]))
results = eng.run(PerturbProposer(seed=1), iterations=25)
print(eng.status()["champion"], sum(r.promoted for r in results))
```

## Plugging in a real target

Implement `TargetAdapter` (five methods) or use `CommandTargetAdapter` with any build and bench commands.
The bench contract: exit 0 and print a JSON object as the last stdout line.

```json
{"value": 12.5, "descriptor": {"target": "avx2"}}
```

`init` without `--demo` writes an `octave.json` template (commands, metric, direction, axes, funnel settings)
and a `cutlist.json` you can edit or replace with a Markdown table (`id | kind | pattern | reason | evidence`).

## Guarantees

- **Fail-closed everywhere.** Missing data, NaN, a crashed bench, an unreadable file, a broken rule, too few
  pairs: all end in REJECT or INCONCLUSIVE, never KEEP.
- **Only KEEP promotes**, and only if the cut-list report passed and the artifact hash matches the evidence.
- **Immutable audit trail.** Ledger rows cannot be updated or deleted (SQL triggers); `decision.tsv` is append-only.
- **No shell.** Commands are argv lists with `{placeholder}` substitution.

## Tests

```bash
python3 -m unittest discover   # or: pytest
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design and [AGENTS.md](AGENTS.md) for contributor rules.
