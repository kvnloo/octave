# octave

Domain-agnostic multi-timescale optimization engine. Python 3.11+, stdlib only, no dependencies.

## Owns / Not here

**Owns:** the octave ladder and scheduler; the fail-closed cut-list; interleaved-benchmark evidence (ABBA,
paired bootstrap, sign tests, KEEP/REJECT/INCONCLUSIVE gate, immutable ledger); SHA-256 admission with atomic
promotion and rollback; the MAP-Elites archive and Tier-S to Tier-B funnel; niche-protected multi-fidelity
screening; the `TargetAdapter` contract; the orchestrating engine and CLI.

**Not here:** any specific target (kernels, shaders, cartridges, search problems), domain solvers,
contest-specific content, fleet or host configuration, model training, secrets. Targets plug in
through `TargetAdapter` from their own repos; consumers depend on octave, never the reverse.

## Rules

- Stdlib only. Adding a dependency needs a written reason in `docs/ARCHITECTURE.md`.
- Fail closed. Any new code path that can produce KEEP, admit, or promote must refuse on missing, non-finite
  or ambiguous input, and have a test that proves it.
- Every cut-list rule carries a `reason` and an `evidence` citation. No uncited bans.
- Ledger and TSV are append-only. Never add an UPDATE or DELETE path.
- Tests use `unittest.TestCase` with temp dirs so both `python3 -m unittest discover` and `pytest` work.
  Run both before you commit.
- Keep octave free of private or domain material: no hostnames, IPs, absolute home paths, emails, tokens,
  problem-specific solvers or scoring. `tests/test_hygiene.py` scans the whole repo for these and must stay
  green; extend its pattern list when you learn of a new class of leak.
- Commits: small and focused. Registration in the home repo's `map/repos.yaml` is a separate change in that repo.

## Layout

```
octave/       package (timescales, cutlist, evidence, guards, reducer, splits, preflight, admission, archive, multifidelity, adapter, engine, cli)
tests/        unittest-style tests, one file per module
docs/         ARCHITECTURE.md
```
