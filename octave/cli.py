"""Command line: ``python3 -m octave init|check|run|status|rollback``.

Exit codes: 0 success, 1 rejected / violation, 2 usage or configuration error.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .adapter import CommandProposer, CommandTargetAdapter, InMemoryTargetAdapter, PerturbProposer
from .admission import AdmissionError
from .archive import Axis, FunnelConfig
from .cutlist import CutList, CutListError, default_cutlist
from .engine import OctaveEngine
from .presets import constraints_from_config

CONFIG = "octave.json"
DEMO_CONFIG = {"adapter": "memory", "metric": "objective", "lower_is_better": True,
               "funnel": {"n_blocks": 12, "min_effect": 0.0, "screen_gain": 0.0}, "tuning_seeds": [0],
               "proposer_seed": 0}
COMMAND_TEMPLATE = {
    "adapter": "command", "metric": "latency_ms", "lower_is_better": True,
    "build": None, "tier_s": ["./bench.sh", "{artifact}"], "tier_b": ["./bench.sh", "{artifact}", "{seed}"],
    "flags": [], "axes": [], "proposer": ["./propose.sh", "{champion}", "{out}"],
    "funnel": {"n_blocks": 12, "min_effect": 0.0, "screen_gain": 0.0}, "tuning_seeds": [0]}


class ConfigError(Exception):
    pass


def _out(obj) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, default=str))


def _load_config(work: Path) -> dict:
    p = work / CONFIG
    try:
        cfg = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ConfigError(f"cannot read {p.name} in {work}: {type(e).__name__}") from e
    if not isinstance(cfg, dict) or cfg.get("adapter") not in ("memory", "command"):
        raise ConfigError("octave.json needs adapter: 'memory' or 'command'")
    return cfg


def _load_cutlist(work: Path) -> CutList:
    for name in ("cutlist.json", "cutlist.md"):
        if (work / name).exists():
            return CutList.load(work / name)
    return default_cutlist()


def build(work: Path):
    """Return ``(engine, proposer)`` from ``work/octave.json``."""
    cfg = _load_config(work)
    axes = [Axis.numeric(a["name"], a["edges"]) if a.get("edges") else Axis.categorical(a["name"])
            for a in cfg.get("axes", [])]
    if cfg["adapter"] == "memory":
        adapter = InMemoryTargetAdapter(axes=axes or None, metric=cfg.get("metric", "objective"),
                                        lower_is_better=cfg.get("lower_is_better", True))
        proposer = PerturbProposer(seed=int(cfg.get("proposer_seed", 0)))
    else:
        for k in ("tier_s", "tier_b"):
            if not cfg.get(k):
                raise ConfigError(f"command adapter needs '{k}'")
        adapter = CommandTargetAdapter(
            tier_s=cfg["tier_s"], tier_b=cfg["tier_b"], build=cfg.get("build"), metric=cfg.get("metric", "metric"),
            lower_is_better=cfg.get("lower_is_better", True), flags=cfg.get("flags", ()), axes=axes,
            timeout_s=float(cfg.get("timeout_s", 300)), cwd=cfg.get("cwd") or str(work))
        proposer = CommandProposer(cfg["proposer"]) if cfg.get("proposer") else None
    eng = OctaveEngine(adapter, work, cutlist=_load_cutlist(work), funnel=FunnelConfig(**cfg.get("funnel", {})),
                       tuning_seeds=cfg.get("tuning_seeds", [0]),
                       constraints=constraints_from_config(cfg.get("constraints")))
    return eng, proposer


# ----------------------------------------------------------------- commands
def cmd_init(a) -> int:
    work = Path(a.dir)
    work.mkdir(parents=True, exist_ok=True)
    cfg_path = work / CONFIG
    if cfg_path.exists():
        raise ConfigError(f"{cfg_path.name} already exists in {work}; refusing to overwrite")
    cfg_path.write_text(json.dumps(DEMO_CONFIG if a.demo else COMMAND_TEMPLATE, indent=2, sort_keys=True) + "\n")
    (work / "cutlist.json").write_text(default_cutlist().to_json())
    baseline = Path(a.baseline).read_bytes() if a.baseline else (InMemoryTargetAdapter.encode([0.0, 0.0])
                                                                 if a.demo else None)
    if baseline is None:
        _out({"initialized": str(work), "started": False,
              "next": f"edit {CONFIG}, then: python3 -m octave init {work} --baseline FILE (or add --demo)"})
        return 0
    eng, _ = build(work)
    with eng:
        sha = eng.start(baseline)
    _out({"initialized": str(work), "started": True, "champion": sha})
    return 0


def cmd_check(a) -> int:
    cl = CutList.load(a.cutlist) if a.cutlist else default_cutlist()
    rep = cl.check_file(a.file, a.flag or ())
    _out(rep.to_dict())
    return 0 if rep.passed else 1


def cmd_run(a) -> int:
    eng, proposer = build(Path(a.dir))
    with eng:
        if not eng.started:
            raise ConfigError("not started: run `init --baseline FILE` first")
        if proposer is None:
            raise ConfigError("no proposer configured")
        res = eng.run(proposer, a.iterations)
        _out({"iterations": len(res), "promoted": sum(r.promoted for r in res),
              "stages": {s: sum(r.stage == s for r in res) for s in sorted({r.stage for r in res})},
              "status": eng.status()})
    return 0


def cmd_status(a) -> int:
    eng, _ = build(Path(a.dir))
    with eng:
        _out(eng.status())
    return 0


def cmd_rollback(a) -> int:
    eng, _ = build(Path(a.dir))
    with eng:
        _out({"champion": eng.rollback()})
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="octave", description="Multi-timescale AutoKernel optimization engine")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("init", help="create a workdir (and start it if a baseline is given)")
    s.add_argument("dir")
    s.add_argument("--baseline", help="baseline source file")
    s.add_argument("--demo", action="store_true", help="in-memory demo target (no external commands)")
    s.set_defaults(fn=cmd_init)
    s = sub.add_parser("check", help="run the cut-list over a source file (exit 1 on violation)")
    s.add_argument("file")
    s.add_argument("--cutlist", help="cut-list .json or .md (default: built-in)")
    s.add_argument("--flag", action="append", help="build flag to check (repeatable)")
    s.set_defaults(fn=cmd_check)
    s = sub.add_parser("run", help="run the optimization loop")
    s.add_argument("dir")
    s.add_argument("-n", "--iterations", type=int, default=20)
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser("status", help="show champion, ledger and archive state")
    s.add_argument("dir")
    s.set_defaults(fn=cmd_status)
    s = sub.add_parser("rollback", help="atomically revert to the previous champion")
    s.add_argument("dir")
    s.set_defaults(fn=cmd_rollback)
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        return a.fn(a)
    except (ConfigError, CutListError, AdmissionError, OSError, ValueError) as e:
        print(f"octave: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
