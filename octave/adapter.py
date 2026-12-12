"""Target adapters: the only place a domain touches octave.

Any optimization target (a compiled kernel, a Metal shader, a cache cartridge, an RL
recipe, a fleet config) plugs in by implementing :class:`TargetAdapter`. octave never
imports domain code; it only exchanges ``bytes`` and numbers with the adapter.

Contract
--------
* ``inspect_source`` returns the text and build flags the cut-list should scan.
* ``build`` turns candidate source into an immutable artifact (``bytes``).
* ``eval_tier_s`` is the cheap, deterministic screen (one number).
* ``eval_tier_b`` is one holdout measurement for a seed (the engine interleaves them).
* ``descriptor`` maps an artifact to its MAP-Elites behavior descriptor.
* Optional ``eval_split(artifact, split, seed)`` evaluates a certification panel (``OctaveEngine.certify``).
* A ``Measurement`` may also carry ``metrics`` (name -> number). The engine judges them against its
  hard :class:`~octave.guards.ConstraintSpec` guards; the primary ``value`` alone can never admit a candidate
  that breaks a guard.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import stat
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from .archive import Axis
from .reducer import RawObservation, ReducerError


class EvaluationError(Exception):
    """An evaluation failed. The engine treats this as a fail-closed rejection."""


@dataclass(frozen=True)
class Inspection:
    text: str
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class BuildResult:
    ok: bool
    artifact: bytes = b""
    log: str = ""


@dataclass(frozen=True)
class Measurement:
    ok: bool
    value: float = float("nan")
    descriptor: Mapping[str, Any] = field(default_factory=dict)
    detail: str = ""
    metrics: Mapping[str, float] = field(default_factory=dict)   # side metrics that hard guards judge
    raw: tuple | None = None   # per-item RawObservation rows; a configured ReducerSpec derives metrics from these

    def require(self) -> float:
        if not self.ok or not math.isfinite(self.value):
            raise EvaluationError(self.detail or "evaluation failed")
        return self.value


@runtime_checkable
class TargetAdapter(Protocol):
    name: str
    metric: str
    lower_is_better: bool
    axes: Sequence[Axis]

    def inspect_source(self, source: bytes) -> Inspection: ...
    def build(self, source: bytes) -> BuildResult: ...
    def eval_tier_s(self, artifact: bytes) -> Measurement: ...
    def eval_tier_b(self, artifact: bytes, seed: int) -> Measurement: ...
    def descriptor(self, artifact: bytes, tier_s: Measurement) -> Mapping[str, Any]: ...


@runtime_checkable
class SplitEvaluator(Protocol):
    """Optional capability: evaluate a named evaluation split (e.g. ``"cert"``) for a seed."""
    def eval_split(self, artifact: bytes, split: str, seed: int) -> Measurement: ...


# ------------------------------------------------------------------ command
def parse_json_line(stdout: str) -> dict:
    """The JSON stdout contract: the last non-empty line is a JSON object."""
    for line in reversed(stdout.splitlines()):
        if line.strip():
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError("last stdout line must be a JSON object")
            return obj
    raise ValueError("no output")


def _numeric_metrics(raw) -> dict[str, float]:
    """Keep only real numbers; anything else is dropped so a guard on it fails closed as 'missing'."""
    if not isinstance(raw, dict):
        return {}
    return {str(k): float(v) for k, v in raw.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


class CommandTargetAdapter:
    """Wrap any build and bench commands (shell, Python, C++, Metal, a cloud job).

    Commands are argv lists (no shell). Placeholders: ``{src}`` source file, ``{out}``
    build output, ``{artifact}`` artifact file, ``{seed}`` Tier-B seed.

    * build: exit 0; the artifact is the ``{out}`` file if written, else the source.
    * tier_s / tier_b: exit 0 and the last stdout line is JSON ``{"value": <number>,
      "descriptor": {...}, "metrics": {"name": <number>, ...}}`` (``"ok": false`` or a non-finite
      value fails closed; ``metrics`` feeds hard guards and is optional; ``raw`` is an optional list of
      ``{"item_id", "group_id", "values"}`` rows for a host-side :class:`~octave.reducer.ReducerSpec`).
    * ``split_cmd`` (optional) adds ``eval_split``; its argv also accepts ``{split}``.
    """

    def __init__(self, *, tier_s: Sequence[str], tier_b: Sequence[str], build: Sequence[str] | None = None,
                 metric: str = "metric", lower_is_better: bool = True, flags: Sequence[str] = (),
                 axes: Sequence[Axis] = (), src_suffix: str = ".src", timeout_s: float = 300.0,
                 cwd: str | None = None, name: str = "command", split_cmd: Sequence[str] | None = None):
        self.name, self.metric, self.lower_is_better = name, metric, lower_is_better
        self.axes = tuple(axes) or (Axis.categorical("target"),)
        self._build, self._s, self._b = build, tier_s, tier_b
        self._flags, self._suffix, self._timeout, self._cwd = tuple(flags), src_suffix, timeout_s, cwd
        if split_cmd is not None:   # only then does the adapter advertise eval_split
            self._split_cmd = split_cmd
            self.eval_split = self._eval_split

    def _run(self, argv: Sequence[str], **fmt: str) -> subprocess.CompletedProcess:
        cmd = [a.format_map(fmt) for a in argv]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=self._timeout, cwd=self._cwd)

    def inspect_source(self, source: bytes) -> Inspection:
        return Inspection(source.decode("utf-8", "replace"), self._flags)

    def build(self, source: bytes) -> BuildResult:
        if not self._build:
            return BuildResult(True, source)
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / f"cand{self._suffix}", Path(d) / "out.bin"
            src.write_bytes(source)
            try:
                p = self._run(self._build, src=str(src), out=str(out))
            except (OSError, subprocess.TimeoutExpired) as e:
                return BuildResult(False, b"", f"{type(e).__name__}")
            if p.returncode != 0:
                return BuildResult(False, b"", (p.stderr or p.stdout)[-400:])
            return BuildResult(True, out.read_bytes() if out.exists() else source, "")

    def _eval_split(self, artifact: bytes, split: str, seed: int) -> Measurement:
        return self._measure(self._split_cmd, artifact, seed, split=str(split))

    def _measure(self, argv: Sequence[str], artifact: bytes, seed: int, **extra: str) -> Measurement:
        with tempfile.TemporaryDirectory() as d:
            art = Path(d) / "artifact"
            art.write_bytes(artifact)
            art.chmod(art.stat().st_mode | stat.S_IXUSR)
            try:
                p = self._run(argv, artifact=str(art), seed=str(seed), **extra)
                if p.returncode != 0:
                    return Measurement(False, detail=f"exit {p.returncode}")
                obj = parse_json_line(p.stdout)
                val = float(obj["value"])
            except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
                return Measurement(False, detail=f"{type(e).__name__}")
            if obj.get("ok", True) is not True or not math.isfinite(val):
                return Measurement(False, detail="bench reported failure or non-finite value")
            try:
                raw = (tuple(RawObservation.from_dict(r) for r in obj["raw"]) if obj.get("raw") is not None else None)
            except (ReducerError, TypeError):
                return Measurement(False, detail="malformed raw observations")
            return Measurement(True, val, dict(obj.get("descriptor", {})), metrics=_numeric_metrics(obj.get("metrics")),
                               raw=raw)

    def eval_tier_s(self, artifact: bytes) -> Measurement:
        return self._measure(self._s, artifact, 0)

    def eval_tier_b(self, artifact: bytes, seed: int) -> Measurement:
        return self._measure(self._b, artifact, seed)

    def descriptor(self, artifact: bytes, tier_s: Measurement) -> Mapping[str, Any]:
        d = dict(tier_s.descriptor)
        for a in self.axes:
            d.setdefault(a.name, "default" if not a.edges else a.edges[0])
        return d


# ---------------------------------------------------------------- in-memory
def _sphere(x: Sequence[float]) -> float:
    return 1.0 + sum((v - 3.0) ** 2 for v in x)


class InMemoryTargetAdapter:
    """Deterministic synthetic target for tests and simulations.

    The source is a JSON list of floats (the parameter vector). The objective is
    ``objective(params)`` (default: a shifted sphere, lower is better). Tier-B adds seeded
    noise: a part shared across arms (common random numbers) plus a small per-artifact
    part, and an optional linear time ``drift`` that interleaving is meant to cancel.
    """

    def __init__(self, objective: Callable[[Sequence[float]], float] = _sphere, *, noise: float = 0.05,
                 own_noise: float = 0.01, drift: float = 0.0, lower_is_better: bool = True,
                 axes: Sequence[Axis] | None = None, name: str = "in_memory", metric: str = "objective"):
        self.objective, self.noise, self.own_noise, self.drift = objective, noise, own_noise, drift
        self.name, self.metric, self.lower_is_better = name, metric, lower_is_better
        self.axes = tuple(axes) if axes else (Axis.numeric("magnitude", [2, 6, 12]), Axis.numeric("head", [0, 2, 4]))
        self.calls = 0

    @staticmethod
    def encode(params: Sequence[float]) -> bytes:
        return json.dumps([float(p) for p in params]).encode()

    @staticmethod
    def decode(blob: bytes) -> list[float]:
        v = json.loads(blob)
        if not isinstance(v, list) or not v or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in v):
            raise ValueError("source must be a non-empty JSON list of finite numbers")
        return [float(x) for x in v]

    def inspect_source(self, source: bytes) -> Inspection:
        return Inspection(source.decode("utf-8", "replace"), ())

    def build(self, source: bytes) -> BuildResult:
        try:
            return BuildResult(True, self.encode(self.decode(source)))
        except (ValueError, json.JSONDecodeError):
            return BuildResult(False, b"", "invalid parameter vector")

    def eval_tier_s(self, artifact: bytes) -> Measurement:
        try:
            p = self.decode(artifact)
        except (ValueError, json.JSONDecodeError):
            return Measurement(False, detail="bad artifact")
        return Measurement(True, self.objective(p), self._desc(p))

    def eval_tier_b(self, artifact: bytes, seed: int) -> Measurement:
        try:
            p = self.decode(artifact)
        except (ValueError, json.JSONDecodeError):
            return Measurement(False, detail="bad artifact")
        shared = random.Random(f"shared:{seed}").gauss(0.0, self.noise)
        own = random.Random(f"own:{hashlib.sha256(artifact).hexdigest()}:{seed}").gauss(0.0, self.own_noise)
        self.calls += 1
        return Measurement(True, self.objective(p) + shared + own + self.drift * self.calls)

    def eval_split(self, artifact: bytes, split: str, seed: int) -> Measurement:
        try:
            p = self.decode(artifact)
        except (ValueError, json.JSONDecodeError):
            return Measurement(False, detail="bad artifact")
        self.calls += 1
        return Measurement(True, self.objective(p) + random.Random(f"{split}:{seed}").gauss(0.0, self.noise))

    @staticmethod
    def _desc(p: Sequence[float]) -> dict:
        return {"magnitude": sum(abs(v) for v in p), "head": p[0]}

    def descriptor(self, artifact: bytes, tier_s: Measurement) -> Mapping[str, Any]:
        return self._desc(self.decode(artifact))


class PerturbProposer:
    """Gaussian hill-climb proposer for :class:`InMemoryTargetAdapter`.

    Mutation scale doubles for every octave the search has escalated, so a stalled
    fast loop automatically widens its search at the slower octave.
    """

    def __init__(self, seed: int = 0, sigma: float = 0.5, base_index: int = 1):
        self.rng, self.sigma, self.base_index = random.Random(seed), sigma, base_index

    def __call__(self, champion_source: bytes, iteration: int, octave) -> bytes | None:
        params = InMemoryTargetAdapter.decode(champion_source)
        scale = self.sigma * 2 ** max(0, octave.index - self.base_index)
        return InMemoryTargetAdapter.encode([v + self.rng.gauss(0.0, scale) for v in params])


class CommandProposer:
    """External proposer. argv placeholders: ``{champion}``, ``{out}``, ``{level}``."""

    def __init__(self, argv: Sequence[str], timeout_s: float = 600.0):
        self.argv, self.timeout_s = list(argv), timeout_s

    def __call__(self, champion_source: bytes, iteration: int, octave) -> bytes | None:
        with tempfile.TemporaryDirectory() as d:
            champ, out = Path(d) / "champion", Path(d) / "out"
            champ.write_bytes(champion_source)
            cmd = [a.format_map({"champion": str(champ), "out": str(out), "level": octave.name}) for a in self.argv]
            try:
                p = subprocess.run(cmd, capture_output=True, timeout=self.timeout_s)
            except (OSError, subprocess.TimeoutExpired):
                return None
            return out.read_bytes() if p.returncode == 0 and out.exists() else None
