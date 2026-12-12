"""Logarithmic octave ladder and multi-timescale scheduler.

Every optimization loop runs at some timescale. An *octave* is one band of that
ladder, each roughly 1000x slower than the one below. Faster octaves screen, slower
octaves certify. Two contracts connect them:

* **Escalation (up):** an octave that misses ``stall_after`` cycles in a row hands
  its problem to the next slower octave, which has more budget and a wider view.
* **Write-back (down):** a slow-octave verified win is compiled into the faster
  octave (a new baseline, rule or artifact) so the fast loop never re-learns it.

The scheduler is a pure state machine with an injectable clock; it never sleeps.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

INF = math.inf


@dataclass(frozen=True)
class Octave:
    """One band of the ladder. Times are in seconds."""

    name: str
    index: int
    min_s: float          # shortest wall time a loop at this octave should take
    max_s: float          # longest (math.inf for the slowest octave)
    period_s: float       # nominal cadence: how often the loop runs
    budget_s: float       # compute budget per cycle
    stall_after: int = 3  # consecutive misses before escalating upward

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("octave needs a name")
        if not (0 < self.min_s < self.max_s):
            raise ValueError(f"{self.name}: need 0 < min_s < max_s")
        if self.period_s <= 0 or self.budget_s <= 0:
            raise ValueError(f"{self.name}: period_s and budget_s must be > 0")
        if self.stall_after < 1:
            raise ValueError(f"{self.name}: stall_after must be >= 1")

    def contains(self, seconds: float) -> bool:
        return self.min_s <= seconds < self.max_s


class Ladder:
    """An ordered, non-overlapping sequence of octaves, fastest first."""

    def __init__(self, octaves: Sequence[Octave]):
        if not octaves:
            raise ValueError("ladder needs at least one octave")
        names = [o.name for o in octaves]
        if len(set(names)) != len(names):
            raise ValueError("octave names must be unique")
        for i, o in enumerate(octaves):
            if o.index != i:
                raise ValueError(f"{o.name}: index must equal its position ({i})")
            if i and octaves[i - 1].max_s > o.min_s:
                raise ValueError(f"{o.name}: overlaps {octaves[i - 1].name}")
        self.octaves = tuple(octaves)
        self._by_name = {o.name: o for o in octaves}

    # -- construction -------------------------------------------------------
    @classmethod
    def logarithmic(cls, n: int, start_s: float = 1e-3, ratio: float = 1000.0,
                    budget_fraction: float = 0.25, prefix: str = "O") -> "Ladder":
        """Build ``n`` octaves, each ``ratio`` times slower than the last."""
        if n < 1 or ratio <= 1.0 or start_s <= 0 or not (0 < budget_fraction <= 1):
            raise ValueError("bad logarithmic ladder parameters")
        out = []
        for i in range(n):
            lo = start_s * ratio ** i
            hi = INF if i == n - 1 else lo * ratio
            period = lo * math.sqrt(ratio) if hi != INF else lo * 10.0
            out.append(Octave(f"{prefix}{i}", i, lo, hi, period, period * budget_fraction))
        return cls(out)

    # -- lookup -------------------------------------------------------------
    def __iter__(self):
        return iter(self.octaves)

    def __len__(self) -> int:
        return len(self.octaves)

    def get(self, name: str) -> Octave:
        try:
            return self._by_name[name]
        except KeyError:
            raise KeyError(f"unknown octave {name!r}; have {sorted(self._by_name)}") from None

    def octave_for(self, seconds: float) -> Octave:
        if not (seconds > 0) or math.isnan(seconds):
            raise ValueError("duration must be > 0")
        for o in self.octaves:
            if o.contains(seconds):
                return o
        return self.octaves[0] if seconds < self.octaves[0].min_s else self.octaves[-1]

    def slower(self, name: str) -> Octave | None:
        i = self.get(name).index
        return self.octaves[i + 1] if i + 1 < len(self.octaves) else None

    def faster(self, name: str) -> Octave | None:
        i = self.get(name).index
        return self.octaves[i - 1] if i > 0 else None


def default_ladder() -> Ladder:
    """O0 nano (ns-us) .. O4 meta (weeks+)."""
    h = 3600.0
    return Ladder([
        Octave("O0_NANO", 0, 1e-9, 1e-6, 1e-7, 1e-7, stall_after=8),
        Octave("O1_MICRO", 1, 1e-6, 60.0, 1.0, 10.0, stall_after=5),
        Octave("O2_MESO", 2, 60.0, h, 300.0, 600.0, stall_after=4),
        Octave("O3_MACRO", 3, h, 7 * 24 * h, 6 * h, 3 * h, stall_after=3),
        Octave("O4_META", 4, 7 * 24 * h, INF, 7 * 24 * h, 24 * h, stall_after=2),
    ])


DEFAULT_LADDER = default_ladder()


@dataclass(frozen=True)
class WriteBack:
    """Downward contract: a verified slow-octave win becomes a fast-octave artifact."""

    src: str
    dst: str
    artifact_sha256: str
    kind: str                      # e.g. "champion_baseline", "cut_rule", "tuned_constants"
    evidence_ref: str = ""         # ledger id / receipt hash that justifies it
    acked: bool = False


@dataclass(frozen=True)
class Event:
    kind: str                      # "escalate" | "write_back" | "over_budget"
    octave: str
    detail: str = ""
    t: float = 0.0


@dataclass
class _State:
    last_run: float | None = None
    spent_s: float = 0.0
    misses: int = 0
    cycles: int = 0
    wins: int = 0


class Scheduler:
    """Tracks cadence, per-octave budgets, escalation and write-back contracts."""

    def __init__(self, ladder: Ladder = DEFAULT_LADDER, clock: Callable[[], float] = time.monotonic):
        self.ladder = ladder
        self.clock = clock
        self._state = {o.name: _State() for o in ladder}
        self.events: list[Event] = []
        self.write_backs: list[WriteBack] = []

    # -- cadence ------------------------------------------------------------
    def due(self) -> list[Octave]:
        """Octaves whose period has elapsed, slowest first (slow loops get first claim)."""
        now = self.clock()
        out = [o for o in self.ladder
               if (s := self._state[o.name]).last_run is None or now - s.last_run >= o.period_s]
        return sorted(out, key=lambda o: -o.index)

    def begin_cycle(self, name: str) -> None:
        s = self._state[self.ladder.get(name).name]
        s.last_run, s.spent_s = self.clock(), 0.0
        s.cycles += 1

    # -- budget -------------------------------------------------------------
    def charge(self, name: str, seconds: float) -> bool:
        """Spend budget. Returns False (and logs) once the cycle budget is exhausted."""
        if seconds < 0 or math.isnan(seconds):
            raise ValueError("cannot charge negative time")
        o = self.ladder.get(name)
        s = self._state[name]
        s.spent_s += seconds
        if s.spent_s > o.budget_s:
            self._emit("over_budget", name, f"spent {s.spent_s:.6g}s > budget {o.budget_s:.6g}s")
            return False
        return True

    def budget_left(self, name: str) -> float:
        return max(0.0, self.ladder.get(name).budget_s - self._state[name].spent_s)

    # -- escalation ---------------------------------------------------------
    def record(self, name: str, win: bool) -> Octave | None:
        """Record a cycle outcome. Returns the slower octave when this one escalates."""
        o = self.ladder.get(name)
        s = self._state[name]
        if win:
            s.misses, s.wins = 0, s.wins + 1
            return None
        s.misses += 1
        if s.misses < o.stall_after:
            return None
        up = self.ladder.slower(name)
        s.misses = 0
        if up is None:
            self._emit("escalate", name, "stalled at the slowest octave; no higher tier")
            return None
        self._emit("escalate", name, f"stalled -> {up.name}")
        return up

    def misses(self, name: str) -> int:
        return self._state[self.ladder.get(name).name].misses

    def stats(self, name: str) -> dict:
        s = self._state[self.ladder.get(name).name]
        return {"cycles": s.cycles, "wins": s.wins, "misses": s.misses, "spent_s": s.spent_s}

    # -- write-back ---------------------------------------------------------
    def write_back(self, src: str, dst: str, artifact_sha256: str, kind: str,
                   evidence_ref: str = "") -> WriteBack:
        """Register a downward contract. ``dst`` must be strictly faster than ``src``."""
        a, b = self.ladder.get(src), self.ladder.get(dst)
        if b.index >= a.index:
            raise ValueError(f"write-back must flow down: {src} -> {dst} is not faster")
        if len(artifact_sha256) != 64 or any(c not in "0123456789abcdef" for c in artifact_sha256):
            raise ValueError("artifact_sha256 must be 64 lowercase hex chars")
        wb = WriteBack(src, dst, artifact_sha256, kind, evidence_ref)
        self.write_backs.append(wb)
        self._emit("write_back", dst, f"{kind} {artifact_sha256[:12]} from {src}")
        return wb

    def pending_write_backs(self, dst: str) -> list[WriteBack]:
        self.ladder.get(dst)
        return [w for w in self.write_backs if w.dst == dst and not w.acked]

    def ack(self, wb: WriteBack) -> None:
        i = self.write_backs.index(wb)
        self.write_backs[i] = WriteBack(wb.src, wb.dst, wb.artifact_sha256, wb.kind, wb.evidence_ref, True)

    def _emit(self, kind: str, octave: str, detail: str) -> None:
        self.events.append(Event(kind, octave, detail, self.clock()))


def octave_names(ladder: Ladder = DEFAULT_LADDER) -> Iterable[str]:
    return (o.name for o in ladder)
