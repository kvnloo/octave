"""Exact work counts for a process, read from the kernel: instructions, cycles, CPU time, energy, peak memory.

Wall time on a busy machine moves by 5-30% between identical runs. Instructions retired move by well under 1%,
so a climb steered by counts can keep small real wins that a clock would reject as noise. Fewer instructions is
not always less time: count to steer, then confirm on the clock.

macOS reads ``proc_pid_rusage`` (no privileges for your own processes). Linux asks ``perf stat``. Anywhere else,
or when a counter is absent or zero, :class:`CounterError` is raised: a missing count is never reported as 0.
"""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Mapping, Sequence

# struct rusage_info_v6 after the 16-byte uuid, in order (sys/resource.h)
_V6 = ("user_time system_time pkg_idle_wkups interrupt_wkups pageins wired_size resident_size phys_footprint "
       "proc_start_abstime proc_exit_abstime child_user_time child_system_time child_pkg_idle_wkups "
       "child_interrupt_wkups child_pageins child_elapsed_abstime diskio_bytesread diskio_byteswritten "
       "cpu_time_qos_default cpu_time_qos_maintenance cpu_time_qos_background cpu_time_qos_utility "
       "cpu_time_qos_legacy cpu_time_qos_user_initiated cpu_time_qos_user_interactive billed_system_time "
       "serviced_system_time logical_writes lifetime_max_phys_footprint instructions cycles billed_energy "
       "serviced_energy interval_max_phys_footprint runnable_time flags user_ptime system_ptime pinstructions "
       "pcycles energy_nj penergy_nj secure_time_in_system secure_ptime_in_system neural_footprint "
       "lifetime_max_neural_footprint interval_max_neural_footprint").split()
_REQUIRED = ("instructions", "cycles")
#: counts that only grow while a process lives, so ``after - before`` is the work done in between
CUMULATIVE = ("instructions", "cycles", "energy_nj", "cpu_ns", "disk_read_bytes", "disk_written_bytes")


class CounterError(RuntimeError):
    """The machine cannot give an exact count for this process."""


class _RusageV6(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in _V6] + [
        ("reserved", ctypes.c_uint64 * 9)]


def _checked(counts: Mapping[str, int], who: str) -> dict[str, int]:
    for k in _REQUIRED:
        if not counts.get(k):
            raise CounterError(f"{who}: this machine reports no {k}")
    return dict(counts)


def read_pid(pid: int) -> dict[str, int]:
    """Counts since ``pid`` started (macOS). The process may be running, or exited and not yet reaped."""
    if sys.platform != "darwin":
        raise CounterError("reading a live process needs macOS; on Linux count a whole command instead")
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    r, tick = _RusageV6(), (ctypes.c_uint32 * 2)()
    ctypes.CDLL(None).mach_timebase_info(tick)  # the kernel keeps CPU time in clock ticks, not nanoseconds
    if lib.proc_pid_rusage(int(pid), 6, ctypes.byref(r)):
        raise CounterError(f"pid {pid}: {os.strerror(ctypes.get_errno())}")
    return _checked({"instructions": r.instructions, "cycles": r.cycles, "energy_nj": r.energy_nj,
                     "cpu_ns": (r.user_time + r.system_time) * tick[0] // tick[1],
                     "peak_bytes": r.lifetime_max_phys_footprint, "disk_read_bytes": r.diskio_bytesread,
                     "disk_written_bytes": r.diskio_byteswritten}, f"pid {pid}")


def delta(before: Mapping[str, int], after: Mapping[str, int]) -> dict[str, int]:
    """Work done between two reads of the same process; levels such as ``peak_bytes`` keep the later value."""
    out = {k: v - before[k] if k in CUMULATIVE else v for k, v in after.items()}
    if any(out[k] < 0 for k in CUMULATIVE if k in out):
        raise CounterError("a count went backwards: the two reads are not the same process")
    return out


def parse_perf(text: str) -> dict[str, int]:
    """Parse ``perf stat -x,`` output; ``<not counted>`` and ``<not supported>`` stay absent."""
    out: dict[str, int] = {}
    for line in text.splitlines():
        f = line.split(",")
        if len(f) > 2 and f[0].strip().isdigit():
            out[f[2].split(":")[0]] = int(f[0])
    return out


def count_command(argv: Sequence[str], *, timeout_s: float = 300, stdout=None, **popen) -> dict[str, float]:
    """Run ``argv`` and return its counts plus ``exit_code`` and ``wall_s``.

    On macOS the count covers the command itself, not processes it starts; on Linux ``perf`` includes them.
    """
    if sys.platform == "darwin":
        t0 = time.perf_counter()
        p = subprocess.Popen(argv, stdout=stdout, **popen)
        try:
            deadline = t0 + timeout_s
            nap = 0.0002  # waitid has no timeout; poll with a short, growing nap
            while os.waitid(os.P_PID, p.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is None:
                if time.perf_counter() > deadline:
                    raise subprocess.TimeoutExpired(argv, timeout_s)
                time.sleep(nap)
                nap = min(nap * 1.2, 0.01)
            wall = time.perf_counter() - t0
            counts = read_pid(p.pid)  # exited but unreaped: the kernel still holds its totals
        except BaseException:
            p.kill()
            p.wait()
            raise
        return {**counts, "exit_code": p.wait(), "wall_s": wall}
    if not (sys.platform.startswith("linux") and shutil.which("perf")):
        raise CounterError("no exact counter here: needs macOS, or Linux with the perf tool")
    with tempfile.NamedTemporaryFile("r") as f:
        t0 = time.perf_counter()
        p = subprocess.run(["perf", "stat", "-x,", "-e", "instructions,cycles", "-o", f.name, "--", *argv],
                           stdout=stdout, timeout=timeout_s, **popen)
        wall = time.perf_counter() - t0
        return {**_checked(parse_perf(f.read()), "perf"), "exit_code": p.returncode, "wall_s": wall}
