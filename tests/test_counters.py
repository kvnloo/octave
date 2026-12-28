import os
import subprocess
import sys
import time
import unittest

from octave.counters import CounterError, count_command, delta, parse_perf, read_pid

MAC = sys.platform == "darwin"
LOOP = "sum(range({}))"      # one C loop: the interpreter's own bytecode loop wobbles by 10%


class ParseTests(unittest.TestCase):
    def test_perf_output_with_modifiers_and_missing_counts(self):
        text = ("# started on Sun\n\n1234,,instructions:u,99,100.00,,\n<not counted>,,cycles,0,0.00,,\n"
                "<not supported>,,energy,0,0.00,,\n")
        self.assertEqual(parse_perf(text), {"instructions": 1234})  # absent, never 0

    def test_delta_subtracts_work_keeps_levels_and_refuses_another_process(self):
        a = {"instructions": 10, "cycles": 5, "peak_bytes": 900}
        b = {"instructions": 25, "cycles": 9, "peak_bytes": 1000}
        self.assertEqual(delta(a, b), {"instructions": 15, "cycles": 4, "peak_bytes": 1000})
        with self.assertRaises(CounterError):
            delta(b, a)


@unittest.skipUnless(MAC, "proc_pid_rusage is macOS only")
class MacTests(unittest.TestCase):
    def test_count_follows_the_work_not_the_clock(self):
        def n(k):
            return count_command([sys.executable, "-S", "-c", LOOP.format(k)])["instructions"]
        base, one, two = n(0), n(4_000_000), n(8_000_000)
        self.assertAlmostEqual((two - base) / (one - base), 2.0, delta=0.05)
        slept = count_command([sys.executable, "-S", "-c", "import time; time.sleep(.3)"])
        self.assertGreater(slept["wall_s"], 0.3)
        self.assertLess(slept["instructions"], one)

    def test_live_process_and_exit_code(self):
        before = read_pid(os.getpid())
        sum(range(100_000))
        self.assertGreater(delta(before, read_pid(os.getpid()))["instructions"], 0)
        self.assertEqual(count_command([sys.executable, "-c", "raise SystemExit(3)"])["exit_code"], 3)

    def test_cpu_time_is_in_nanoseconds(self):
        before, start = read_pid(os.getpid()), time.process_time_ns()
        sum(range(8_000_000))
        spent = time.process_time_ns() - start
        self.assertAlmostEqual(delta(before, read_pid(os.getpid()))["cpu_ns"] / spent, 1.0, delta=0.1)

    def test_refusals(self):
        p = subprocess.Popen([sys.executable, "-c", ""])
        p.wait()
        with self.assertRaises(CounterError):
            read_pid(p.pid)
        with self.assertRaises(subprocess.TimeoutExpired):
            count_command([sys.executable, "-c", "import time; time.sleep(9)"], timeout_s=0.2)
        with self.assertRaises(OSError):
            count_command(["/no/such/program"])


if __name__ == "__main__":
    unittest.main()
