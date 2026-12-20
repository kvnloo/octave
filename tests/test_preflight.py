import time
import unittest
from unittest.mock import patch

from octave import (CanaryCase, PreflightCanaryError, PreflightGate, PreflightReport, run_preflight)


def good_gate(name="parity", budget_s=5.0):
    """A genuine verifier: passes sane input, fails broken input."""
    def verify(x):
        return x % 2 == 0
    return PreflightGate(
        name, lambda: verify(4),
        (CanaryCase("good", lambda: verify(2), True), CanaryCase("bad", lambda: verify(3), False)), budget_s)


class PreflightTests(unittest.TestCase):
    def test_all_pass(self):
        rep = run_preflight([good_gate("a"), good_gate("b")])
        self.assertTrue(rep.passed)
        self.assertTrue(all(o.passed and o.canary_ok and o.check_result is True for o in rep.outcomes))
        self.assertIs(rep.require(), rep)

    def test_honest_failure_is_not_a_broken_verifier(self):
        g = PreflightGate("g", lambda: False, (CanaryCase("p", lambda: True, True), CanaryCase("n", lambda: False, False)))
        rep = run_preflight([g])
        o = rep.outcomes[0]
        self.assertEqual((rep.passed, o.passed, o.canary_ok, o.check_result), (False, False, True, False))
        with self.assertRaises(RuntimeError) as cm:
            rep.require()
        self.assertNotIsInstance(cm.exception, PreflightCanaryError)

    def test_constant_pass_guard_caught_by_negative_canary(self):
        ran = []
        def always_true():
            ran.append("target")
            return True
        g = PreflightGate("lazy", always_true, (CanaryCase("p", lambda: True, True),
                                                CanaryCase("n", lambda: True, False)))   # n should have failed
        rep = run_preflight([g])
        o = rep.outcomes[0]
        self.assertFalse(rep.passed)
        self.assertFalse(o.canary_ok)
        self.assertFalse(o.passed)
        self.assertIsNone(o.check_result)
        self.assertEqual(ran, [])                      # target never trusted after a broken canary
        with self.assertRaises(PreflightCanaryError):
            rep.require()

    def test_constant_fail_verifier_caught_by_positive_canary(self):
        g = PreflightGate("deaf", lambda: True, (CanaryCase("p", lambda: False, True), CanaryCase("n", lambda: False, False)))
        self.assertFalse(run_preflight([g]).outcomes[0].canary_ok)

    def test_canary_exception_and_non_bool(self):
        def boom():
            raise OSError("x")
        for bad in (boom, lambda: 1, lambda: None):
            g = PreflightGate("g", lambda: True, (CanaryCase("p", bad, True), CanaryCase("n", lambda: False, False)))
            o = run_preflight([g]).outcomes[0]
            self.assertFalse(o.canary_ok)
            self.assertFalse(o.passed)

    def test_check_exception_or_non_bool_fails(self):
        for bad in (lambda: 1 / 0, lambda: "yes"):
            g = PreflightGate("g", bad, (CanaryCase("p", lambda: True, True), CanaryCase("n", lambda: False, False)))
            o = run_preflight([g]).outcomes[0]
            self.assertFalse(o.passed)
            self.assertFalse(o.canary_ok)

    def test_budget_overrun_fails(self):
        def slow():
            time.sleep(0.05)
            return True
        g = PreflightGate("slow", slow, (CanaryCase("p", lambda: True, True), CanaryCase("n", lambda: False, False)),
                          budget_s=0.01)
        o = run_preflight([g]).outcomes[0]
        self.assertFalse(o.passed)
        self.assertFalse(o.canary_ok)
        self.assertTrue(any("budget" in r for r in o.reasons))

    def test_total_budget_exhaustion_fails_remaining_gates(self):
        def slow():
            time.sleep(0.05)
            return True
        g1 = PreflightGate("slow", slow, (CanaryCase("p", lambda: True, True), CanaryCase("n", lambda: False, False)), 5.0)
        rep = run_preflight([g1, good_gate("later")], total_budget_s=0.01)
        self.assertFalse(rep.passed)
        self.assertTrue(all(not o.passed for o in rep.outcomes))
        self.assertTrue(any("total budget" in r for o in rep.outcomes for r in o.reasons))

    def test_does_not_start_checks_after_either_budget_expires(self):
        for gate_budget, total_budget in ((1, 10), (10, 1)):
            with self.subTest(gate_budget=gate_budget):
                now = 0.0
                calls = []

                def slow():
                    nonlocal now
                    now = 2.0
                    return True

                def observe():
                    calls.append("unexpected call")
                    return False

                g = PreflightGate("g", observe, (CanaryCase("slow", slow, True),
                                                CanaryCase("later", observe, False)), gate_budget)
                with patch("octave.preflight.time.monotonic", side_effect=lambda: now):
                    rep = run_preflight([g], total_budget_s=total_budget)
                self.assertFalse(rep.passed)
                self.assertEqual(calls, [])

    def test_declaration_is_fail_closed(self):
        p, n = CanaryCase("p", lambda: True, True), CanaryCase("n", lambda: False, False)
        for canaries in ((), (p,), (n,), (p, "n")):
            with self.assertRaises(PreflightCanaryError):
                PreflightGate("g", lambda: True, canaries)
        for kw in ({"budget_s": 0}, {"budget_s": float("nan")}, {"budget_s": True}):
            with self.assertRaises(PreflightCanaryError):
                PreflightGate("g", lambda: True, (p, n), **kw)
        with self.assertRaises(PreflightCanaryError):
            PreflightGate(" ", lambda: True, (p, n))
        with self.assertRaises(PreflightCanaryError):
            CanaryCase("c", lambda: True, 1)
        with self.assertRaises(PreflightCanaryError):
            CanaryCase("c", None, True)

    def test_run_arguments_fail_closed(self):
        for bad in ([], "abc", [good_gate("a"), good_gate("a")], [object()]):
            with self.assertRaises(PreflightCanaryError):
                run_preflight(bad)
        for t in (0, -1, float("inf"), True):
            with self.assertRaises(PreflightCanaryError):
                run_preflight([good_gate()], total_budget_s=t)

    def test_report_type(self):
        self.assertIsInstance(run_preflight([good_gate()]), PreflightReport)


if __name__ == "__main__":
    unittest.main()
