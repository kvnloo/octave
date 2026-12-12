import unittest

from octave.reducer import RawObservation, ReducerError, ReducerSpec, raw_digest, reduce_metrics
from octave.splits import EvalSplit, SplitManifest, SplitPlan, SplitPolicyError, verify_disjoint


def ob(i, g="g", **v):
    return RawObservation(i, g, v or {"x": 1.0})


def mean_x(obs):
    return {"mean_x": sum(o.values["x"] for o in obs) / len(obs)}


MEAN = ReducerSpec("mean-v1", frozenset({"mean_x"}), mean_x)


class ReducerTests(unittest.TestCase):
    def test_digest_is_order_independent_and_zero_normalized(self):
        a = [ob("a", x=0.0), ob("b", x=2.0)]
        b = [ob("b", x=2.0), ob("a", x=-0.0)]
        self.assertEqual(raw_digest(a), raw_digest(b))
        self.assertNotEqual(raw_digest(a), raw_digest([ob("a", x=0.0), ob("b", x=3.0)]))

    def test_reduce_exact(self):
        self.assertEqual(reduce_metrics([ob("a", x=1.0), ob("b", x=2.0)], MEAN), {"mean_x": 1.5})

    def test_bad_inputs_fail_closed(self):
        for bad in ({"x": float("nan")}, {"x": float("inf")}, {"x": True}, {"x": "1"}, {"x": 2 ** 60}, {}):
            with self.assertRaises(ReducerError):
                RawObservation("a", "g", bad)
        for i in ("", " a", "a ", "é"):
            with self.assertRaises(ReducerError):
                RawObservation(i, "g", {"x": 1})
        with self.assertRaises(ReducerError):
            reduce_metrics([], MEAN)
        with self.assertRaises(ReducerError):
            reduce_metrics([ob("a"), ob("a")], MEAN)

    def test_reducer_misbehaviour_fails_closed(self):
        def boom(o):
            raise RuntimeError("x")
        cases = {"raises": boom, "not-mapping": lambda o: 3, "missing": lambda o: {},
                 "extra": lambda o: {"mean_x": 1.0, "y": 2.0}, "nan": lambda o: {"mean_x": float("nan")},
                 "bool": lambda o: {"mean_x": True}}
        for name, fn in cases.items():
            with self.subTest(name), self.assertRaises(ReducerError):
                reduce_metrics([ob("a")], ReducerSpec("r", frozenset({"mean_x"}), fn))

    def test_reducer_cannot_mutate_inputs(self):
        def mut(o):
            o[0].values["x"] = 9.0
            return {"mean_x": 1.0}
        with self.assertRaises(ReducerError):
            reduce_metrics([ob("a")], ReducerSpec("r", frozenset({"mean_x"}), mut))

    def test_identity_changes_with_id_and_keys(self):
        other = ReducerSpec("mean-v2", frozenset({"mean_x"}), mean_x)
        self.assertNotEqual(MEAN.identity(), other.identity())
        with self.assertRaises(ReducerError):
            ReducerSpec("r", frozenset({"k"}), mean_x, value_key="nope")


def man(split, items, groups):
    return SplitManifest(split, tuple(items), tuple(groups))


class SplitTests(unittest.TestCase):
    def test_disjoint_ok_and_digest_stable(self):
        a = man("train", ["i1", "i2"], ["g1", "g1"])
        b = man("cert", ["i3"], ["g2"])
        verify_disjoint([a, b])
        self.assertEqual(man("train", ["i2", "i1"], ["g1", "g1"]).digest, a.digest)
        self.assertNotEqual(man("train", ["i1", "i2"], ["g1", "g2"]).digest, man("train", ["i1", "i2"], ["g2", "g1"]).digest)

    def test_item_or_group_overlap_fails(self):
        a = man("train", ["i1"], ["g1"])
        with self.assertRaises(SplitPolicyError):
            verify_disjoint([a, man("val", ["i1"], ["g2"])])
        with self.assertRaises(SplitPolicyError):
            verify_disjoint([a, man("sealed", ["i9"], ["g1"])])   # leak via group only

    def test_malformed_manifests(self):
        for args in ((["i1", "i1"], ["g", "g"]), ([], []), (["i"], ["g", "h"]), ([" i"], ["g"]), ([""], ["g"])):
            with self.assertRaises(SplitPolicyError):
                man("train", *args)
        with self.assertRaises(SplitPolicyError):
            man("bogus", ["i"], ["g"])
        with self.assertRaises(SplitPolicyError):
            verify_disjoint([man("train", ["a"], ["x"]), man("train", ["b"], ["y"])])
        with self.assertRaises(SplitPolicyError):
            verify_disjoint([man("train", ["a"], ["x"])], required=[EvalSplit.CERT])

    def test_plan_validates(self):
        t, c = man("train", ["a"], ["x"]), man("cert", ["b"], ["y"])
        self.assertEqual(SplitPlan("tier_b", "train", (t, c)).manifest_digest, t.digest)
        with self.assertRaises(SplitPolicyError):
            SplitPlan("tier_b", "val", (t, c))
        with self.assertRaises(SplitPolicyError):
            SplitPlan("tier_x", "train", (t, c))
        with self.assertRaises(SplitPolicyError):
            SplitPlan("tier_b", "train", (t, man("cert", ["a"], ["y"])))


if __name__ == "__main__":
    unittest.main()
