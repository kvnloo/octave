"""Explicit evaluation splits and leak-proof disjointness.

``EvalSplit`` is a dataset axis independent of the ``tier_s``/``tier_b`` evaluation tiers used by guards.

* ``train``   the search loop may optimize against it.
* ``val``     held out for model selection; still usable by the search loop.
* ``cert``    reserved for budgeted one-shot certification (``OctaveEngine.certify``); never optimized on.
* ``sealed``  never evaluated by octave at all.

Manifests list ``(item_id, group_id)`` pairs. Two splits must share neither an item nor a source group:
a group overlap leaks even when item ids differ, and an item overlap leaks even when groups were mislabeled,
so both are checked.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Sequence

from ._canon import canon_json, check_id, sha256_text


class SplitPolicyError(ValueError):
    """A split declaration or use violates the evaluation-split policy."""


class EvalSplit(enum.StrEnum):
    TRAIN = "train"
    VAL = "val"
    CERT = "cert"
    SEALED = "sealed"


OPTIMIZABLE = (EvalSplit.TRAIN, EvalSplit.VAL)


@dataclass(frozen=True, slots=True)
class SplitManifest:
    split: EvalSplit
    item_ids: tuple[str, ...]
    group_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "split", EvalSplit(self.split))
        except ValueError:
            raise SplitPolicyError("unknown split") from None
        items, groups = tuple(self.item_ids), tuple(self.group_ids)
        if not items or len(items) != len(groups):
            raise SplitPolicyError("manifest needs equal, non-zero numbers of item ids and group ids")
        try:
            for i in items:
                check_id(i, "item id")
            for g in groups:
                check_id(g, "group id")
        except ValueError as e:
            raise SplitPolicyError(str(e)) from None
        if len(set(items)) != len(items):
            raise SplitPolicyError("duplicate item id within a split")
        object.__setattr__(self, "item_ids", items)
        object.__setattr__(self, "group_ids", groups)

    def pairs(self) -> tuple[tuple[str, str], ...]:
        return tuple(sorted(zip(self.item_ids, self.group_ids)))   # never sort the two arrays independently

    @property
    def digest(self) -> str:
        return sha256_text(canon_json({"split": self.split.value, "pairs": [list(p) for p in self.pairs()]}))


def verify_disjoint(manifests: Sequence[SplitManifest], required: Sequence[EvalSplit] = ()) -> None:
    """Fail closed on a duplicate split, a missing required split, or any shared item/group across splits."""
    seen: dict[EvalSplit, SplitManifest] = {}
    for m in manifests:
        if not isinstance(m, SplitManifest):
            raise SplitPolicyError("not a SplitManifest")
        if m.split in seen:
            raise SplitPolicyError(f"duplicate manifest for split {m.split.value}")
        seen[m.split] = m
    for r in required:
        if EvalSplit(r) not in seen:
            raise SplitPolicyError(f"missing manifest for split {EvalSplit(r).value}")
    ms = list(seen.values())
    for i, a in enumerate(ms):
        for b in ms[i + 1:]:
            if set(a.item_ids) & set(b.item_ids):
                raise SplitPolicyError(f"splits {a.split.value} and {b.split.value} share item ids")
            if set(a.group_ids) & set(b.group_ids):
                raise SplitPolicyError(f"splits {a.split.value} and {b.split.value} share source groups")


@dataclass(frozen=True, slots=True)
class SplitPlan:
    """The split an evaluation runs on (``split``), under ``tier``, plus every declared manifest."""
    tier: str
    split: EvalSplit
    manifests: tuple[SplitManifest, ...]

    def __post_init__(self) -> None:
        if self.tier not in ("tier_s", "tier_b"):
            raise SplitPolicyError("tier must be tier_s or tier_b")
        object.__setattr__(self, "split", EvalSplit(self.split))
        object.__setattr__(self, "manifests", tuple(self.manifests))
        verify_disjoint(self.manifests, required=(self.split,))

    def manifest(self, split: EvalSplit | None = None) -> SplitManifest:
        want = EvalSplit(split or self.split)
        for m in self.manifests:
            if m.split == want:
                return m
        raise SplitPolicyError(f"no manifest for split {want.value}")

    @property
    def manifest_digest(self) -> str:
        return self.manifest().digest
