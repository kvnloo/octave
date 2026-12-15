"""Trusted metric reduction: the host, not the target, computes summary metrics from raw observations.

* :class:`RawObservation`  one item's raw values (``item_id``, ``group_id``, ``values``).
* :class:`ReducerSpec`     a host-owned, versioned, pure reducer plus the exact metric keys it must emit.
* :func:`raw_digest`       canonical SHA-256 over the raw observations.
* :func:`reduce_metrics`   run the reducer; any anomaly raises :class:`ReducerError` (never a fallback).
* :func:`sign_fixture` / :func:`verify_fixture` / :func:`verify_reducer_fixture`  digest-signed replay fixtures
  that pin a reducer's behaviour on known raw rows.

A digest proves consistency, not provenance: a target that fabricates raw observations is only stopped by
trusted collection or independent verification. What this module does stop is a target reporting summary
numbers that do not follow from the raw data it recorded.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from ._canon import canon_json, check_id, norm_num, sha256_text


class ReducerError(ValueError):
    """Raw observations or a reducer result are unusable. Always fail closed."""


@dataclass(frozen=True, slots=True)
class RawObservation:
    item_id: str
    group_id: str
    values: Mapping[str, float]

    def __post_init__(self) -> None:
        try:
            check_id(self.item_id, "item_id")
            check_id(self.group_id, "group_id")
            if not isinstance(self.values, Mapping) or not self.values:
                raise ValueError("values must be a non-empty mapping")
            snap = {check_id(k, "value key"): norm_num(v, f"value {k!r}") for k, v in self.values.items()}
        except ValueError as e:
            raise ReducerError(str(e)) from None
        object.__setattr__(self, "values", MappingProxyType(dict(sorted(snap.items()))))

    def to_dict(self) -> dict:
        return {"item_id": self.item_id, "group_id": self.group_id, "values": dict(self.values)}

    @classmethod
    def from_dict(cls, d) -> "RawObservation":
        if not isinstance(d, Mapping) or set(d) != {"item_id", "group_id", "values"}:
            raise ReducerError("malformed raw observation")
        return cls(d["item_id"], d["group_id"], d["values"])


MetricReducer = Callable[[Sequence[RawObservation]], Mapping[str, float]]


@dataclass(frozen=True, slots=True)
class ReducerSpec:
    """``id`` is a stable versioned name chosen by the host (bump it when ``fn`` changes)."""
    id: str
    keys: frozenset
    fn: MetricReducer
    value_key: str | None = None   # when set, Measurement.value must equal this reduced metric exactly

    def __post_init__(self) -> None:
        check_id(self.id, "reducer id")
        keys = frozenset(self.keys)
        if not keys or not all(isinstance(k, str) and k for k in keys):
            raise ReducerError("reducer must declare a non-empty set of metric keys")
        if not callable(self.fn):
            raise ReducerError("reducer fn must be callable")
        if self.value_key is not None and self.value_key not in keys:
            raise ReducerError("value_key must be one of the declared keys")
        object.__setattr__(self, "keys", keys)

    def identity(self) -> str:
        return sha256_text(canon_json({"id": self.id, "keys": sorted(self.keys), "value_key": self.value_key}))


def _sorted_unique(obs: Sequence[RawObservation]) -> tuple[RawObservation, ...]:
    if not obs or not all(isinstance(o, RawObservation) for o in obs):
        raise ReducerError("raw observations missing or malformed")
    ordered = tuple(sorted(obs, key=lambda o: o.item_id))
    ids = [o.item_id for o in ordered]
    if len(set(ids)) != len(ids):
        raise ReducerError("duplicate item_id in raw observations")
    return ordered


def raw_digest(obs: Sequence[RawObservation]) -> str:
    return sha256_text(canon_json([o.to_dict() for o in _sorted_unique(obs)]))


def reduce_metrics(obs: Sequence[RawObservation], reducer: ReducerSpec) -> dict[str, float]:
    """Run the host reducer over item-sorted observations. Output keys must equal ``reducer.keys`` exactly."""
    ordered = _sorted_unique(obs)
    try:
        out = reducer.fn(ordered)
    except Exception as e:
        raise ReducerError(f"reducer raised {type(e).__name__}") from None
    if not isinstance(out, Mapping):
        raise ReducerError("reducer must return a mapping")
    if set(out) != set(reducer.keys):
        raise ReducerError("reducer output keys differ from the declared keys")
    try:
        return {k: norm_num(out[k], f"metric {k!r}") for k in sorted(out)}
    except ValueError as e:
        raise ReducerError(str(e)) from None


# ------------------------------------------------------------ signed replay fixtures
def sign_fixture(payload: Mapping[str, Any]) -> str:
    """SHA-256 over the canonical JSON of every key except ``"signature"``. Raises ``ValueError`` if not canonical."""
    if not isinstance(payload, Mapping):
        raise ValueError("fixture payload must be a mapping")
    try:
        return sha256_text(canon_json({k: v for k, v in payload.items() if k != "signature"}))
    except (TypeError, ValueError) as e:
        raise ValueError(f"fixture is not canonical JSON: {e}") from None


def verify_fixture(payload: Mapping[str, Any]) -> bool:
    """True only when ``payload["signature"]`` equals :func:`sign_fixture`. Any anomaly is ``False``.

    The signature is an unkeyed digest: it detects an edited fixture, not who wrote it.
    """
    try:
        sig = payload["signature"]
        return isinstance(sig, str) and sig == sign_fixture(payload)
    except (KeyError, TypeError, ValueError):
        return False


def verify_reducer_fixture(reducer: ReducerSpec, fixture: Mapping[str, Any], *, rtol: float = 0.0,
                           atol: float = 0.0) -> dict[str, float]:
    """Replay a signed fixture ``{reducer_id, reducer_identity, raw, expected, signature}`` through ``reducer``.

    Fails closed with :class:`ReducerError` on a bad signature, a different reducer id or identity, raw rows that
    fail validation, a reduction error, a different key set, or any metric off by more than
    ``atol + rtol * |expected|``. Returns the reduced metrics on success.
    """
    if not isinstance(reducer, ReducerSpec):
        raise ReducerError("reducer must be a ReducerSpec")
    try:
        rtol, atol = norm_num(rtol, "rtol"), norm_num(atol, "atol")
    except ValueError as e:
        raise ReducerError(str(e)) from None
    if rtol < 0 or atol < 0:
        raise ReducerError("tolerances must be >= 0")
    if not isinstance(fixture, Mapping) or not verify_fixture(fixture):
        raise ReducerError("fixture signature is invalid")
    if set(fixture) != {"reducer_id", "reducer_identity", "raw", "expected", "signature"}:
        raise ReducerError("fixture has missing or unexpected fields")
    if fixture["reducer_id"] != reducer.id:
        raise ReducerError("fixture reducer_id differs from the reducer")
    if fixture["reducer_identity"] != reducer.identity():
        raise ReducerError("fixture reducer_identity differs from the reducer")
    raw = fixture["raw"]
    if not isinstance(raw, (list, tuple)):
        raise ReducerError("fixture raw must be a list of observations")
    got = reduce_metrics([RawObservation.from_dict(r) for r in raw], reducer)
    expected = fixture["expected"]
    if not isinstance(expected, Mapping) or set(expected) != set(got):
        raise ReducerError("fixture expected keys differ from the reducer output")
    for k in sorted(got):
        try:
            e = norm_num(expected[k], f"expected {k!r}")
        except ValueError as err:
            raise ReducerError(str(err)) from None
        if abs(got[k] - e) > atol + rtol * abs(e):
            raise ReducerError(f"metric {k!r} deviates from the fixture: {got[k]!r} vs {e!r}")
    return got
