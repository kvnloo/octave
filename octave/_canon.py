"""Canonical JSON, identifier and number hygiene shared by reducer and split modules (internal)."""
from __future__ import annotations

import hashlib
import json
import math
import unicodedata


def canon_json(obj) -> str:
    """Deterministic JSON: sorted keys, compact, ASCII, no NaN/Infinity."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_id(value, what: str) -> str:
    """Identifiers are non-empty, NFC-normalized, without surrounding whitespace. Case is preserved."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what} must be a non-empty string")
    if value != value.strip():
        raise ValueError(f"{what} has surrounding whitespace")
    if unicodedata.normalize("NFC", value) != value:
        raise ValueError(f"{what} is not NFC-normalized")
    return value


def norm_num(value, what: str) -> float:
    """A finite real as float. Rejects bool, non-numbers, non-finite values and ints that float cannot hold."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a real number")
    if isinstance(value, int) and abs(value) > 2 ** 53:
        raise ValueError(f"{what} is too large to represent exactly")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{what} must be finite")
    return 0.0 if f == 0.0 else f  # -0.0 -> 0.0
