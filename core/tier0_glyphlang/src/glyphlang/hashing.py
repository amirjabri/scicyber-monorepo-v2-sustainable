"""Tier 0 order-invariant serialization and hashing (pure stdlib)."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, TypeVar

T = TypeVar("T")


def stable_set(items: Iterable[T]) -> tuple[T, ...]:
    """Return deduplicated items in deterministic sorted order across hash seeds."""
    seen: dict[str, T] = {}
    for item in items:
        key = canonical_json(item)
        if key not in seen:
            seen[key] = item
    return tuple(seen[k] for k in sorted(seen.keys()))


def _normalize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _normalize(obj[k]) for k in sorted(obj.keys(), key=str)}
    if isinstance(obj, (list, tuple)):
        return [_normalize(x) for x in obj]
    if isinstance(obj, float):
        if obj == 0.0:
            return 0.0
        return round(obj, 12)
    return obj


def canonical_json(payload: Any) -> str:
    """Serialize payload into canonical, whitespace-free, sorted-key JSON."""
    normalized = _normalize(payload)
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def canonical_sha256(payload: Any) -> str:
    """Return deterministic SHA-256 hex digest for any JSON-serializable payload."""
    raw = canonical_json(payload).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
