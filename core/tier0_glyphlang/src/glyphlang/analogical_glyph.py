"""Tier 0 canonical, falsifiable cross-domain analogy contract (GL-HONEST-06)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from glyphlang.hashing import canonical_sha256

MIN_MAPPED_VARIABLES = 2
MIN_FALSIFIER_CHARS = 16


class AnalogicalGlyphError(ValueError):
    """Raised when a proposed analogy fails GL-HONEST-06 structural validation."""


@dataclass(frozen=True, slots=True)
class AnalogicalGlyph:
    """Canonical representation of a falsifiable cross-domain structural isomorphism."""

    source_domain: str
    target_domain: str
    shared_invariant: str
    variable_map: tuple[tuple[str, str], ...]
    falsifier: str

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "falsifier": self.falsifier,
            "shared_invariant": self.shared_invariant,
            "source_domain": self.source_domain,
            "target_domain": self.target_domain,
            "variable_map": [[src, dst] for src, dst in self.variable_map],
        }

    def digest(self) -> str:
        return canonical_sha256(self.to_canonical_dict())


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise AnalogicalGlyphError(f"{field_name} must be a string")
    cleaned = " ".join(value.strip().split())
    if not cleaned:
        raise AnalogicalGlyphError(f"{field_name} must be non-empty")
    return cleaned


def validate_analogical_glyph(payload: Mapping[str, Any]) -> AnalogicalGlyph:
    """Parse and validate an AnalogicalGlyph under GL-HONEST-06 rules."""
    if not isinstance(payload, Mapping):
        raise AnalogicalGlyphError("payload must be a mapping")

    source_domain = _require_non_empty_str(payload.get("source_domain"), "source_domain")
    target_domain = _require_non_empty_str(payload.get("target_domain"), "target_domain")

    if source_domain.lower() == target_domain.lower():
        raise AnalogicalGlyphError(
            "source_domain and target_domain must be distinct (cross-domain required)"
        )

    shared_invariant = _require_non_empty_str(
        payload.get("shared_invariant"), "shared_invariant"
    )
    falsifier = _require_non_empty_str(payload.get("falsifier"), "falsifier")

    if len(falsifier) < MIN_FALSIFIER_CHARS:
        raise AnalogicalGlyphError(
            f"falsifier too short ({len(falsifier)} < {MIN_FALSIFIER_CHARS} chars)"
        )
    if falsifier.lower() == shared_invariant.lower():
        raise AnalogicalGlyphError("falsifier cannot simply repeat shared_invariant")

    raw_map = payload.get("variable_map")
    if not isinstance(raw_map, (list, tuple)):
        raise AnalogicalGlyphError("variable_map must be a list or tuple of [src, dst] pairs")

    parsed_pairs: list[tuple[str, str]] = []
    seen_sources: dict[str, str] = {}
    seen_targets: dict[str, str] = {}

    for idx, entry in enumerate(raw_map):
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise AnalogicalGlyphError(f"variable_map[{idx}] must be a 2-element pair")
        src = _require_non_empty_str(entry[0], f"variable_map[{idx}][0]")
        dst = _require_non_empty_str(entry[1], f"variable_map[{idx}][1]")

        src_key, dst_key = src.lower(), dst.lower()
        if src_key in seen_sources:
            raise AnalogicalGlyphError(f"duplicate source variable in variable_map: {src}")
        if dst_key in seen_targets:
            raise AnalogicalGlyphError(f"duplicate target variable in variable_map: {dst}")

        seen_sources[src_key] = src
        seen_targets[dst_key] = dst
        parsed_pairs.append((src, dst))

    if len(parsed_pairs) < MIN_MAPPED_VARIABLES:
        raise AnalogicalGlyphError(
            f"variable_map requires at least {MIN_MAPPED_VARIABLES} distinct pairs"
        )

    canonical_pairs = tuple(
        sorted(parsed_pairs, key=lambda pair: (pair[0].lower(), pair[1].lower()))
    )

    return AnalogicalGlyph(
        source_domain=source_domain,
        target_domain=target_domain,
        shared_invariant=shared_invariant,
        variable_map=canonical_pairs,
        falsifier=falsifier,
    )
