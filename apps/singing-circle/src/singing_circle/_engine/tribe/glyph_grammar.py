"""Tier 2 Tier 1-3 glyph grammar: cycle discovery, sealing, evolution, lexicon.

The module composes Tier-0 canonical hashing (``glyphlang.protocol``),
Tier-2 ``TrustGraph`` spectral cohesion and ``interleaving`` metrics.  It is
pure standard library + Tiers 0-1, deterministic, and never touches global
randomness or wall clocks.  All dynamical steps take an explicit positive
``dt``.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from singing_circle.daykeeper.protocol import canonical_json_bytes, canonical_sha256

from .contracts import (
    ENVIRONMENT_SEAT,
    SEAT_COUNT,
    PerceptualFrame,
    RitualPhase,
    SeatSignal,
)
from .interleaving import InterleavingResult, evaluate_interleaving
from .trust_graph import TrustGraph

TWO_PI = 2.0 * math.pi
LEXICON_SCHEMA = "scicyber.lexicon.v1"
DEFAULT_LIGATURE_CONTRACTION = 0.82
DEFAULT_INERTIA_ETA = 0.4
DEFAULT_VITALITY_FLOOR = 0.05
SEAT_GLYPH_PREFIX = "seat_"


def _finite(name: str, value: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _unit(name: str, value: float) -> float:
    number = _finite(name, value)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    return number


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else min(value, high)


def _clamp01(value: float) -> float:
    return _clamp(_finite("value", value), 0.0, 1.0)


def _nonneg_int(name: str, value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _pos_int(name: str, value: int) -> int:
    number = _nonneg_int(name, value)
    if number < 1:
        raise ValueError(f"{name} must be >= 1")
    return number


def _nonempty_str(name: str, value: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _bool(name: str, value: bool) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")
    return value


@dataclass(frozen=True)
class Tier1Glyph:
    """A morpheme glyph in the evolving lexicon."""

    glyph_id: str
    basin_index: int = 0
    pos_xy: tuple[float, float] = (0.0, 0.0)
    base_radius: float = 0.25
    fold_p: float = 0.0
    chirality: int = 1
    radial_freq: float = 1.0
    prosody_curve: tuple[float, ...] = ()
    crystallinity: float = 0.0
    env_filigree: float = 0.0
    vitality_q: float = 1.0
    generation: int = 0
    anchor_seat: int = 0

    def __post_init__(self) -> None:
        _nonempty_str("glyph_id", self.glyph_id)
        _nonneg_int("basin_index", self.basin_index)
        position = tuple(
            _finite(f"pos_xy[{index}]", value)
            for index, value in enumerate(self.pos_xy)
        )
        if len(position) != 2:
            raise ValueError("pos_xy must have exactly two components")
        object.__setattr__(self, "pos_xy", (position[0], position[1]))
        radius = _finite("base_radius", self.base_radius)
        if radius < 0.0:
            raise ValueError("base_radius must be non-negative")
        object.__setattr__(self, "base_radius", radius)
        object.__setattr__(self, "fold_p", _finite("fold_p", self.fold_p))
        if not isinstance(self.chirality, int) or isinstance(self.chirality, bool):
            raise TypeError("chirality must be an integer in {-1, 1}")
        if self.chirality not in (-1, 1):
            raise ValueError("chirality must be -1 or 1")
        freq = _finite("radial_freq", self.radial_freq)
        if freq <= 0.0:
            raise ValueError("radial_freq must be positive")
        object.__setattr__(self, "radial_freq", freq)
        curve = tuple(
            _finite(f"prosody_curve[{index}]", value)
            for index, value in enumerate(self.prosody_curve)
        )
        object.__setattr__(self, "prosody_curve", curve)
        object.__setattr__(self, "crystallinity", _unit("crystallinity", self.crystallinity))
        object.__setattr__(self, "env_filigree", _unit("env_filigree", self.env_filigree))
        object.__setattr__(self, "vitality_q", _unit("vitality_q", self.vitality_q))
        _nonneg_int("generation", self.generation)
        if not isinstance(self.anchor_seat, int) or isinstance(self.anchor_seat, bool):
            raise TypeError("anchor_seat must be an integer in 0..6")
        if not 0 <= self.anchor_seat < SEAT_COUNT:
            raise ValueError("anchor_seat must be in 0..6")


@dataclass(frozen=True)
class Tier2Bridge:
    """A braid/ligature verb bridging two glyphs."""

    src_id: str
    dst_id: str
    weight: float = 1.0
    strand_count: int = 1
    echo_lag_s: float = 0.0
    twist_rate: float = 0.0
    contracted_factor: float = 1.0
    generations_reinforced: int = 0

    def __post_init__(self) -> None:
        _nonempty_str("src_id", self.src_id)
        _nonempty_str("dst_id", self.dst_id)
        if self.src_id == self.dst_id:
            raise ValueError("a bridge must connect two distinct glyphs")
        weight = _finite("weight", self.weight)
        if weight < 0.0:
            raise ValueError("weight must be non-negative")
        object.__setattr__(self, "weight", weight)
        _pos_int("strand_count", self.strand_count)
        lag = _finite("echo_lag_s", self.echo_lag_s)
        if lag < 0.0:
            raise ValueError("echo_lag_s must be non-negative")
        object.__setattr__(self, "echo_lag_s", lag)
        object.__setattr__(self, "twist_rate", _finite("twist_rate", self.twist_rate))
        factor = _finite("contracted_factor", self.contracted_factor)
        if not 0.0 < factor <= 1.0:
            raise ValueError("contracted_factor must be in (0, 1]")
        object.__setattr__(self, "contracted_factor", factor)
        _nonneg_int("generations_reinforced", self.generations_reinforced)


@dataclass(frozen=True)
class Tier3Myth:
    """A sealed star-polygon myth cycle."""

    cycle_ids: tuple[str, ...]
    winding_q: int = 1
    generation: int = 0
    parent_hash: str = ""
    seal_sha256: str = ""
    cohesion_lambda2: float = 0.0
    entropy_h: float = 0.0
    crystallinity: float = 0.0
    active: bool = True

    def __post_init__(self) -> None:
        cycle = tuple(self.cycle_ids)
        if len(cycle) < 3:
            raise ValueError("a myth cycle needs at least three glyphs")
        if any(not isinstance(item, str) or not item for item in cycle):
            raise ValueError("cycle_ids must contain non-empty strings")
        if len(set(cycle)) != len(cycle):
            raise ValueError("cycle_ids must be a simple cycle")
        object.__setattr__(self, "cycle_ids", cycle)
        _pos_int("winding_q", self.winding_q)
        _nonneg_int("generation", self.generation)
        if not isinstance(self.parent_hash, str):
            raise TypeError("parent_hash must be a string")
        if not isinstance(self.seal_sha256, str):
            raise TypeError("seal_sha256 must be a string")
        cohesion = _finite("cohesion_lambda2", self.cohesion_lambda2)
        if cohesion < 0.0:
            raise ValueError("cohesion_lambda2 must be non-negative")
        object.__setattr__(self, "cohesion_lambda2", cohesion)
        object.__setattr__(self, "entropy_h", _unit("entropy_h", self.entropy_h))
        object.__setattr__(self, "crystallinity", _unit("crystallinity", self.crystallinity))
        _bool("active", self.active)


@dataclass(frozen=True)
class GlyphGrammarFrame:
    """One deterministic snapshot of the Tier 1-3 glyph grammar."""

    glyphs: tuple[Tier1Glyph, ...] = ()
    bridges: tuple[Tier2Bridge, ...] = ()
    myths: tuple[Tier3Myth, ...] = ()
    lineage_bloom_active: bool = False
    distill_generation: int = 0

    def __post_init__(self) -> None:
        glyphs = tuple(self.glyphs)
        bridges = tuple(self.bridges)
        myths = tuple(self.myths)
        if any(not isinstance(item, Tier1Glyph) for item in glyphs):
            raise TypeError("glyphs must contain Tier1Glyph values")
        if any(not isinstance(item, Tier2Bridge) for item in bridges):
            raise TypeError("bridges must contain Tier2Bridge values")
        if any(not isinstance(item, Tier3Myth) for item in myths):
            raise TypeError("myths must contain Tier3Myth values")
        object.__setattr__(self, "glyphs", glyphs)
        object.__setattr__(self, "bridges", bridges)
        object.__setattr__(self, "myths", myths)
        _bool("lineage_bloom_active", self.lineage_bloom_active)
        _nonneg_int("distill_generation", self.distill_generation)


@dataclass(frozen=True)
class GlyphGrammarConfig:
    """Frozen tuning for the Phase-3 glyph grammar."""

    min_cycle_length: int = 3
    min_bridge_weight: float = 0.05
    eta: float = DEFAULT_INERTIA_ETA
    ligature_contraction: float = DEFAULT_LIGATURE_CONTRACTION
    reinforcement_threshold: int = 2
    erosion_rate: float = 0.25
    vitality_floor: float = DEFAULT_VITALITY_FLOOR
    cohesion_lambda2_min: float = 0.20
    transition_entropy_min: float = 0.35
    max_myths_per_step: int = 4
    strand_scale: float = 8.0
    max_strands: int = 4

    def __post_init__(self) -> None:
        if (
            not isinstance(self.min_cycle_length, int)
            or isinstance(self.min_cycle_length, bool)
            or self.min_cycle_length < 3
        ):
            raise ValueError("min_cycle_length must be an integer >= 3")
        weight = _finite("min_bridge_weight", self.min_bridge_weight)
        if weight < 0.0:
            raise ValueError("min_bridge_weight must be non-negative")
        object.__setattr__(self, "min_bridge_weight", weight)
        eta = _finite("eta", self.eta)
        if not 0.0 <= eta <= 1.0:
            raise ValueError("eta must be in [0, 1]")
        object.__setattr__(self, "eta", eta)
        contraction = _finite("ligature_contraction", self.ligature_contraction)
        if not 0.0 < contraction <= 1.0:
            raise ValueError("ligature_contraction must be in (0, 1]")
        object.__setattr__(self, "ligature_contraction", contraction)
        _pos_int("reinforcement_threshold", self.reinforcement_threshold)
        erosion = _finite("erosion_rate", self.erosion_rate)
        if erosion < 0.0:
            raise ValueError("erosion_rate must be non-negative")
        object.__setattr__(self, "erosion_rate", erosion)
        object.__setattr__(self, "vitality_floor", _unit("vitality_floor", self.vitality_floor))
        for name in ("cohesion_lambda2_min", "transition_entropy_min"):
            object.__setattr__(self, name, _finite(name, getattr(self, name)))
        if self.cohesion_lambda2_min < 0.0 or not 0.0 <= self.transition_entropy_min <= 1.0:
            raise ValueError("invalid crystallization thresholds")
        _pos_int("max_myths_per_step", self.max_myths_per_step)
        scale = _finite("strand_scale", self.strand_scale)
        if scale <= 0.0:
            raise ValueError("strand_scale must be positive")
        object.__setattr__(self, "strand_scale", scale)
        _pos_int("max_strands", self.max_strands)

    @property
    def inertia_eta(self) -> float:
        """Alias for the inertia-damping constant ``eta``."""
        return self.eta

    @property
    def passive_erosion_rate(self) -> float:
        """Alias for the passive vitality erosion rate."""
        return self.erosion_rate


def canonical_cycle_rotation(cycle_ids: Sequence[str]) -> tuple[str, ...]:
    """Rotate a directed cycle so its lexicographically smallest id is first.

    Direction is preserved: ``(A, C, B)`` remains reversed and therefore seals
    differently from ``(A, B, C)``, while rotations ``(B, C, A)`` and
    ``(C, A, B)`` normalise to ``(A, B, C)``.
    """
    items = tuple(cycle_ids)
    if not items:
        raise ValueError("cycle_ids must not be empty")
    if any(not isinstance(item, str) or not item for item in items):
        raise ValueError("cycle_ids must contain non-empty strings")
    pivot = min(range(len(items)), key=lambda index: items[index])
    return items[pivot:] + items[:pivot]


normalize_cycle = canonical_cycle_rotation


def _validated_cycle(cycle_ids: Sequence[str], *, min_length: int = 3) -> tuple[str, ...]:
    cycle = tuple(cycle_ids)
    if len(cycle) < min_length:
        raise ValueError(f"cycle must have at least {min_length} glyphs")
    if any(not isinstance(item, str) or not item for item in cycle):
        raise ValueError("cycle_ids must contain non-empty strings")
    if len(set(cycle)) != len(cycle):
        raise ValueError("cycle_ids must be a simple cycle")
    return cycle


def _glyph_identifier(value: object) -> str:
    if isinstance(value, Tier1Glyph):
        return value.glyph_id
    if isinstance(value, str) and value:
        return value
    attribute = getattr(value, "glyph_id", None)
    if isinstance(attribute, str) and attribute:
        return attribute
    raise TypeError("glyphs must contain Tier1Glyph values or glyph id strings")


def _bridge_pair(value: object) -> tuple[str, str] | None:
    if isinstance(value, Tier2Bridge):
        if value.weight <= 0.0:
            return None
        return value.src_id, value.dst_id
    if (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and all(isinstance(item, str) and item for item in value)
    ):
        return str(value[0]), str(value[1])
    src = getattr(value, "src_id", None)
    dst = getattr(value, "dst_id", None)
    weight = getattr(value, "weight", 1.0)
    if isinstance(src, str) and isinstance(dst, str) and float(weight) > 0.0:
        return src, dst
    return None


def discover_directed_cycles(
    glyphs: Sequence[Tier1Glyph | str],
    bridges: Sequence[Tier2Bridge],
    *,
    min_length: int = 3,
) -> tuple[tuple[str, ...], ...]:
    """Find every elementary directed cycle once in lexicographic DFS order.

    Starting vertices are sorted.  From start ``u`` the DFS only visits
    vertices ``v >= u`` so each elementary cycle is rooted at its unique
    lexicographically smallest vertex; adjacency lists are sorted, and the
    final cycles are sorted, making the result independent of node/edge
    insertion order.
    """
    if (
        not isinstance(min_length, int)
        or isinstance(min_length, bool)
        or min_length < 3
    ):
        raise ValueError("min_length must be an integer >= 3")
    vertices: set[str] = set()
    for glyph in glyphs:
        vertices.add(_glyph_identifier(glyph))
    adjacency: dict[str, set[str]] = {}
    for bridge in bridges:
        pair = _bridge_pair(bridge)
        if pair is None:
            continue
        src, dst = pair
        if src == dst:
            continue
        vertices.add(src)
        vertices.add(dst)
        adjacency.setdefault(src, set()).add(dst)
    ordered = sorted(vertices)
    neighbours = {node: sorted(adjacency.get(node, ())) for node in ordered}
    cycles: list[tuple[str, ...]] = []

    def walk(start: str, current: str, path: list[str], seen: set[str]) -> None:
        for nxt in neighbours.get(current, ()):
            if nxt == start:
                if len(path) >= min_length:
                    cycles.append(tuple(path))
                continue
            if nxt in seen or nxt < start:
                continue
            seen.add(nxt)
            path.append(nxt)
            walk(start, nxt, path, seen)
            path.pop()
            seen.remove(nxt)

    for start in ordered:
        walk(start, start, [start], {start})
    return tuple(sorted(set(cycles)))


discover_cycles = discover_directed_cycles
find_cycles = discover_directed_cycles


def myth_seal_payload(
    cycle_ids: Sequence[str],
    *,
    winding_q: int = 1,
    generation: int = 0,
    parent_hash: str = "",
) -> dict[str, Any]:
    """Canonical payload for one Tier-3 myth seal."""
    cycle = canonical_cycle_rotation(_validated_cycle(cycle_ids))
    winding = _pos_int("winding_q", winding_q)
    gen = _nonneg_int("generation", generation)
    if not isinstance(parent_hash, str):
        raise TypeError("parent_hash must be a string")
    return {
        "canonical_cycle": list(cycle),
        "winding_q": winding,
        "generation": gen,
        "parent_hash": parent_hash,
    }


def seal_myth_cycle(
    cycle_ids: Sequence[str],
    *,
    winding_q: int = 1,
    generation: int = 0,
    parent_hash: str = "",
) -> str:
    """Rotation-invariant canonical SHA-256 over a directed myth cycle."""
    payload = myth_seal_payload(
        cycle_ids,
        winding_q=winding_q,
        generation=generation,
        parent_hash=parent_hash,
    )
    return canonical_sha256(payload)


myth_seal_sha256 = seal_myth_cycle
compute_myth_seal = seal_myth_cycle


def verify_myth_seal(myth: Tier3Myth) -> bool:
    """Recompute a sealed myth's digest from its stored canonical fields."""
    if not isinstance(myth, Tier3Myth):
        raise TypeError("myth must be a Tier3Myth")
    expected = seal_myth_cycle(
        myth.cycle_ids,
        winding_q=myth.winding_q,
        generation=myth.generation,
        parent_hash=myth.parent_hash,
    )
    return expected == myth.seal_sha256


def inertia_damped_drift(
    m_old: float,
    m_session: float,
    eta: float = DEFAULT_INERTIA_ETA,
    generation: int = 0,
) -> float:
    """Inertia-damped generational drift.

    ``m_next = (1 - eta/(1+g)) * m_old + (eta/(1+g)) * m_session``.
    Higher generations move more slowly toward the current session value.
    """
    old = _finite("m_old", m_old)
    session = _finite("m_session", m_session)
    weight = _finite("eta", eta)
    if not 0.0 <= weight <= 1.0:
        raise ValueError("eta must be in [0, 1]")
    gen = _nonneg_int("generation", generation)
    alpha = weight / (1.0 + float(gen))
    return (1.0 - alpha) * old + alpha * session


generational_drift = inertia_damped_drift


def transition_entropy(bridges: Sequence[Tier2Bridge]) -> float:
    """Normalised Shannon entropy over directed bridge transition weights."""
    weights: list[float] = []
    for bridge in bridges:
        if not isinstance(bridge, Tier2Bridge):
            continue
        if bridge.weight > 0.0:
            weights.append(bridge.weight)
    if len(weights) < 2:
        return 0.0
    total = sum(weights)
    if total <= 0.0:
        return 0.0
    entropy = -sum(
        (weight / total) * math.log(weight / total)
        for weight in weights
        if weight > 0.0
    )
    normalised = entropy / math.log(float(len(weights)))
    return _clamp01(normalised)


bridge_transition_entropy = transition_entropy


_GLYPH_KEYS = frozenset(
    {
        "glyph_id", "basin_index", "pos_xy", "base_radius", "fold_p",
        "chirality", "radial_freq", "prosody_curve", "crystallinity",
        "env_filigree", "vitality_q", "generation", "anchor_seat",
    }
)
_BRIDGE_KEYS = frozenset(
    {
        "src_id", "dst_id", "weight", "strand_count", "echo_lag_s",
        "twist_rate", "contracted_factor", "generations_reinforced",
    }
)
_MYTH_KEYS = frozenset(
    {
        "cycle_ids", "winding_q", "generation", "parent_hash", "seal_sha256",
        "cohesion_lambda2", "entropy_h", "crystallinity", "active",
    }
)
_LEXICON_KEYS = frozenset(
    {
        "schema", "glyphs", "bridges", "myths", "lineage_bloom_active",
        "distill_generation",
    }
)


def _require_mapping(name: str, value: object) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _require_keys(
    name: str, data: Mapping[str, Any], expected: frozenset[str]
) -> None:
    keys = set(data.keys())
    missing = expected - keys
    extra = keys - expected
    if missing or extra:
        raise ValueError(f"{name} has invalid keys: missing={sorted(missing)} extra={sorted(extra)}")


def _as_float_pair(name: str, value: object) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must have exactly two components")
    return (_finite(f"{name}[0]", value[0]), _finite(f"{name}[1]", value[1]))


def _as_float_tuple(name: str, value: object) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple")
    return tuple(
        _finite(f"{name}[{index}]", item) for index, item in enumerate(value)
    )


def _glyph_to_dict(glyph: Tier1Glyph) -> dict[str, Any]:
    return {
        "glyph_id": glyph.glyph_id,
        "basin_index": glyph.basin_index,
        "pos_xy": [glyph.pos_xy[0], glyph.pos_xy[1]],
        "base_radius": glyph.base_radius,
        "fold_p": glyph.fold_p,
        "chirality": glyph.chirality,
        "radial_freq": glyph.radial_freq,
        "prosody_curve": list(glyph.prosody_curve),
        "crystallinity": glyph.crystallinity,
        "env_filigree": glyph.env_filigree,
        "vitality_q": glyph.vitality_q,
        "generation": glyph.generation,
        "anchor_seat": glyph.anchor_seat,
    }


def _glyph_from_dict(name: str, value: object) -> Tier1Glyph:
    data = _require_mapping(name, value)
    _require_keys(name, data, _GLYPH_KEYS)
    return Tier1Glyph(
        glyph_id=data["glyph_id"],
        basin_index=data["basin_index"],
        pos_xy=_as_float_pair(f"{name}.pos_xy", data["pos_xy"]),
        base_radius=data["base_radius"],
        fold_p=data["fold_p"],
        chirality=data["chirality"],
        radial_freq=data["radial_freq"],
        prosody_curve=_as_float_tuple(f"{name}.prosody_curve", data["prosody_curve"]),
        crystallinity=data["crystallinity"],
        env_filigree=data["env_filigree"],
        vitality_q=data["vitality_q"],
        generation=data["generation"],
        anchor_seat=data["anchor_seat"],
    )


def _bridge_to_dict(bridge: Tier2Bridge) -> dict[str, Any]:
    return {
        "src_id": bridge.src_id,
        "dst_id": bridge.dst_id,
        "weight": bridge.weight,
        "strand_count": bridge.strand_count,
        "echo_lag_s": bridge.echo_lag_s,
        "twist_rate": bridge.twist_rate,
        "contracted_factor": bridge.contracted_factor,
        "generations_reinforced": bridge.generations_reinforced,
    }


def _bridge_from_dict(name: str, value: object) -> Tier2Bridge:
    data = _require_mapping(name, value)
    _require_keys(name, data, _BRIDGE_KEYS)
    return Tier2Bridge(
        src_id=data["src_id"],
        dst_id=data["dst_id"],
        weight=data["weight"],
        strand_count=data["strand_count"],
        echo_lag_s=data["echo_lag_s"],
        twist_rate=data["twist_rate"],
        contracted_factor=data["contracted_factor"],
        generations_reinforced=data["generations_reinforced"],
    )


def _myth_to_dict(myth: Tier3Myth) -> dict[str, Any]:
    return {
        "cycle_ids": list(myth.cycle_ids),
        "winding_q": myth.winding_q,
        "generation": myth.generation,
        "parent_hash": myth.parent_hash,
        "seal_sha256": myth.seal_sha256,
        "cohesion_lambda2": myth.cohesion_lambda2,
        "entropy_h": myth.entropy_h,
        "crystallinity": myth.crystallinity,
        "active": myth.active,
    }


def _myth_from_dict(name: str, value: object) -> Tier3Myth:
    data = _require_mapping(name, value)
    _require_keys(name, data, _MYTH_KEYS)
    raw_cycle = data["cycle_ids"]
    if not isinstance(raw_cycle, (list, tuple)):
        raise TypeError(f"{name}.cycle_ids must be a list or tuple")
    cycle_ids = tuple(str(item) if isinstance(item, str) else item for item in raw_cycle)
    if any(not isinstance(item, str) for item in cycle_ids):
        raise ValueError(f"{name}.cycle_ids must contain strings")
    return Tier3Myth(
        cycle_ids=cycle_ids,
        winding_q=data["winding_q"],
        generation=data["generation"],
        parent_hash=data["parent_hash"],
        seal_sha256=data["seal_sha256"],
        cohesion_lambda2=data["cohesion_lambda2"],
        entropy_h=data["entropy_h"],
        crystallinity=data["crystallinity"],
        active=data["active"],
    )


def _as_sequence(name: str, value: object) -> Sequence[object]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple")
    return value


def lexicon_to_dict(frame: GlyphGrammarFrame) -> dict[str, Any]:
    """Convert a grammar frame into its canonical JSON mapping."""
    if not isinstance(frame, GlyphGrammarFrame):
        raise TypeError("frame must be a GlyphGrammarFrame")
    return {
        "schema": LEXICON_SCHEMA,
        "glyphs": [_glyph_to_dict(glyph) for glyph in frame.glyphs],
        "bridges": [_bridge_to_dict(bridge) for bridge in frame.bridges],
        "myths": [_myth_to_dict(myth) for myth in frame.myths],
        "lineage_bloom_active": frame.lineage_bloom_active,
        "distill_generation": frame.distill_generation,
    }


def lexicon_from_dict(value: object) -> GlyphGrammarFrame:
    """Validate a JSON mapping and rebuild an exact :class:`GlyphGrammarFrame`."""
    data = _require_mapping("lexicon", value)
    _require_keys("lexicon", data, _LEXICON_KEYS)
    if data["schema"] != LEXICON_SCHEMA:
        raise ValueError(f"unsupported lexicon schema {data['schema']!r}")
    glyphs = tuple(
        _glyph_from_dict(f"glyphs[{index}]", item)
        for index, item in enumerate(_as_sequence("glyphs", data["glyphs"]))
    )
    bridges = tuple(
        _bridge_from_dict(f"bridges[{index}]", item)
        for index, item in enumerate(_as_sequence("bridges", data["bridges"]))
    )
    myths = tuple(
        _myth_from_dict(f"myths[{index}]", item)
        for index, item in enumerate(_as_sequence("myths", data["myths"]))
    )
    return GlyphGrammarFrame(
        glyphs=glyphs,
        bridges=bridges,
        myths=myths,
        lineage_bloom_active=data["lineage_bloom_active"],
        distill_generation=data["distill_generation"],
    )


def _coerce_frame(lexicon: object) -> GlyphGrammarFrame:
    if isinstance(lexicon, GlyphGrammarFrame):
        return lexicon
    if isinstance(lexicon, Mapping):
        return lexicon_from_dict(lexicon)
    current = getattr(lexicon, "current_frame", None)
    if callable(current):
        frame = current()
        if isinstance(frame, GlyphGrammarFrame):
            return frame
    raise TypeError("lexicon must be a GlyphGrammarFrame, mapping or grammar engine")


def save_lexicon_atomic(
    path: str | os.PathLike[str],
    lexicon: GlyphGrammarFrame | object,
) -> Path:
    """Atomically persist ``*.lexicon.json`` via sibling temp + fsync + replace."""
    target = Path(path)
    frame = _coerce_frame(lexicon)
    raw = canonical_json_bytes(lexicon_to_dict(frame))
    parent = target.parent
    if not parent.exists():
        parent.mkdir(parents=True, exist_ok=True)
    temp_path = parent / f".{target.name}.tmp"
    try:
        with open(temp_path, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, target)
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
    return target


def load_lexicon(path: str | os.PathLike[str]) -> GlyphGrammarFrame:
    """Load and validate a persisted ``*.lexicon.json`` file."""
    target = Path(path)
    try:
        raw = target.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"unable to read lexicon {target}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid lexicon JSON: {exc}") from exc
    try:
        return lexicon_from_dict(data)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid lexicon: {exc}") from exc


SEAT_NAMES: tuple[str, ...] = tuple(
    f"{SEAT_GLYPH_PREFIX}{seat}" for seat in range(SEAT_COUNT)
)


def _trust_edge(trust: TrustGraph, left: str, right: str) -> float:
    try:
        return _clamp01(trust.get(left, right))
    except KeyError:
        return 0.5


def _signal_contour(signal: SeatSignal) -> tuple[float, ...]:
    if signal.contour:
        return tuple(signal.contour)
    angle = signal.phase % TWO_PI
    energy = _clamp01(signal.energy)
    return (math.cos(angle), math.sin(angle), energy, signal.frequency_hz)


class GlyphGrammarEngine:
    """Deterministic Tier 1-3 glyph lexicon with generational distillation."""

    def __init__(self, config: GlyphGrammarConfig | None = None) -> None:
        self.config = config or GlyphGrammarConfig()
        self._glyphs: dict[str, Tier1Glyph] = {}
        self._bridges: dict[tuple[str, str], Tier2Bridge] = {}
        self._myths: list[Tier3Myth] = []
        self.distill_generation = 0
        self.lineage_bloom_active = False
        self.last_frame: GlyphGrammarFrame | None = None

    @property
    def glyphs(self) -> tuple[Tier1Glyph, ...]:
        return tuple(self._glyphs[key] for key in sorted(self._glyphs))

    @property
    def bridges(self) -> tuple[Tier2Bridge, ...]:
        return tuple(self._bridges[key] for key in sorted(self._bridges))

    @property
    def myths(self) -> tuple[Tier3Myth, ...]:
        return tuple(self._myths)

    def current_frame(self) -> GlyphGrammarFrame:
        """Return the most recent snapshot (or an empty default frame)."""
        if self.last_frame is not None:
            return self.last_frame
        return GlyphGrammarFrame()

    def discover_cycles(
        self,
        glyphs: Sequence[Tier1Glyph | str] | None = None,
        bridges: Sequence[Tier2Bridge] | None = None,
    ) -> tuple[tuple[str, ...], ...]:
        """Discover cycles from explicit inputs or the current lexicon."""
        glyph_input: Sequence[Tier1Glyph | str] = (
            self.glyphs if glyphs is None else glyphs
        )
        bridge_input: Sequence[Tier2Bridge] = (
            self.bridges if bridges is None else bridges
        )
        return discover_directed_cycles(
            glyph_input, bridge_input, min_length=self.config.min_cycle_length
        )

    def step(
        self,
        frame: PerceptualFrame,
        dt: float,
        *,
        interleaving: InterleavingResult | None = None,
        trust: TrustGraph | None = None,
        distillation_triggered: bool = False,
        honest_gate_passed: bool = True,
        unblocked: bool = True,
        lineage_bloom_active: bool = False,
        phase: RitualPhase = RitualPhase.EMERGENCE,
    ) -> GlyphGrammarFrame:
        """Advance glyph, bridge and myth state by explicit positive ``dt``."""
        if not isinstance(frame, PerceptualFrame):
            raise TypeError("frame must be a PerceptualFrame")
        if not isinstance(phase, RitualPhase):
            raise TypeError("phase must be a RitualPhase")
        step = _finite("dt", dt)
        if step <= 0.0:
            raise ValueError(f"dt must be positive, got {step!r}")
        for name, value in (
            ("distillation_triggered", distillation_triggered),
            ("honest_gate_passed", honest_gate_passed),
            ("unblocked", unblocked),
            ("lineage_bloom_active", lineage_bloom_active),
        ):
            _bool(name, value)
        metrics = (
            evaluate_interleaving(frame.seats)
            if interleaving is None
            else interleaving
        )
        if not isinstance(metrics, InterleavingResult):
            raise TypeError("interleaving must be an InterleavingResult")
        graph = trust if trust is not None else TrustGraph.uniform(SEAT_NAMES, 0.5)
        if not isinstance(graph, TrustGraph):
            raise TypeError("trust must be a TrustGraph")
        cfg = self.config
        hocket01 = _clamp01(0.5 * (1.0 + metrics.hocketing))
        active: dict[int, SeatSignal] = {
            signal.seat: signal for signal in frame.seats if signal.active
        }
        new_glyphs = dict(self._glyphs)
        session_targets: dict[
            str, tuple[float, tuple[float, float], float, float]
        ] = {}
        visited: set[str] = set()
        active_by_gid: dict[str, tuple[int, SeatSignal]] = {}
        for seat in sorted(active):
            signal = active[seat]
            glyph_id = f"{SEAT_GLYPH_PREFIX}{seat}"
            visited.add(glyph_id)
            active_by_gid[glyph_id] = (seat, signal)
            angle = signal.phase % TWO_PI
            radius_target = 0.25 + 0.5 * _clamp01(signal.energy)
            fold_target = angle / TWO_PI
            pos_target = (
                radius_target * math.cos(angle),
                radius_target * math.sin(angle),
            )
            trust_values = [
                _trust_edge(
                    graph, glyph_id, f"{SEAT_GLYPH_PREFIX}{other}"
                )
                for other in active
                if other != seat
            ]
            trust_average = (
                sum(trust_values) / len(trust_values) if trust_values else 0.5
            )
            crys_target = _clamp01(0.5 * trust_average + 0.5 * hocket01)
            curve = _signal_contour(signal)
            existing = new_glyphs.get(glyph_id)
            if existing is None:
                glyph = Tier1Glyph(
                    glyph_id=glyph_id,
                    basin_index=seat,
                    pos_xy=pos_target,
                    base_radius=radius_target,
                    fold_p=fold_target,
                    chirality=1 if seat % 2 == 0 else -1,
                    radial_freq=signal.frequency_hz,
                    prosody_curve=curve,
                    crystallinity=crys_target,
                    env_filigree=1.0 if seat == ENVIRONMENT_SEAT else 0.0,
                    vitality_q=1.0,
                    generation=self.distill_generation,
                    anchor_seat=seat,
                )
            else:
                glyph = replace(
                    existing,
                    basin_index=seat,
                    radial_freq=signal.frequency_hz,
                    prosody_curve=curve,
                    env_filigree=1.0 if seat == ENVIRONMENT_SEAT else 0.0,
                    vitality_q=1.0,
                    anchor_seat=seat,
                )
            new_glyphs[glyph_id] = glyph
            session_targets[glyph_id] = (
                radius_target,
                pos_target,
                fold_target,
                crys_target,
            )
        for glyph_id in sorted(new_glyphs):
            if glyph_id in visited:
                continue
            glyph = new_glyphs[glyph_id]
            vitality = glyph.vitality_q - cfg.erosion_rate * step
            if vitality < cfg.vitality_floor:
                del new_glyphs[glyph_id]
                session_targets.pop(glyph_id, None)
            else:
                new_glyphs[glyph_id] = replace(
                    glyph, vitality_q=_clamp(vitality, 0.0, 1.0)
                )

        new_bridges: dict[tuple[str, str], Tier2Bridge] = {}
        active_ids = sorted(active_by_gid)
        for src_id in active_ids:
            src_seat, src_signal = active_by_gid[src_id]
            for dst_id in active_ids:
                if src_id == dst_id:
                    continue
                dst_seat, dst_signal = active_by_gid[dst_id]
                echo = _clamp01(metrics.echo_weights[src_seat][dst_seat])
                difference = src_signal.phase - dst_signal.phase
                phase_gap = 0.5 * (1.0 - math.cos(difference))
                trust_mutual = 0.5 * (
                    _trust_edge(graph, src_id, dst_id)
                    + _trust_edge(graph, dst_id, src_id)
                )
                weight = _clamp01(echo * phase_gap * trust_mutual)
                if weight < cfg.min_bridge_weight:
                    continue
                previous = self._bridges.get((src_id, dst_id))
                reinforced = (
                    previous.generations_reinforced if previous is not None else 0
                )
                factor = (
                    previous.contracted_factor if previous is not None else 1.0
                )
                strands = 1 + round(weight * cfg.strand_scale)
                strands = max(1, min(cfg.max_strands, strands))
                twist = math.atan2(
                    math.sin(dst_signal.phase - src_signal.phase),
                    math.cos(dst_signal.phase - src_signal.phase),
                )
                new_bridges[(src_id, dst_id)] = Tier2Bridge(
                    src_id=src_id,
                    dst_id=dst_id,
                    weight=weight,
                    strand_count=strands,
                    echo_lag_s=step,
                    twist_rate=twist,
                    contracted_factor=factor,
                    generations_reinforced=reinforced,
                )
        if distillation_triggered:
            generation = self.distill_generation
            for glyph_id in sorted(new_glyphs):
                glyph = new_glyphs[glyph_id]
                target = session_targets.get(glyph_id)
                if target is None:
                    target = (
                        glyph.base_radius,
                        glyph.pos_xy,
                        glyph.fold_p,
                        glyph.crystallinity,
                    )
                radius_target, pos_target, fold_target, crystal_target = target
                radius = inertia_damped_drift(
                    glyph.base_radius, radius_target, cfg.eta, generation
                )
                pos_x = inertia_damped_drift(
                    glyph.pos_xy[0], pos_target[0], cfg.eta, generation
                )
                pos_y = inertia_damped_drift(
                    glyph.pos_xy[1], pos_target[1], cfg.eta, generation
                )
                fold = inertia_damped_drift(
                    glyph.fold_p, fold_target, cfg.eta, generation
                )
                crystal = _clamp01(
                    inertia_damped_drift(
                        glyph.crystallinity, crystal_target, cfg.eta, generation
                    )
                )
                new_glyphs[glyph_id] = replace(
                    glyph,
                    base_radius=max(0.0, radius),
                    pos_xy=(pos_x, pos_y),
                    fold_p=fold,
                    crystallinity=crystal,
                    generation=glyph.generation + 1,
                )
            for pair in sorted(new_bridges):
                bridge = new_bridges[pair]
                reinforced = bridge.generations_reinforced + 1
                factor = (
                    cfg.ligature_contraction
                    if reinforced >= cfg.reinforcement_threshold
                    else bridge.contracted_factor
                )
                new_bridges[pair] = replace(
                    bridge,
                    generations_reinforced=reinforced,
                    contracted_factor=factor,
                )
            self.distill_generation = generation + 1
        glyphs = tuple(new_glyphs[key] for key in sorted(new_glyphs))
        bridges = tuple(new_bridges[key] for key in sorted(new_bridges))
        cycles = discover_directed_cycles(
            glyphs, bridges, min_length=cfg.min_cycle_length
        )
        cohesion = max(0.0, _finite("lambda2", graph.lam2()))
        entropy = transition_entropy(bridges)

        myths = list(self._myths)
        can_seal = (
            honest_gate_passed
            and unblocked
            and cohesion >= cfg.cohesion_lambda2_min
            and entropy >= cfg.transition_entropy_min
            and bool(cycles)
        )
        already_sealed_generation = any(
            myth.generation == self.distill_generation for myth in myths
        )
        if can_seal and not already_sealed_generation:
            existing_keys = {
                (myth.cycle_ids, myth.generation) for myth in myths
            }
            parent_hash = ""
            if lineage_bloom_active and myths:
                ordered_myths = sorted(
                    myths,
                    key=lambda item: (
                        item.generation,
                        item.cycle_ids,
                        item.seal_sha256,
                    ),
                )
                parent_hash = ordered_myths[-1].seal_sha256
            added = 0
            for cycle in sorted(cycles, key=lambda item: (len(item), item)):
                if added >= cfg.max_myths_per_step:
                    break
                canonical = canonical_cycle_rotation(cycle)
                if (canonical, self.distill_generation) in existing_keys:
                    continue
                winding = max(1, (len(canonical) - 1) // 2)
                seal = seal_myth_cycle(
                    canonical,
                    winding_q=winding,
                    generation=self.distill_generation,
                    parent_hash=parent_hash,
                )
                crystallinity = _clamp01(
                    0.5 * _clamp01(cohesion) + 0.5 * entropy
                )
                myths.append(
                    Tier3Myth(
                        cycle_ids=canonical,
                        winding_q=winding,
                        generation=self.distill_generation,
                        parent_hash=parent_hash,
                        seal_sha256=seal,
                        cohesion_lambda2=cohesion,
                        entropy_h=entropy,
                        crystallinity=crystallinity,
                        active=True,
                    )
                )
                existing_keys.add((canonical, self.distill_generation))
                added += 1
        self._glyphs = {key: new_glyphs[key] for key in sorted(new_glyphs)}
        self._bridges = {
            key: new_bridges[key] for key in sorted(new_bridges)
        }
        self._myths = myths
        self.lineage_bloom_active = lineage_bloom_active
        output = GlyphGrammarFrame(
            glyphs=glyphs,
            bridges=bridges,
            myths=tuple(
                sorted(
                    myths,
                    key=lambda item: (
                        item.generation,
                        item.cycle_ids,
                        item.seal_sha256,
                    ),
                )
            ),
            lineage_bloom_active=lineage_bloom_active,
            distill_generation=self.distill_generation,
        )
        self.last_frame = output
        return output


__all__ = [
    "DEFAULT_INERTIA_ETA",
    "DEFAULT_LIGATURE_CONTRACTION",
    "DEFAULT_VITALITY_FLOOR",
    "LEXICON_SCHEMA",
    "SEAT_NAMES",
    "GlyphGrammarConfig",
    "GlyphGrammarEngine",
    "GlyphGrammarFrame",
    "Tier1Glyph",
    "Tier2Bridge",
    "Tier3Myth",
    "bridge_transition_entropy",
    "canonical_cycle_rotation",
    "compute_myth_seal",
    "discover_cycles",
    "discover_directed_cycles",
    "find_cycles",
    "generational_drift",
    "inertia_damped_drift",
    "lexicon_from_dict",
    "lexicon_to_dict",
    "load_lexicon",
    "myth_seal_payload",
    "myth_seal_sha256",
    "normalize_cycle",
    "save_lexicon_atomic",
    "seal_myth_cycle",
    "transition_entropy",
    "verify_myth_seal",
]

