"""Phase-4 Glyph Lexicon UBO: strict 16-byte-aligned 2,880-byte layout.

Python layouts and WGSL structs in ``shaders/glyph_lexicon.wgsl`` are byte-for-byte
identical.  The packer is deterministic, pure standard library (plus Tier-2 read
contracts), finite-sanitized, and truncates to fixed GPU slot capacities.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from singing_circle._engine.tribe import DownwardCue
from shamanic_engine import LexiconProjection

UBO_TOTAL_BYTES = 2880
GLOBALS_BYTES = 64
MAX_GLYPHS = 16
MAX_BRIDGES = 32
MAX_MYTHS = 8
GLYPH_SLOT_BYTES = 48
BRIDGE_SLOT_BYTES = 48
MYTH_SLOT_BYTES = 64
GLOBALS_OFFSET = 0
GLYPHS_OFFSET = GLOBALS_BYTES
BRIDGES_OFFSET = GLYPHS_OFFSET + MAX_GLYPHS * GLYPH_SLOT_BYTES
MYTHS_OFFSET = BRIDGES_OFFSET + MAX_BRIDGES * BRIDGE_SLOT_BYTES

# Readable aliases for tests/tools and foreign callers.
LEXICON_GLOBALS_BYTES = GLOBALS_BYTES
LEXICON_GLOBALS_OFFSET = GLOBALS_OFFSET
TIER1_GLYPH_MAX = MAX_GLYPHS
TIER2_BRIDGE_MAX = MAX_BRIDGES
TIER3_MYTH_MAX = MAX_MYTHS
TIER1_GLYPH_BYTES = GLYPH_SLOT_BYTES
TIER2_BRIDGE_BYTES = BRIDGE_SLOT_BYTES
TIER3_MYTH_BYTES = MYTH_SLOT_BYTES
TIER1_GLYPHS_OFFSET = GLYPHS_OFFSET
TIER2_BRIDGES_OFFSET = BRIDGES_OFFSET
TIER3_MYTHS_OFFSET = MYTHS_OFFSET
TIER1_GLYPHS_BYTES = MAX_GLYPHS * GLYPH_SLOT_BYTES
TIER2_BRIDGES_BYTES = MAX_BRIDGES * BRIDGE_SLOT_BYTES
TIER3_MYTHS_BYTES = MAX_MYTHS * MYTH_SLOT_BYTES

SLOT_COUNTS: Mapping[str, int] = {
    "glyphs": MAX_GLYPHS,
    "bridges": MAX_BRIDGES,
    "myths": MAX_MYTHS,
}
SLOT_BYTES: Mapping[str, int] = {
    "globals": GLOBALS_BYTES,
    "glyphs": GLYPH_SLOT_BYTES,
    "bridges": BRIDGE_SLOT_BYTES,
    "myths": MYTH_SLOT_BYTES,
}
SLOT_OFFSETS: Mapping[str, int] = {
    "globals": GLOBALS_OFFSET,
    "glyphs": GLYPHS_OFFSET,
    "bridges": BRIDGES_OFFSET,
    "myths": MYTHS_OFFSET,
}

FLAG_CBF_INTERVENED = 1
FLAG_HONEST_GATE_PASSED = 2
FLAG_UNBLOCKED = 4
FLAG_LINEAGE_BLOOM_ACTIVE = 8
FLAG_TRICKSTER_ACTIVE = 16
#: Phase-1 ``LexiconProjection`` mode tag.  ``pack_lexicon_ubo`` (V1) only ever
#: sets bits 1..16, so bit 32 uniquely marks a projection-packed UBO and lets
#: ``glyph_lexicon.wgsl`` branch without touching V1 rendering.
FLAG_PROJECTION_MODE = 32
FLAG_TABOO_HUSH = 64

#: Exact ``(existing WGSL field, projection channel)`` order of the 16-float
#: globals block written by :func:`pack_projection_ubo`.  ``mean_depth_norm`` is
#: IR-only (per-glyph ``depth_norm`` travels in glyph word ``v2``).
PROJECTION_GLOBAL_BINDINGS: tuple[tuple[str, str], ...] = (
    ("timing.x", "time_s"),
    ("timing.y", "mean_solidity"),
    ("timing.z", "global_jitter"),
    ("timing.w", "honest_pass_ratio"),
    ("dynamics.x", "mean_contraction_norm"),
    ("dynamics.y", "kula_circulation_ratio"),
    ("dynamics.z", "epoch_progress"),
    ("dynamics.w", "steering_alpha_l1"),
    ("counts.x", "active_glyphs"),
    ("counts.y", "active_bridges"),
    ("counts.z", "active_myths"),
    ("counts.w", "flags"),
    ("phase_swap.x", "ritual_phase_id"),
    ("phase_swap.y", "governance_regime_id"),
    ("phase_swap.z", "kuramoto_order_r"),
    ("phase_swap.w", "steering_alpha_l2"),
)

PHASE_CODES: Mapping[str, float] = {
    "emergence": 0.0,
    "driving": 1.0,
    "liminal_swap": 2.0,
    "unmaking": 3.0,
    "ember_stillness": 4.0,
    "return_cadence": 5.0,
}


def _finite(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _unit(value: object, default: float = 0.0) -> float:
    return max(0.0, min(1.0, _finite(value, default)))


def _pair(value: object, default: tuple[float, float] = (0.0, 0.0)) -> tuple[float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        return default
    return (_finite(value[0], default[0]), _finite(value[1], default[1]))


def _bool(value: object) -> bool:
    return bool(value)


def _prosody_scalar(curve: object) -> float:
    if isinstance(curve, (tuple, list)):
        for item in curve:
            parsed = _finite(item, math.nan)
            if math.isfinite(parsed):
                return parsed
        return 0.0
    return _finite(curve, 0.0)


@dataclass(frozen=True)
class LexiconGlobals:
    """64-byte globals block (four WGSL ``vec4<f32>`` rows)."""

    time_s: float = 0.0
    disc_radius: float = 1.0
    ember_dim_factor: float = 1.0
    perceptual_gain: float = 1.0
    mandala_erosion: float = 0.0
    cbf_min_slack: float = 0.0
    ftle: float = 0.0
    b_param: float = 0.0
    n_glyphs: int = 0
    n_bridges: int = 0
    n_myths: int = 0
    flags: int = 0
    phase: float = 0.0
    swap_from: float = -1.0
    swap_to: float = -1.0
    distill_generation: int = 0

    @property
    def phase_code(self) -> float:
        return self.phase

    @property
    def swap_left(self) -> float:
        return self.swap_from

    @property
    def swap_right(self) -> float:
        return self.swap_to

    def flatten(self) -> tuple[float, ...]:
        return (
            _finite(self.time_s, 0.0),
            _finite(self.disc_radius, 1.0),
            _finite(self.ember_dim_factor, 1.0),
            _finite(self.perceptual_gain, 1.0),
            _finite(self.mandala_erosion, 0.0),
            _finite(self.cbf_min_slack, 0.0),
            _finite(self.ftle, 0.0),
            _finite(self.b_param, 0.0),
            float(max(0, min(MAX_GLYPHS, int(self.n_glyphs)))),
            float(max(0, min(MAX_BRIDGES, int(self.n_bridges)))),
            float(max(0, min(MAX_MYTHS, int(self.n_myths)))),
            float(max(0, int(self.flags))),
            _finite(self.phase, 0.0),
            _finite(self.swap_from, -1.0),
            _finite(self.swap_to, -1.0),
            float(max(0, int(self.distill_generation))),
        )

    def pack(self) -> bytes:
        return struct.pack("<16f", *self.flatten())

    @classmethod
    def from_rows(cls, values: Sequence[float]) -> LexiconGlobals:
        if len(values) != 16:
            raise ValueError("LexiconGlobals requires exactly 16 floats")
        return cls(
            time_s=float(values[0]),
            disc_radius=float(values[1]),
            ember_dim_factor=float(values[2]),
            perceptual_gain=float(values[3]),
            mandala_erosion=float(values[4]),
            cbf_min_slack=float(values[5]),
            ftle=float(values[6]),
            b_param=float(values[7]),
            n_glyphs=round(float(values[8])),
            n_bridges=round(float(values[9])),
            n_myths=round(float(values[10])),
            flags=round(float(values[11])),
            phase=float(values[12]),
            swap_from=float(values[13]),
            swap_to=float(values[14]),
            distill_generation=round(float(values[15])),
        )


@dataclass(frozen=True)
class Tier1GlyphGpu:
    """48-byte Tier-1 glyph slot (12 floats, 16-byte aligned rows)."""

    pos_xy: tuple[float, float] = (0.0, 0.0)
    base_radius: float = 0.0
    fold_p: float = 0.0
    chirality: float = 1.0
    radial_freq: float = 1.0
    prosody_curve: float = 0.0
    crystallinity: float = 0.0
    env_filigree: float = 0.0
    vitality_q: float = 0.0
    generation: float = 0.0
    anchor_seat: float = 0.0

    def flatten(self) -> tuple[float, ...]:
        x, y = _pair(self.pos_xy)
        return (
            x,
            y,
            _finite(self.base_radius, 0.0),
            _finite(self.fold_p, 0.0),
            _finite(self.chirality, 1.0),
            _finite(self.radial_freq, 1.0),
            _finite(self.prosody_curve, 0.0),
            _finite(self.crystallinity, 0.0),
            _finite(self.env_filigree, 0.0),
            _finite(self.vitality_q, 0.0),
            _finite(self.generation, 0.0),
            _finite(self.anchor_seat, 0.0),
        )

    def pack(self) -> bytes:
        return struct.pack("<12f", *self.flatten())

    @classmethod
    def from_values(cls, values: Sequence[float]) -> Tier1GlyphGpu:
        if len(values) != 12:
            raise ValueError("Tier1GlyphGpu requires exactly 12 floats")
        return cls(
            pos_xy=(float(values[0]), float(values[1])),
            base_radius=float(values[2]),
            fold_p=float(values[3]),
            chirality=float(values[4]),
            radial_freq=float(values[5]),
            prosody_curve=float(values[6]),
            crystallinity=float(values[7]),
            env_filigree=float(values[8]),
            vitality_q=float(values[9]),
            generation=float(values[10]),
            anchor_seat=float(values[11]),
        )


@dataclass(frozen=True)
class Tier2BridgeGpu:
    """48-byte Tier-2 bridge/braid slot (12 floats including explicit padding)."""

    src_xy: tuple[float, float] = (0.0, 0.0)
    dst_xy: tuple[float, float] = (0.0, 0.0)
    weight: float = 0.0
    strand_count: float = 0.0
    echo_lag_s: float = 0.0
    twist_rate: float = 0.0
    contracted_factor: float = 1.0
    generations_reinforced: float = 0.0
    _pad0: float = 0.0
    _pad1: float = 0.0

    def flatten(self) -> tuple[float, ...]:
        sx, sy = _pair(self.src_xy)
        dx, dy = _pair(self.dst_xy)
        return (
            sx,
            sy,
            dx,
            dy,
            _finite(self.weight, 0.0),
            _finite(self.strand_count, 0.0),
            _finite(self.echo_lag_s, 0.0),
            _finite(self.twist_rate, 0.0),
            _finite(self.contracted_factor, 1.0),
            _finite(self.generations_reinforced, 0.0),
            _finite(self._pad0, 0.0),
            _finite(self._pad1, 0.0),
        )

    def pack(self) -> bytes:
        return struct.pack("<12f", *self.flatten())

    @classmethod
    def from_values(cls, values: Sequence[float]) -> Tier2BridgeGpu:
        if len(values) != 12:
            raise ValueError("Tier2BridgeGpu requires exactly 12 floats")
        return cls(
            src_xy=(float(values[0]), float(values[1])),
            dst_xy=(float(values[2]), float(values[3])),
            weight=float(values[4]),
            strand_count=float(values[5]),
            echo_lag_s=float(values[6]),
            twist_rate=float(values[7]),
            contracted_factor=float(values[8]),
            generations_reinforced=float(values[9]),
            _pad0=float(values[10]),
            _pad1=float(values[11]),
        )


@dataclass(frozen=True)
class Tier3MythGpu:
    """64-byte Tier-3 star-polygon myth slot (16 floats, 16-byte aligned)."""

    centroid_xy: tuple[float, float] = (0.0, 0.0)
    radius: float = 0.0
    vertex_count: float = 0.0
    winding_q: float = 0.0
    generation: float = 0.0
    cohesion_lambda2: float = 0.0
    crystallinity: float = 0.0
    active: float = 0.0
    entropy_h: float = 0.0
    _pad0: float = 0.0
    _pad1: float = 0.0
    reserved: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    def flatten(self) -> tuple[float, ...]:
        cx, cy = _pair(self.centroid_xy)
        if not isinstance(self.reserved, (tuple, list)) or len(self.reserved) != 4:
            reserved = (0.0, 0.0, 0.0, 0.0)
        else:
            reserved = tuple(_finite(item, 0.0) for item in self.reserved)
        return (
            cx,
            cy,
            _finite(self.radius, 0.0),
            _finite(self.vertex_count, 0.0),
            _finite(self.winding_q, 0.0),
            _finite(self.generation, 0.0),
            _finite(self.cohesion_lambda2, 0.0),
            _finite(self.crystallinity, 0.0),
            _finite(self.active, 0.0),
            _finite(self.entropy_h, 0.0),
            _finite(self._pad0, 0.0),
            _finite(self._pad1, 0.0),
            reserved[0],
            reserved[1],
            reserved[2],
            reserved[3],
        )

    def pack(self) -> bytes:
        return struct.pack("<16f", *self.flatten())

    @classmethod
    def from_values(cls, values: Sequence[float]) -> Tier3MythGpu:
        if len(values) != 16:
            raise ValueError("Tier3MythGpu requires exactly 16 floats")
        return cls(
            centroid_xy=(float(values[0]), float(values[1])),
            radius=float(values[2]),
            vertex_count=float(values[3]),
            winding_q=float(values[4]),
            generation=float(values[5]),
            cohesion_lambda2=float(values[6]),
            crystallinity=float(values[7]),
            active=float(values[8]),
            entropy_h=float(values[9]),
            _pad0=float(values[10]),
            _pad1=float(values[11]),
            reserved=(
                float(values[12]),
                float(values[13]),
                float(values[14]),
                float(values[15]),
            ),
        )


class UnpackedLexicon(dict[str, Any]):
    """Mapping + attribute view of one decoded 2,880-byte lexicon UBO."""

    def __init__(
        self,
        globals_block: LexiconGlobals,
        glyphs: Sequence[Tier1GlyphGpu],
        bridges: Sequence[Tier2BridgeGpu],
        myths: Sequence[Tier3MythGpu],
    ) -> None:
        super().__init__(
            globals=globals_block,
            glyphs=tuple(glyphs),
            bridges=tuple(bridges),
            myths=tuple(myths),
        )

    @property
    def globals(self) -> LexiconGlobals:
        return self["globals"]

    @property
    def glyphs(self) -> tuple[Tier1GlyphGpu, ...]:
        return self["glyphs"]

    @property
    def bridges(self) -> tuple[Tier2BridgeGpu, ...]:
        return self["bridges"]

    @property
    def myths(self) -> tuple[Tier3MythGpu, ...]:
        return self["myths"]

    def as_dict(self) -> dict[str, Any]:
        return {
            "globals": self["globals"],
            "glyphs": list(self["glyphs"]),
            "bridges": list(self["bridges"]),
            "myths": list(self["myths"]),
        }


def _glyph_positions(grammar: Any) -> dict[str, tuple[float, float]]:
    positions: dict[str, tuple[float, float]] = {}
    glyphs = getattr(grammar, "glyphs", ()) if grammar is not None else ()
    for glyph in glyphs:
        glyph_id = str(getattr(glyph, "glyph_id", ""))
        if glyph_id and glyph_id not in positions:
            positions[glyph_id] = _pair(getattr(glyph, "pos_xy", (0.0, 0.0)))
    return positions


def _fallback_seat_xy(glyph_id: str) -> tuple[float, float]:
    if glyph_id.startswith("seat_"):
        try:
            seat = int(glyph_id[5:])
        except ValueError:
            return (0.0, 0.0)
        if 0 <= seat < 7:
            angle = -0.5 * math.pi + seat * 2.0 * math.pi / 7.0
            radius = 0.55
            return (radius * math.cos(angle), radius * math.sin(angle))
    return (0.0, 0.0)


def _position_for(
    glyph_id: str, positions: Mapping[str, tuple[float, float]]
) -> tuple[float, float]:
    if glyph_id in positions:
        return positions[glyph_id]
    return _fallback_seat_xy(glyph_id)


def _glyph_slot(glyph: Any) -> Tier1GlyphGpu:
    return Tier1GlyphGpu(
        pos_xy=_pair(getattr(glyph, "pos_xy", (0.0, 0.0))),
        base_radius=_finite(getattr(glyph, "base_radius", 0.0), 0.0),
        fold_p=_finite(getattr(glyph, "fold_p", 0.0), 0.0),
        chirality=_finite(getattr(glyph, "chirality", 1.0), 1.0),
        radial_freq=_finite(getattr(glyph, "radial_freq", 1.0), 1.0),
        prosody_curve=_prosody_scalar(getattr(glyph, "prosody_curve", 0.0)),
        crystallinity=_finite(getattr(glyph, "crystallinity", 0.0), 0.0),
        env_filigree=_finite(getattr(glyph, "env_filigree", 0.0), 0.0),
        vitality_q=_finite(getattr(glyph, "vitality_q", 0.0), 0.0),
        generation=_finite(getattr(glyph, "generation", 0), 0.0),
        anchor_seat=_finite(getattr(glyph, "anchor_seat", 0), 0.0),
    )


def _bridge_slot(
    bridge: Any, positions: Mapping[str, tuple[float, float]]
) -> Tier2BridgeGpu:
    src_id = str(getattr(bridge, "src_id", ""))
    dst_id = str(getattr(bridge, "dst_id", ""))
    return Tier2BridgeGpu(
        src_xy=_position_for(src_id, positions),
        dst_xy=_position_for(dst_id, positions),
        weight=_finite(getattr(bridge, "weight", 0.0), 0.0),
        strand_count=float(
            max(1, min(4, round(_finite(getattr(bridge, "strand_count", 1), 1.0))))
        ),
        echo_lag_s=_finite(getattr(bridge, "echo_lag_s", 0.0), 0.0),
        twist_rate=_finite(getattr(bridge, "twist_rate", 0.0), 0.0),
        contracted_factor=_finite(
            getattr(bridge, "contracted_factor", 1.0), 1.0
        ),
        generations_reinforced=_finite(
            getattr(bridge, "generations_reinforced", 0), 0.0
        ),
        _pad0=0.0,
        _pad1=0.0,
    )


def _myth_slot(
    myth: Any, positions: Mapping[str, tuple[float, float]]
) -> Tier3MythGpu:
    cycle = tuple(getattr(myth, "cycle_ids", ()) or ())
    points = [_position_for(str(glyph_id), positions) for glyph_id in cycle]
    if points:
        cx = sum(point[0] for point in points) / len(points)
        cy = sum(point[1] for point in points) / len(points)
        radius = max(math.hypot(x - cx, y - cy) for x, y in points)
    else:
        cx, cy, radius = 0.0, 0.0, 0.0
    return Tier3MythGpu(
        centroid_xy=(_finite(cx, 0.0), _finite(cy, 0.0)),
        radius=_finite(radius, 0.0),
        vertex_count=float(len(cycle)),
        winding_q=_finite(getattr(myth, "winding_q", 0), 0.0),
        generation=_finite(getattr(myth, "generation", 0), 0.0),
        cohesion_lambda2=_finite(getattr(myth, "cohesion_lambda2", 0.0), 0.0),
        crystallinity=_finite(getattr(myth, "crystallinity", 0.0), 0.0),
        active=1.0 if bool(getattr(myth, "active", False)) else 0.0,
        entropy_h=_finite(getattr(myth, "entropy_h", 0.0), 0.0),
        _pad0=0.0,
        _pad1=0.0,
        reserved=(0.0, 0.0, 0.0, 0.0),
    )


def _globals_for_cue(
    cue: DownwardCue, time_s: float, disc_radius: float
) -> LexiconGlobals:
    hecde = cue.hecde
    grammar = cue.glyph_grammar
    glyphs = getattr(grammar, "glyphs", ()) if grammar is not None else ()
    bridges = getattr(grammar, "bridges", ()) if grammar is not None else ()
    myths = getattr(grammar, "myths", ()) if grammar is not None else ()
    flags = 0
    if hecde is not None and bool(hecde.cbf_intervened):
        flags |= FLAG_CBF_INTERVENED
    if bool(cue.honest_gate_passed):
        flags |= FLAG_HONEST_GATE_PASSED
    if bool(cue.unblocked):
        flags |= FLAG_UNBLOCKED
    if bool(cue.lineage_bloom_active):
        flags |= FLAG_LINEAGE_BLOOM_ACTIVE
    if bool(cue.trickster_active):
        flags |= FLAG_TRICKSTER_ACTIVE
    phase_value = getattr(cue.phase, "value", str(cue.phase))
    phase_code = PHASE_CODES.get(str(phase_value), 0.0)
    if cue.swap_pair is None:
        swap_from, swap_to = -1.0, -1.0
    else:
        swap_from = _finite(cue.swap_pair[0], -1.0)
        swap_to = _finite(cue.swap_pair[1], -1.0)
    return LexiconGlobals(
        time_s=_finite(time_s, 0.0),
        disc_radius=_finite(disc_radius, 1.0),
        ember_dim_factor=_finite(cue.ember_dim_factor, 1.0),
        perceptual_gain=_finite(cue.perceptual_gain, 1.0),
        mandala_erosion=_finite(cue.mandala_erosion, 0.0),
        cbf_min_slack=_finite(hecde.cbf_min_slack, 0.0) if hecde is not None else 0.0,
        ftle=_finite(hecde.ftle, 0.0) if hecde is not None else 0.0,
        b_param=_finite(hecde.b_param, 0.0) if hecde is not None else 0.0,
        n_glyphs=min(len(glyphs), MAX_GLYPHS),
        n_bridges=min(len(bridges), MAX_BRIDGES),
        n_myths=min(len(myths), MAX_MYTHS),
        flags=flags,
        phase=phase_code,
        swap_from=swap_from,
        swap_to=swap_to,
        distill_generation=(
            int(getattr(grammar, "distill_generation", 0))
            if grammar is not None
            else 0
        ),
    )


def pack_lexicon_ubo(
    cue: DownwardCue, *, time_s: float = 0.0, disc_radius: float = 1.0
) -> bytes:
    """Pack one ``DownwardCue`` into an exact 2,880-byte WebGPU lexicon UBO."""
    if not isinstance(cue, DownwardCue):
        raise TypeError("cue must be a DownwardCue")
    globals_block = _globals_for_cue(cue, time_s, disc_radius)
    buffer = bytearray(UBO_TOTAL_BYTES)
    struct.pack_into("<16f", buffer, GLOBALS_OFFSET, *globals_block.flatten())
    grammar = cue.glyph_grammar
    glyphs = tuple(getattr(grammar, "glyphs", ())) if grammar is not None else ()
    bridges = tuple(getattr(grammar, "bridges", ())) if grammar is not None else ()
    myths = tuple(getattr(grammar, "myths", ())) if grammar is not None else ()
    positions = _glyph_positions(grammar)
    for slot, glyph in enumerate(glyphs[:MAX_GLYPHS]):
        offset = GLYPHS_OFFSET + slot * GLYPH_SLOT_BYTES
        struct.pack_into("<12f", buffer, offset, *_glyph_slot(glyph).flatten())
    for slot, bridge in enumerate(bridges[:MAX_BRIDGES]):
        offset = BRIDGES_OFFSET + slot * BRIDGE_SLOT_BYTES
        struct.pack_into(
            "<12f", buffer, offset, *_bridge_slot(bridge, positions).flatten()
        )
    for slot, myth in enumerate(myths[:MAX_MYTHS]):
        offset = MYTHS_OFFSET + slot * MYTH_SLOT_BYTES
        struct.pack_into(
            "<16f", buffer, offset, *_myth_slot(myth, positions).flatten()
        )
    raw = bytes(buffer)
    if len(raw) != UBO_TOTAL_BYTES:
        raise AssertionError("lexicon UBO size invariant violated")
    return raw


def unpack_lexicon_ubo(data: bytes) -> UnpackedLexicon:
    """Decode a 2,880-byte lexicon UBO into typed mappings/dataclasses."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("lexicon UBO data must be bytes-like")
    raw = bytes(data)
    if len(raw) != UBO_TOTAL_BYTES:
        raise ValueError(
            f"lexicon UBO must be exactly {UBO_TOTAL_BYTES} bytes, got {len(raw)}"
        )
    globals_block = LexiconGlobals.from_rows(
        struct.unpack_from("<16f", raw, GLOBALS_OFFSET)
    )
    glyphs = tuple(
        Tier1GlyphGpu.from_values(
            struct.unpack_from("<12f", raw, GLYPHS_OFFSET + slot * GLYPH_SLOT_BYTES)
        )
        for slot in range(MAX_GLYPHS)
    )
    bridges = tuple(
        Tier2BridgeGpu.from_values(
            struct.unpack_from("<12f", raw, BRIDGES_OFFSET + slot * BRIDGE_SLOT_BYTES)
        )
        for slot in range(MAX_BRIDGES)
    )
    myths = tuple(
        Tier3MythGpu.from_values(
            struct.unpack_from("<16f", raw, MYTHS_OFFSET + slot * MYTH_SLOT_BYTES)
        )
        for slot in range(MAX_MYTHS)
    )
    return UnpackedLexicon(globals_block, glyphs, bridges, myths)


def pack_projection_ubo(
    projection: LexiconProjection, *, time_s: float = 0.0
) -> bytes:
    """Pack one ``LexiconProjection`` into the existing 2,880-byte lexicon UBO.

    The WGSL struct is unchanged; only the *interpretation* of the same words
    differs (tagged by ``FLAG_PROJECTION_MODE`` in ``counts.w``).  Globals follow
    :data:`PROJECTION_GLOBAL_BINDINGS`; glyph/bridge/myth slots are written in
    ``docs/LEXICON_UBO_SPEC.md`` word order (``v0..v2`` / ``v0..v3``) at the
    existing offsets/sizes (48 B / 48 B / 64 B).  ``mean_depth_norm`` is IR-only.
    """
    if not isinstance(projection, LexiconProjection):
        raise TypeError("projection must be a LexiconProjection")
    flags = FLAG_PROJECTION_MODE
    if bool(projection.taboo_hush_active):
        flags |= FLAG_TABOO_HUSH
    globals_words = (
        _finite(time_s, 0.0),
        _unit(projection.mean_solidity),
        _unit(projection.global_jitter),
        _unit(projection.honest_pass_ratio),
        _unit(projection.mean_contraction_norm),
        _unit(projection.kula_circulation_ratio),
        _unit(projection.epoch_progress),
        _unit(projection.steering_alpha_l1),
        float(min(MAX_GLYPHS, projection.n_glyphs)),
        float(min(MAX_BRIDGES, projection.n_bridges)),
        float(min(MAX_MYTHS, projection.n_myths)),
        float(flags),
        _finite(projection.ritual_phase_id, 0.0),
        _finite(projection.governance_regime_id, 0.0),
        _unit(projection.kuramoto_order_r),
        _unit(projection.steering_alpha_l2),
    )
    buffer = bytearray(UBO_TOTAL_BYTES)
    struct.pack_into("<16f", buffer, GLOBALS_OFFSET, *globals_words)
    for slot, glyph in enumerate(projection.glyphs[:MAX_GLYPHS]):
        offset = GLYPHS_OFFSET + slot * GLYPH_SLOT_BYTES
        words = tuple(_finite(value, 0.0) for value in glyph.flatten())
        struct.pack_into("<12f", buffer, offset, *words)
    for slot, bridge in enumerate(projection.bridges[:MAX_BRIDGES]):
        offset = BRIDGES_OFFSET + slot * BRIDGE_SLOT_BYTES
        words = tuple(_finite(value, 0.0) for value in bridge.flatten())
        struct.pack_into("<12f", buffer, offset, *words)
    for slot, myth in enumerate(projection.myths[:MAX_MYTHS]):
        offset = MYTHS_OFFSET + slot * MYTH_SLOT_BYTES
        words = tuple(_finite(value, 0.0) for value in myth.flatten())
        struct.pack_into("<16f", buffer, offset, *words)
    raw = bytes(buffer)
    if len(raw) != UBO_TOTAL_BYTES:
        raise AssertionError("lexicon UBO size invariant violated")
    return raw


__all__ = [
    "BRIDGES_OFFSET",
    "BRIDGE_SLOT_BYTES",
    "FLAG_CBF_INTERVENED",
    "FLAG_HONEST_GATE_PASSED",
    "FLAG_LINEAGE_BLOOM_ACTIVE",
    "FLAG_PROJECTION_MODE",
    "FLAG_TABOO_HUSH",
    "FLAG_TRICKSTER_ACTIVE",
    "FLAG_UNBLOCKED",
    "GLOBALS_BYTES",
    "GLOBALS_OFFSET",
    "GLYPHS_OFFSET",
    "GLYPH_SLOT_BYTES",
    "LEXICON_GLOBALS_BYTES",
    "LEXICON_GLOBALS_OFFSET",
    "MAX_BRIDGES",
    "MAX_GLYPHS",
    "MAX_MYTHS",
    "MYTHS_OFFSET",
    "MYTH_SLOT_BYTES",
    "PHASE_CODES",
    "PROJECTION_GLOBAL_BINDINGS",
    "SLOT_BYTES",
    "SLOT_COUNTS",
    "SLOT_OFFSETS",
    "TIER1_GLYPHS_BYTES",
    "TIER1_GLYPHS_OFFSET",
    "TIER1_GLYPH_BYTES",
    "TIER1_GLYPH_MAX",
    "TIER2_BRIDGES_BYTES",
    "TIER2_BRIDGES_OFFSET",
    "TIER2_BRIDGE_BYTES",
    "TIER2_BRIDGE_MAX",
    "TIER3_MYTHS_BYTES",
    "TIER3_MYTHS_OFFSET",
    "TIER3_MYTH_BYTES",
    "TIER3_MYTH_MAX",
    "UBO_TOTAL_BYTES",
    "LexiconGlobals",
    "Tier1GlyphGpu",
    "Tier2BridgeGpu",
    "Tier3MythGpu",
    "UnpackedLexicon",
    "pack_lexicon_ubo",
    "pack_projection_ubo",
    "unpack_lexicon_ubo",
]
