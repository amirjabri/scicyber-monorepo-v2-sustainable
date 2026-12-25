"""Tier 2 visual lexicon projection IR (2,880-byte UBO semantics, pure stdlib).

Projects Tier 0 :class:`glyphlang.AnalogicalGlyph` proposals, Tier 1 verdict
scalars and surviving :class:`glyphlang.ClayTablet` epochs onto the slot
semantics of ``docs/LEXICON_UBO_SPEC.md``:

* up to 16 glyph nodes: west-arc source nodes (``r = 0.56``), east-arc target
  nodes (``r = 0.56``) and inner north/south pole-band falsifier anchors
  (``r = 0.28``), each carrying ``(solidity, jitter_amp)`` from
  :func:`epistemic_solidity`;
* up to 32 typed directed bridges (``1=ISOMORPHISM``, ``2=FALSIFIER_BOUND``,
  ``3=RUPTURE_REJECT``, ``4=KULA_REPAIR``) with deterministic eviction that
  keeps active ruptures and verified bridges first;
* up to 8 myth envelopes: slot 0 is the active reasoning envelope (carrying the
  mirror-curve unity coherence) and slots 1..7 are the most recent surviving
  ``ClayTablet`` epochs (oldest evicted first) with a lossless 16-bit glyph
  membership mask split into two 8-bit words;
* exactly one :class:`MirrorCurveTopology` weave from
  :func:`shamanic_engine.mirror_curve.kula_to_mirror_curve`.

Determinism: every scalar tie-breaker and visual seed uses
``glyphlang.canonical_sha256`` (through :func:`unit_hash`); zero ``random`` and
zero salted Python ``hash()``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from glyphlang import AnalogicalGlyph, ClayTablet, canonical_sha256

from shamanic_engine.latent_geometry import (
    LatentGeometryAssessment,
    normalized_surprise,
)
from shamanic_engine.mirror_curve import (
    MirrorCurveTopology,
    kula_to_mirror_curve,
    trace_mirror_curves,
)

MAX_GLYPHS = 16
MAX_BRIDGES = 32
MAX_MYTHS = 8

TAU = 6.283185307179586

DOMAIN_SOURCE = 1
DOMAIN_TARGET = 2
DOMAIN_FALSIFIER = 3

GLYPH_FLAG_ANCHOR = 1
GLYPH_FLAG_CONTESTED = 2
GLYPH_FLAG_FALSIFIED = 4

BRIDGE_ISOMORPHISM = 1
BRIDGE_FALSIFIER_BOUND = 2
BRIDGE_RUPTURE_REJECT = 3
BRIDGE_KULA_REPAIR = 4

BRIDGE_FLAG_KINTSUGI_GOLD = 1
BRIDGE_FLAG_STEERED_L12 = 2
BRIDGE_FLAG_CLAMPED = 4

VERDICT_NONE = 0
VERDICT_PASS = 1
VERDICT_BAD_MAP = 2
VERDICT_UNFALSIFIABLE = 3
VERDICT_SANDBOX_FAIL = 4
VERDICT_DIVERGENT = 5

#: Placement: source arc (west), target arc (east), falsifier inner pole band.
ARC_RADIUS = 0.56
POLE_RADIUS = 0.28
WEST_ARC_START_RAD = 5.0 * math.pi / 8.0
WEST_ARC_END_RAD = 11.0 * math.pi / 8.0
EAST_ARC_START_RAD = -3.0 * math.pi / 8.0
EAST_ARC_END_RAD = 3.0 * math.pi / 8.0
POLE_BAND_HALF_WIDTH_RAD = 0.35

GLYPH_RADIUS = 0.085
FALSIFIER_GLYPH_RADIUS = 0.07

#: Myth envelope geometry: unity ring, inner pole band, lineage epoch rings.
ENVELOPE_OUTER_RADIUS = 0.72
ENVELOPE_INNER_RADIUS = POLE_RADIUS
LINEAGE_RING_RADIUS = 0.88
LINEAGE_OUTER_RADIUS = 0.085
LINEAGE_INNER_RADIUS = 0.045
LINEAGE_EPOCH_SLOTS = MAX_MYTHS - 1

#: Phase-2 latent-geometry (Channel B) coupling bounds.
SURPRISE_HEAT_GAIN = 0.35
MANIFOLD_DRIFT_BOUND = 0.10

_DEFAULT_MIRROR_CURVE = trace_mirror_curves(3, 4)


def _finite(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _clamp01(value: object, default: float = 0.0) -> float:
    return max(0.0, min(1.0, _finite(value, default)))


def _rounded(value: object, default: float = 0.0) -> float:
    return round(_finite(value, default), 6)


def unit_hash(tag: str, key: str) -> float:
    """Hash-seed-invariant scalar in ``[0, 1]`` via ``canonical_sha256``."""
    digest = canonical_sha256({"tag": str(tag), "key": str(key)})
    return int(digest[:8], 16) / 0xFFFFFFFF


def _clean_rho(loop_contraction_log_ratio: object) -> float:
    """Coerce non-finite contraction telemetry to ``rho = +1.0`` (worst case)."""
    try:
        rho = float(loop_contraction_log_ratio)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 1.0
    return rho if math.isfinite(rho) else 1.0


def epistemic_solidity(
    loop_contraction_log_ratio: float, honest_passed: bool
) -> tuple[float, float]:
    """Return ``(solidity, jitter_amp)`` per ``docs/LEXICON_UBO_SPEC.md`` section 3.

    ``s_loop(rho) = clamp((0.25 - rho) / 0.85, 0, 1)``; a verified PASS uses
    ``s_loop`` while any ``GL-HONEST-06`` FAIL caps ``solidity <= 0.25`` and
    raises ``jitter_amp``.  Non-finite contraction coerces to ``rho = +1.0``
    yielding ``(0.0, 1.0)``.
    """
    rho = _clean_rho(loop_contraction_log_ratio)
    s_loop = max(0.0, min(1.0, (0.25 - rho) / 0.85))
    if honest_passed:
        solidity = s_loop
    else:
        solidity = min(0.25, 0.5 * s_loop)
    penalty = 0.0 if honest_passed else 0.35
    jitter_amp = max(0.0, min(1.0, 1.0 - solidity + penalty))
    return (solidity, jitter_amp)


@dataclass(frozen=True, slots=True)
class AnalogyVerdict:
    """Verdict bundle feeding the typed bridge triple of one analogy."""

    honest_passed: bool = True
    loop_contraction: float = 0.0
    verdict_code: int = VERDICT_PASS
    kintsugi_gold: bool = False
    steered_l12: bool = False
    clamped: bool = False


@dataclass(frozen=True, slots=True)
class GlyphNodeSpec:
    """One Tier-1 glyph node (48-byte slot: words v0/v1/v2 of the UBO spec)."""

    canonical_name: str
    domain_kind: int
    pos_xy: tuple[float, float]
    radius: float
    solidity: float
    epistemic_heat: float
    seat_phase_rad: float
    glyph_seed: float
    honest_passed: bool
    depth_norm: float
    lineage_persistence: float
    is_anchor: bool = False
    contested: bool = False
    falsified: bool = False
    honest_incident_count: int = 0
    degree: int = 0
    node_digest: str = ""

    @property
    def flags(self) -> int:
        bits = 0
        if self.is_anchor:
            bits |= GLYPH_FLAG_ANCHOR
        if self.contested:
            bits |= GLYPH_FLAG_CONTESTED
        if self.falsified:
            bits |= GLYPH_FLAG_FALSIFIED
        return bits

    def eviction_key(self) -> tuple[object, ...]:
        """Ascending key: anchor, honest incidents, degree, canonical name."""
        return (
            0 if self.is_anchor else 1,
            -int(self.honest_incident_count),
            -int(self.degree),
            self.canonical_name,
        )

    def flatten(self) -> tuple[float, ...]:
        """Spec word order: ``v0`` geometry/type, ``v1`` honesty/seed, ``v2``."""
        return (
            float(self.pos_xy[0]),
            float(self.pos_xy[1]),
            float(self.radius),
            float(self.domain_kind),
            float(self.solidity),
            float(self.epistemic_heat),
            float(self.seat_phase_rad),
            float(self.glyph_seed),
            1.0 if self.honest_passed else 0.0,
            float(self.depth_norm),
            float(self.lineage_persistence),
            float(self.flags),
        )


@dataclass(frozen=True, slots=True)
class BridgeEdgeSpec:
    """One Tier-2 typed directed bridge (48-byte slot: words v0/v1/v2)."""

    src_name: str
    dst_name: str
    src_slot: int
    dst_slot: int
    weight: float
    bridge_kind: int
    solidity: float
    contraction_norm: float
    steering_alpha: float
    arc_curvature: float
    kula_cycle_member: bool
    verdict_code: int
    jitter_amp: float
    kintsugi_gold: bool = False
    steered_l12: bool = False
    clamped: bool = False
    honest_passed: bool = True

    @property
    def flags(self) -> int:
        bits = 0
        if self.kintsugi_gold:
            bits |= BRIDGE_FLAG_KINTSUGI_GOLD
        if self.steered_l12:
            bits |= BRIDGE_FLAG_STEERED_L12
        if self.clamped:
            bits |= BRIDGE_FLAG_CLAMPED
        return bits

    def eviction_key(self) -> tuple[object, ...]:
        """Ascending key: active ruptures, verified, weight, slots, kind."""
        return (
            0 if self.bridge_kind == BRIDGE_RUPTURE_REJECT else 1,
            0 if self.honest_passed else 1,
            -float(self.weight),
            int(self.src_slot),
            int(self.dst_slot),
            int(self.bridge_kind),
        )

    def flatten(self) -> tuple[float, ...]:
        """Spec word order: ``v0`` slots/kind, ``v1`` honesty/steering, ``v2``."""
        return (
            float(self.src_slot),
            float(self.dst_slot),
            float(self.weight),
            float(self.bridge_kind),
            float(self.solidity),
            float(self.contraction_norm),
            float(self.steering_alpha),
            float(self.arc_curvature),
            1.0 if self.kula_cycle_member else 0.0,
            float(self.verdict_code),
            float(self.jitter_amp),
            float(self.flags),
        )


@dataclass(frozen=True, slots=True)
class MythEnvelopeSpec:
    """One Tier-3 myth envelope (64-byte slot: words v0..v3).

    Slot 0 (``is_active_envelope=True``) is the active reasoning envelope: its
    ``outer_radius`` is the mirror-curve unity ring radius and word ``v3.z``
    (``seal_seed_a``) carries ``float(mirror_curve.component_count)`` so the
    shader can segment the ring when the weave splits.  Slots 1..7 are
    surviving ``ClayTablet`` lineage epochs; ``v3.x`` / ``v3.y`` hold the
    16-bit glyph membership mask split into two exact 8-bit integers
    (``0..255``) for lossless ``f32`` storage.
    """

    center_x: float = 0.0
    center_y: float = 0.0
    outer_radius: float = 0.0
    inner_radius: float = 0.0
    regime_code: float = 0.0
    phase_code: float = 0.0
    survival_score: float = 0.0
    erosion_level: float = 0.0
    kula_ratio: float = 0.0
    mean_contraction: float = 0.0
    taboo_locked: bool = False
    epoch_age_norm: float = 0.0
    glyph_mask_lo: int = 0
    glyph_mask_hi: int = 0
    seal_seed_a: float = 0.0
    seal_seed_b: float = 0.0
    is_active_envelope: bool = False
    epoch: int = 0

    def glyph_mask(self) -> int:
        """Reassemble the 16-bit glyph membership mask from its 8-bit halves."""
        return (int(self.glyph_mask_lo) & 0xFF) | (
            (int(self.glyph_mask_hi) & 0xFF) << 8
        )

    def flatten(self) -> tuple[float, ...]:
        """Spec word order ``v0..v3`` (16 floats)."""
        return (
            float(self.center_x),
            float(self.center_y),
            float(self.outer_radius),
            float(self.inner_radius),
            float(self.regime_code),
            float(self.phase_code),
            float(self.survival_score),
            float(self.erosion_level),
            float(self.kula_ratio),
            float(self.mean_contraction),
            1.0 if self.taboo_locked else 0.0,
            float(self.epoch_age_norm),
            float(int(self.glyph_mask_lo) & 0xFF),
            float(int(self.glyph_mask_hi) & 0xFF),
            float(self.seal_seed_a),
            float(self.seal_seed_b),
        )


def _check_finite(values: Sequence[float], label: str) -> None:
    for value in values:
        if not math.isfinite(float(value)):
            raise ValueError(f"{label} contains a non-finite channel")


@dataclass(frozen=True, slots=True)
class LexiconProjection:
    """Frozen visual lexicon IR (caps: 16 glyphs, 32 bridges, 8 myths).

    ``mean_depth_norm`` is an IR-only aggregate scalar: it is intentionally not
    bound into the 16-float globals block (per-glyph ``depth_norm`` travels in
    glyph word ``v2``); see ``pack_projection_ubo`` in the Tier-3 stage.
    """

    glyphs: tuple[GlyphNodeSpec, ...] = ()
    bridges: tuple[BridgeEdgeSpec, ...] = ()
    myths: tuple[MythEnvelopeSpec, ...] = ()
    mirror_curve: MirrorCurveTopology = _DEFAULT_MIRROR_CURVE
    honest_pass_ratio: float = 0.0
    mean_solidity: float = 0.0
    mean_contraction_norm: float = 0.0
    mean_depth_norm: float = 0.0
    global_jitter: float = 1.0
    steering_alpha_l1: float = 0.0
    steering_alpha_l2: float = 0.0
    kuramoto_order_r: float = 0.0
    kula_circulation_ratio: float = 0.0
    ritual_phase_id: float = 0.0
    governance_regime_id: float = 0.0
    taboo_hush_active: bool = False
    epoch_progress: float = 0.0
    rupture_count: int = 0
    seed_digest: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.mirror_curve, MirrorCurveTopology):
            raise TypeError("mirror_curve must be a MirrorCurveTopology")
        if len(self.glyphs) > MAX_GLYPHS:
            raise ValueError(
                f"LexiconProjection allows at most {MAX_GLYPHS} glyphs, "
                f"got {len(self.glyphs)}"
            )
        if len(self.bridges) > MAX_BRIDGES:
            raise ValueError(
                f"LexiconProjection allows at most {MAX_BRIDGES} bridges, "
                f"got {len(self.bridges)}"
            )
        if len(self.myths) > MAX_MYTHS:
            raise ValueError(
                f"LexiconProjection allows at most {MAX_MYTHS} myths, "
                f"got {len(self.myths)}"
            )
        for spec in self.glyphs:
            _check_finite(spec.flatten(), f"glyph {spec.canonical_name!r}")
        for spec in self.bridges:
            _check_finite(
                spec.flatten(), f"bridge {spec.src_name!r}->{spec.dst_name!r}"
            )
        for index, spec in enumerate(self.myths):
            _check_finite(spec.flatten(), f"myth[{index}]")
        scalars: tuple[object, ...] = (
            self.honest_pass_ratio,
            self.mean_solidity,
            self.mean_contraction_norm,
            self.mean_depth_norm,
            self.global_jitter,
            self.steering_alpha_l1,
            self.steering_alpha_l2,
            self.kuramoto_order_r,
            self.kula_circulation_ratio,
            self.ritual_phase_id,
            self.governance_regime_id,
            self.epoch_progress,
        )
        for value in scalars:
            try:
                finite = math.isfinite(float(value))  # type: ignore[arg-type]
            except (TypeError, ValueError):
                finite = False
            if not finite:
                raise ValueError("LexiconProjection scalar channels must be finite")

    @property
    def n_glyphs(self) -> int:
        return len(self.glyphs)

    @property
    def n_bridges(self) -> int:
        return len(self.bridges)

    @property
    def n_myths(self) -> int:
        return len(self.myths)


@dataclass(slots=True)
class _NodeAccumulator:
    canonical_name: str
    domain_kind: int
    node_digest: str
    solidities: list[float] = field(default_factory=list)
    honest_incidents: int = 0
    verified_incidents: int = 0
    degree: int = 0
    contested: bool = False
    falsified: bool = False
    is_anchor: bool = False


@dataclass(frozen=True, slots=True)
class _AnalogyMeta:
    src_name: str
    dst_name: str
    falsifier_name: str
    solidity: float
    jitter_amp: float
    contraction_norm: float
    honest_passed: bool
    verdict_code: int
    verified: bool
    verdict_flags: int


def _node_placement(name: str, domain_kind: int) -> tuple[float, float]:
    """Deterministic arc/pole placement from ``unit_hash`` (spec section 4)."""
    u = unit_hash("pos", name)
    if domain_kind == DOMAIN_SOURCE:
        theta = WEST_ARC_START_RAD + u * (WEST_ARC_END_RAD - WEST_ARC_START_RAD)
        radius = ARC_RADIUS
    elif domain_kind == DOMAIN_TARGET:
        theta = EAST_ARC_START_RAD + u * (EAST_ARC_END_RAD - EAST_ARC_START_RAD)
        radius = ARC_RADIUS
    else:
        north = unit_hash("pole", name) < 0.5
        base = 0.5 * math.pi if north else -0.5 * math.pi
        theta = base + (u - 0.5) * 2.0 * POLE_BAND_HALF_WIDTH_RAD
        radius = POLE_RADIUS
    return (round(radius * math.cos(theta), 6), round(radius * math.sin(theta), 6))


def project_analogical_lexicon(
    analogies: Sequence[AnalogicalGlyph] = (),
    *,
    verdicts: Sequence[AnalogyVerdict] | None = None,
    tablets: Sequence[ClayTablet] = (),
    kula_circulation_ratio: float = 1.0,
    rupture_count: int = 0,
    seed_digest: str = "",
    steering_alpha_l1: float = 0.0,
    steering_alpha_l2: float = 0.0,
    kuramoto_order_r: float = 1.0,
    ritual_phase_id: float = 0.0,
    governance_regime_id: float = 0.0,
    taboo_hush_active: bool = False,
    epoch_progress: float = 0.0,
    latent_assessment: LatentGeometryAssessment | None = None,
    rows: int = 3,
    cols: int = 4,
) -> LexiconProjection:
    """Project analogical glyphs, verdicts and tablets onto a lexicon IR.

    Geometry: ``source:<domain>`` nodes on the west arc (``r = 0.56``),
    ``target:<domain>`` nodes on the east arc (``r = 0.56``) and
    ``falsifier:<digest8>`` anchors on the inner north/south pole band
    (``r = 0.28``).  Each analogy emits an ``ISOMORPHISM`` bridge
    (source -> target) and a ``FALSIFIER_BOUND`` bridge (falsifier -> target);
    any non-verified verdict additionally emits an active ``RUPTURE_REJECT``
    bridge, and a degraded weave (``Kula < 0.55``, ruptures or a split mirror
    curve) emits ``KULA_REPAIR`` bridges linking ``target_i -> source_(i+1)``.

    An optional ``latent_assessment`` (Channel-B JEPA seam) smoothly elevates
    glyph ``epistemic_heat`` with normalized ``surprise_score`` and applies a
    bounded ``(manifold_x, manifold_y)`` drift to the active myth envelope
    center ONLY; it never alters Channel-A glyph/bridge syntax nor the
    ``GL-HONEST-06`` ``solidity`` / ``jitter_amp`` channels.
    """
    items = tuple(analogies)
    for index, item in enumerate(items):
        if not isinstance(item, AnalogicalGlyph):
            raise TypeError(f"analogy {index} must be an AnalogicalGlyph")
    if verdicts is None:
        verdict_list = tuple(AnalogyVerdict() for _ in items)
    else:
        verdict_list = tuple(verdicts)
        for index, verdict in enumerate(verdict_list):
            if not isinstance(verdict, AnalogyVerdict):
                raise TypeError(f"verdict {index} must be an AnalogyVerdict")
        if len(verdict_list) != len(items):
            raise ValueError("verdicts must align one-to-one with analogies")
    tablets_list = tuple(tablets)
    for index, tablet in enumerate(tablets_list):
        if not isinstance(tablet, ClayTablet):
            raise TypeError(f"tablet {index} must be a glyphlang.ClayTablet")
    if latent_assessment is not None and not isinstance(
        latent_assessment, LatentGeometryAssessment
    ):
        raise TypeError("latent_assessment must be a LatentGeometryAssessment")
    surprise_heat = (
        SURPRISE_HEAT_GAIN * normalized_surprise(latent_assessment.surprise_score)
        if latent_assessment is not None
        else 0.0
    )
    if latent_assessment is not None:
        manifold_x = max(
            -MANIFOLD_DRIFT_BOUND,
            min(MANIFOLD_DRIFT_BOUND, _finite(latent_assessment.manifold_x, 0.0)),
        )
        manifold_y = max(
            -MANIFOLD_DRIFT_BOUND,
            min(MANIFOLD_DRIFT_BOUND, _finite(latent_assessment.manifold_y, 0.0)),
        )
    else:
        manifold_x = 0.0
        manifold_y = 0.0

    kula = _clamp01(kula_circulation_ratio, 0.0)
    ruptures = max(0, int(_finite(rupture_count, 0.0)))
    seed = str(seed_digest) or canonical_sha256(
        {"analogies": sorted(item.digest() for item in items)}
    )
    mirror = kula_to_mirror_curve(kula, ruptures, seed, rows=rows, cols=cols)
    kula_intact = bool(mirror.is_monolinear and kula >= 0.55)
    degraded = bool(kula < 0.55 or ruptures > 0 or not mirror.is_monolinear)

    nodes: dict[str, _NodeAccumulator] = {}

    def touch(
        name: str, kind: int, digest: str, *, anchor: bool = False
    ) -> _NodeAccumulator:
        existing = nodes.get(name)
        if existing is None:
            existing = _NodeAccumulator(
                canonical_name=name,
                domain_kind=kind,
                node_digest=digest,
                is_anchor=anchor,
            )
            nodes[name] = existing
        return existing

    metas: list[_AnalogyMeta] = []
    for item, verdict in zip(items, verdict_list):
        honest = bool(verdict.honest_passed)
        rho = _clean_rho(verdict.loop_contraction)
        solidity, jitter = epistemic_solidity(rho, honest)
        code = int(_finite(verdict.verdict_code, float(VERDICT_NONE)))
        verified = honest and code in (VERDICT_PASS, VERDICT_NONE)
        contested = code in (VERDICT_BAD_MAP, VERDICT_DIVERGENT, VERDICT_SANDBOX_FAIL)
        verdict_flags = 0
        if verdict.kintsugi_gold:
            verdict_flags |= BRIDGE_FLAG_KINTSUGI_GOLD
        if verdict.steered_l12:
            verdict_flags |= BRIDGE_FLAG_STEERED_L12
        if verdict.clamped:
            verdict_flags |= BRIDGE_FLAG_CLAMPED
        src_name = f"source:{item.source_domain}"
        dst_name = f"target:{item.target_domain}"
        falsifier_name = f"falsifier:{item.digest()[:8]}"
        src_node = touch(
            src_name, DOMAIN_SOURCE, canonical_sha256({"domain_node": src_name})
        )
        dst_node = touch(
            dst_name, DOMAIN_TARGET, canonical_sha256({"domain_node": dst_name})
        )
        fals_node = touch(falsifier_name, DOMAIN_FALSIFIER, item.digest(), anchor=True)
        for node in (src_node, dst_node, fals_node):
            node.solidities.append(solidity)
            node.degree += 1
            node.contested = node.contested or contested
            if honest:
                node.honest_incidents += 1
            if verified:
                node.verified_incidents += 1
        dst_node.falsified = dst_node.falsified or (not honest)
        metas.append(
            _AnalogyMeta(
                src_name=src_name,
                dst_name=dst_name,
                falsifier_name=falsifier_name,
                solidity=round(solidity, 6),
                jitter_amp=round(jitter, 6),
                contraction_norm=round(min(1.0, abs(rho)), 6),
                honest_passed=honest,
                verdict_code=code,
                verified=verified,
                verdict_flags=verdict_flags,
            )
        )

    def build_node(acc: _NodeAccumulator) -> GlyphNodeSpec:
        solidity = (
            round(sum(acc.solidities) / len(acc.solidities), 6)
            if acc.solidities
            else 0.0
        )
        honest_all = bool(acc.degree) and acc.honest_incidents == acc.degree
        depth = round(acc.verified_incidents / acc.degree, 6) if acc.degree else 0.0
        lineage = 0.0
        if tablets_list:
            hits = sum(
                1
                for tablet in tablets_list
                if acc.node_digest in tablet.surviving_glyph_digests
            )
            lineage = round(min(1.0, hits / len(tablets_list)), 6)
        return GlyphNodeSpec(
            canonical_name=acc.canonical_name,
            domain_kind=acc.domain_kind,
            pos_xy=_node_placement(acc.canonical_name, acc.domain_kind),
            radius=(
                FALSIFIER_GLYPH_RADIUS
                if acc.domain_kind == DOMAIN_FALSIFIER
                else GLYPH_RADIUS
            ),
            solidity=solidity,
            epistemic_heat=round(min(1.0, (1.0 - solidity) + surprise_heat), 6),
            seat_phase_rad=round(unit_hash("seat_phase", acc.canonical_name) * TAU, 6),
            glyph_seed=round(unit_hash("glyph_seed", acc.canonical_name), 6),
            honest_passed=honest_all,
            depth_norm=depth,
            lineage_persistence=lineage,
            is_anchor=acc.is_anchor,
            contested=acc.contested,
            falsified=acc.falsified,
            honest_incident_count=acc.honest_incidents,
            degree=acc.degree,
            node_digest=acc.node_digest,
        )

    ranked_nodes = sorted(
        (build_node(acc) for acc in nodes.values()),
        key=lambda spec: spec.eviction_key(),
    )
    kept_nodes = tuple(
        sorted(ranked_nodes[:MAX_GLYPHS], key=lambda spec: spec.canonical_name)
    )
    slot_by_name = {spec.canonical_name: slot for slot, spec in enumerate(kept_nodes)}

    bridge_candidates: list[BridgeEdgeSpec] = []

    def add_bridge(
        src_name: str,
        dst_name: str,
        *,
        kind: int,
        weight: float,
        solidity: float,
        contraction_norm: float,
        steering_alpha: float,
        arc_key: str,
        kula_member: bool,
        verdict_code: int,
        jitter_amp: float,
        verdict_flags: int,
        honest_passed: bool,
    ) -> None:
        if src_name not in slot_by_name or dst_name not in slot_by_name:
            return
        bridge_candidates.append(
            BridgeEdgeSpec(
                src_name=src_name,
                dst_name=dst_name,
                src_slot=slot_by_name[src_name],
                dst_slot=slot_by_name[dst_name],
                weight=_rounded(weight),
                bridge_kind=kind,
                solidity=_rounded(solidity),
                contraction_norm=_rounded(contraction_norm),
                steering_alpha=_rounded(steering_alpha),
                arc_curvature=_rounded(unit_hash("arc", arc_key)),
                kula_cycle_member=bool(kula_member),
                verdict_code=int(verdict_code),
                jitter_amp=_rounded(jitter_amp),
                kintsugi_gold=bool(verdict_flags & BRIDGE_FLAG_KINTSUGI_GOLD),
                steered_l12=bool(verdict_flags & BRIDGE_FLAG_STEERED_L12),
                clamped=bool(verdict_flags & BRIDGE_FLAG_CLAMPED),
                honest_passed=bool(honest_passed),
            )
        )

    for index, meta in enumerate(metas):
        pair_key = f"{meta.src_name}->{meta.dst_name}"
        add_bridge(
            meta.src_name,
            meta.dst_name,
            kind=BRIDGE_ISOMORPHISM,
            weight=max(0.05, meta.solidity),
            solidity=meta.solidity,
            contraction_norm=meta.contraction_norm,
            steering_alpha=steering_alpha_l1,
            arc_key=pair_key,
            kula_member=kula_intact and meta.verified,
            verdict_code=meta.verdict_code,
            jitter_amp=meta.jitter_amp,
            verdict_flags=meta.verdict_flags,
            honest_passed=meta.honest_passed,
        )
        add_bridge(
            meta.falsifier_name,
            meta.dst_name,
            kind=BRIDGE_FALSIFIER_BOUND,
            weight=max(0.05, meta.solidity * 0.9),
            solidity=meta.solidity,
            contraction_norm=meta.contraction_norm,
            steering_alpha=steering_alpha_l1,
            arc_key=f"{meta.falsifier_name}->{meta.dst_name}",
            kula_member=kula_intact and meta.verified,
            verdict_code=meta.verdict_code,
            jitter_amp=meta.jitter_amp,
            verdict_flags=meta.verdict_flags,
            honest_passed=meta.honest_passed,
        )
        if not meta.verified:
            add_bridge(
                meta.src_name,
                meta.dst_name,
                kind=BRIDGE_RUPTURE_REJECT,
                weight=max(0.30, 1.0 - meta.solidity),
                solidity=meta.solidity,
                contraction_norm=meta.contraction_norm,
                steering_alpha=steering_alpha_l1,
                arc_key=f"rupture:{pair_key}",
                kula_member=False,
                verdict_code=meta.verdict_code,
                jitter_amp=1.0,
                verdict_flags=meta.verdict_flags,
                honest_passed=False,
            )
        if degraded and metas:
            next_src = f"source:{items[(index + 1) % len(metas)].source_domain}"
            repair_solidity = max(0.25, meta.solidity)
            add_bridge(
                meta.dst_name,
                next_src,
                kind=BRIDGE_KULA_REPAIR,
                weight=0.5 + 0.5 * kula,
                solidity=repair_solidity,
                contraction_norm=0.0,
                steering_alpha=steering_alpha_l2,
                arc_key=f"repair:{meta.dst_name}->{next_src}",
                kula_member=False,
                verdict_code=VERDICT_NONE,
                jitter_amp=1.0 - repair_solidity,
                verdict_flags=meta.verdict_flags & BRIDGE_FLAG_STEERED_L12,
                honest_passed=False,
            )

    kept_bridges = tuple(
        sorted(bridge_candidates, key=lambda spec: spec.eviction_key())[:MAX_BRIDGES]
    )

    count = len(metas)
    if count:
        honest_pass_ratio = round(
            sum(1 for meta in metas if meta.honest_passed) / count, 6
        )
        mean_contraction_norm = round(
            sum(meta.contraction_norm for meta in metas) / count, 6
        )
        global_jitter = round(sum(meta.jitter_amp for meta in metas) / count, 6)
    else:
        honest_pass_ratio = 0.0
        mean_contraction_norm = 0.0
        global_jitter = 1.0
    if kept_nodes:
        mean_solidity = round(
            sum(spec.solidity for spec in kept_nodes) / len(kept_nodes), 6
        )
        mean_depth_norm = round(
            sum(spec.depth_norm for spec in kept_nodes) / len(kept_nodes), 6
        )
    else:
        mean_solidity = 0.0
        mean_depth_norm = 0.0
    epoch_progress_clean = _clamp01(epoch_progress)
    ritual_phase_clean = _rounded(ritual_phase_id, 0.0)
    regime_clean = _rounded(governance_regime_id, 0.0)

    glyph_mask = 0
    for slot in range(len(kept_nodes)):
        glyph_mask |= 1 << slot
    envelope = MythEnvelopeSpec(
        center_x=round(manifold_x, 6),
        center_y=round(manifold_y, 6),
        outer_radius=ENVELOPE_OUTER_RADIUS,
        inner_radius=ENVELOPE_INNER_RADIUS,
        regime_code=regime_clean,
        phase_code=ritual_phase_clean,
        survival_score=honest_pass_ratio,
        erosion_level=round(1.0 - mean_solidity, 6),
        kula_ratio=kula,
        mean_contraction=mean_contraction_norm,
        taboo_locked=bool(taboo_hush_active),
        epoch_age_norm=epoch_progress_clean,
        glyph_mask_lo=glyph_mask & 0xFF,
        glyph_mask_hi=(glyph_mask >> 8) & 0xFF,
        # Active-envelope word v3.z carries the mirror-curve unity component
        # count (1.0 == monolinear weave; > 1.0 == segmented arcs).
        seal_seed_a=float(mirror.component_count),
        seal_seed_b=round(unit_hash("mirror_seed", seed), 6),
        is_active_envelope=True,
        epoch=0,
    )

    ordered_tablets = sorted(tablets_list, key=lambda t: (int(t.epoch), t.digest()))
    recent_tablets = ordered_tablets[-LINEAGE_EPOCH_SLOTS:]
    newest_epoch = int(recent_tablets[-1].epoch) if recent_tablets else 0
    myth_specs: list[MythEnvelopeSpec] = [envelope]
    for position, tablet in enumerate(recent_tablets):
        epoch_index = position + 1
        angle = TAU * epoch_index / float(MAX_MYTHS) + 0.35
        mask = 0
        for slot, spec in enumerate(kept_nodes):
            if spec.node_digest in tablet.surviving_glyph_digests:
                mask |= 1 << slot
        age_norm = max(
            0.0,
            min(1.0, 1.0 - (newest_epoch - int(tablet.epoch)) / float(LINEAGE_EPOCH_SLOTS)),
        )
        digest = tablet.digest()
        myth_specs.append(
            MythEnvelopeSpec(
                center_x=round(LINEAGE_RING_RADIUS * math.cos(angle), 6),
                center_y=round(LINEAGE_RING_RADIUS * math.sin(angle), 6),
                outer_radius=LINEAGE_OUTER_RADIUS,
                inner_radius=LINEAGE_INNER_RADIUS,
                regime_code=0.0,
                phase_code=0.0,
                survival_score=_clamp01(tablet.mean_kula_ratio),
                erosion_level=_clamp01(abs(_finite(tablet.mean_ftle, 0.0))),
                kula_ratio=_clamp01(tablet.mean_kula_ratio),
                mean_contraction=_rounded(tablet.mean_ftle, 0.0),
                taboo_locked=False,
                epoch_age_norm=round(age_norm, 6),
                glyph_mask_lo=mask & 0xFF,
                glyph_mask_hi=(mask >> 8) & 0xFF,
                seal_seed_a=round(unit_hash("tablet_seal_a", digest), 6),
                seal_seed_b=round(unit_hash("tablet_seal_b", digest), 6),
                is_active_envelope=False,
                epoch=int(tablet.epoch),
            )
        )

    return LexiconProjection(
        glyphs=kept_nodes,
        bridges=kept_bridges,
        myths=tuple(myth_specs),
        mirror_curve=mirror,
        honest_pass_ratio=honest_pass_ratio,
        mean_solidity=mean_solidity,
        mean_contraction_norm=mean_contraction_norm,
        mean_depth_norm=mean_depth_norm,
        global_jitter=global_jitter,
        steering_alpha_l1=_clamp01(steering_alpha_l1),
        steering_alpha_l2=_clamp01(steering_alpha_l2),
        kuramoto_order_r=_clamp01(kuramoto_order_r),
        kula_circulation_ratio=kula,
        ritual_phase_id=ritual_phase_clean,
        governance_regime_id=regime_clean,
        taboo_hush_active=bool(taboo_hush_active),
        epoch_progress=epoch_progress_clean,
        rupture_count=ruptures,
        seed_digest=seed,
    )


__all__ = [
    "ARC_RADIUS",
    "BRIDGE_FALSIFIER_BOUND",
    "BRIDGE_FLAG_CLAMPED",
    "BRIDGE_FLAG_KINTSUGI_GOLD",
    "BRIDGE_FLAG_STEERED_L12",
    "BRIDGE_ISOMORPHISM",
    "BRIDGE_KULA_REPAIR",
    "BRIDGE_RUPTURE_REJECT",
    "DOMAIN_FALSIFIER",
    "DOMAIN_SOURCE",
    "DOMAIN_TARGET",
    "ENVELOPE_INNER_RADIUS",
    "ENVELOPE_OUTER_RADIUS",
    "GLYPH_FLAG_ANCHOR",
    "GLYPH_FLAG_CONTESTED",
    "GLYPH_FLAG_FALSIFIED",
    "LINEAGE_EPOCH_SLOTS",
    "MAX_BRIDGES",
    "MAX_GLYPHS",
    "MAX_MYTHS",
    "POLE_RADIUS",
    "VERDICT_BAD_MAP",
    "VERDICT_DIVERGENT",
    "VERDICT_NONE",
    "VERDICT_PASS",
    "VERDICT_SANDBOX_FAIL",
    "VERDICT_UNFALSIFIABLE",
    "AnalogyVerdict",
    "BridgeEdgeSpec",
    "GlyphNodeSpec",
    "LexiconProjection",
    "MythEnvelopeSpec",
    "epistemic_solidity",
    "project_analogical_lexicon",
    "unit_hash",
]
