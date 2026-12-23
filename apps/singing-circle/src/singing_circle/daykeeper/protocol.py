"""The clay-tablet protocol: intents, utterances, and sealed cultural memory.

A tablet is the only artefact that outlives a generation, so its integrity rule
is deliberately blunt: **one canonical SHA-256 over the payload**, recomputed on
verification. There are no per-field hashes, because one digest cannot attribute
a mutation to a field and pretending otherwise would be a lie in the API.

What that buys and what it does not
-----------------------------------
A hash gate detects *change*; it does not prevent *forgery*. Anyone who rewrites
a field and recomputes the digest produces a different but self-consistent
tablet. That is the honest semantics, and ``verify_and_render_tablet`` says so
by returning ``(valid, fold, grid)`` rather than a field-level diagnosis.

Order is part of the payload. ``fire_clay_tablet`` sorts skills and lineage names
on the way in, and verification hashes them **as stored** -- so reordering a
stored tablet is a mutation like any other, not something verification quietly
normalises away.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from .contracts import SCHEMA_VERSION, BiomeSnapshot
from .loom import generate_16x16_loom, select_loom_fold

#: A tablet may only fire at or above this fold (``N >= 0.70``).
KILN_MIN_FOLD = 8
#: ... and only when the geometry was genuinely 4-dimensional.
KILN_MIN_D_EFF = 2.4

class IntentGlyph(StrEnum):
    """The six non-dominator opcodes. There is no ``COMMAND`` and never will be."""

    OFFER_FEAST = "offer_feast"
    WARN_DROUGHT = "warn_drought"
    CALL_MIRROR = "call_mirror"
    REQUEST_BRIDGE = "request_bridge"
    PROPOSE_COVENANT = "propose_covenant"
    GIFT_TABLET = "gift_tablet"


@dataclass(frozen=True)
class GlyphUtterance:
    """One symbolic packet: no prose, no dominant verbs, no invented names."""

    sender_biome: str
    target_biome: str
    day_index: int
    intent: IntentGlyph
    motif_tones: tuple[int, ...]
    loom_seed: tuple[int, int, int]
    novelty_n: float
    attached_tablet_hash: str | None = None
    schema_version: str = SCHEMA_VERSION


@dataclass(frozen=True)
class ClayTablet:
    """A sealed epoch: the artefact Generation II inherits.

    ``lineage_names`` and ``preserved_skills`` are sorted tuples. They are part
    of the canonical payload, and verification hashes them in stored order.
    """

    tablet_hash: str
    origin_biome: str
    fired_day: int
    tzolkin_label: str
    loom_fold: int
    loom_seed: tuple[int, int, int]
    novelty_n: float
    velocity_dn: float
    d_eff: float
    motif_tones: tuple[int, ...]
    covenant_id: str | None
    preserved_skills: tuple[str, ...]
    lineage_names: tuple[str, ...]
    epoch_title: str
    epoch_verse: str
    schema_version: str = SCHEMA_VERSION


def canonical_json_bytes(payload: Any) -> bytes:
    """Canonical JSON bytes: sorted keys, compact separators, UTF-8.

    This is the single public serializer shared by Tier-0 tablet sealing and
    Tier-2 lexicon/myth sealing.  It intentionally preserves the historical
    tablet digest semantics (``json.dumps`` defaults, including ASCII escapes).
    """
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def canonical_sha256(payload: Any) -> str:
    """Full 64-hex SHA-256 over :func:`canonical_json_bytes`."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _canonical(payload: dict[str, Any]) -> bytes:
    """Backwards-compatible private alias for :func:`canonical_json_bytes`."""
    return canonical_json_bytes(payload)


def _digest(payload: dict[str, Any]) -> str:
    """One digest for the whole payload (first 64 bits, as the design specifies)."""
    return canonical_sha256(payload)[:16]


def _tablet_payload(
    origin_biome: str,
    fired_day: int,
    tzolkin_label: str,
    loom_fold: int,
    loom_seed: Sequence[int],
    novelty_n: float,
    velocity_dn: float,
    d_eff: float,
    motif_tones: Sequence[int],
    covenant_id: str | None,
    preserved_skills: Sequence[str],
    lineage_names: Sequence[str],
    epoch_title: str,
    epoch_verse: str,
    schema_version: str = SCHEMA_VERSION,
) -> dict[str, Any]:
    """The canonical payload. ``fire`` and ``verify`` must call exactly this."""
    return {
        "origin_biome": origin_biome,
        "fired_day": int(fired_day),
        "tzolkin_label": tzolkin_label,
        "loom_fold": int(loom_fold),
        "loom_seed": [int(v) for v in loom_seed],
        "novelty_n": round(float(novelty_n), 4),
        "velocity_dn": round(float(velocity_dn), 4),
        "d_eff": round(float(d_eff), 3),
        "motif_tones": [int(t) for t in motif_tones],
        "covenant_id": covenant_id,
        "preserved_skills": list(preserved_skills),
        "lineage_names": list(lineage_names),
        "epoch_title": epoch_title,
        "epoch_verse": epoch_verse,
        "schema_version": schema_version,
    }


def validate_utterance(
    utterance: GlyphUtterance, sender_snap: BiomeSnapshot
) -> tuple[bool, str]:
    """GL-HONEST-06: refuse an utterance the live world does not support.

    Args:
        utterance: the packet about to be broadcast.
        sender_snap: the sender's live snapshot.

    Returns:
        ``(ok, reason)``. ``reason`` is ``"ok"`` when accepted.
    """
    if not 4 <= len(utterance.motif_tones) <= 8:
        return False, "Motif must contain 4 to 8 pentatonic tones."
    if any(not 0 <= int(t) <= 4 for t in utterance.motif_tones):
        return False, "All motif tones must be in 0..4."
    if utterance.intent == IntentGlyph.OFFER_FEAST and sender_snap.surplus_food < 0.15:
        return False, "GL-HONEST-06: surplus_food below 0.15."
    if utterance.intent == IntentGlyph.PROPOSE_COVENANT and not sender_snap.is_wayeb:
        return False, "GL-HONEST-06: covenant proposals require an active Wayeb' window."
    if utterance.intent == IntentGlyph.GIFT_TABLET and not utterance.attached_tablet_hash:
        return False, "GL-HONEST-06: GIFT_TABLET requires a sealed tablet_hash."
    return True, "ok"


def fire_clay_tablet(
    snap: BiomeSnapshot,
    novelty_n: float,
    velocity_dn: float,
    d_eff: float,
    loom_seed: Sequence[int],
    motif_tones: Sequence[int],
    covenant_id: str | None,
    preserved_skills: Sequence[str],
    epoch_title: str,
    epoch_verse: str,
) -> ClayTablet:
    """Fire a tablet through the Kiln Gate, or refuse it.

    Args:
        snap: the firing biome's snapshot (origin, day, label, lineage).
        novelty_n: Concrescence ``N``; also decides the loom fold.
        velocity_dn: Ingression velocity, recorded so the epoch can be compared.
        d_eff: Participation ratio; the gate refuses below 2.4.
        loom_seed: three seed bytes for the mandala.
        motif_tones: pentatonic motif indices.
        covenant_id: the covenant this epoch sealed, if any.
        preserved_skills: skills Generation II inherits (sorted on the way in).
        epoch_title: short title.
        epoch_verse: one line of verse.

    Returns:
        A sealed :class:`ClayTablet`.

    Raises:
        ValueError: if the Kiln Gate rejects the firing. The message quotes the
            measured fold and ``d_eff`` so the refusal is auditable.
    """
    fold = select_loom_fold(novelty_n)
    if fold < KILN_MIN_FOLD or float(d_eff) < KILN_MIN_D_EFF:
        raise ValueError(
            f"Kiln Gate rejected: requires fold >= {KILN_MIN_FOLD} and "
            f"d_eff >= {KILN_MIN_D_EFF:.1f} (got {fold}, {float(d_eff):.2f})."
        )

    skills = tuple(sorted({str(s) for s in preserved_skills}))
    names = tuple(sorted({str(n) for n in snap.agent_names}))
    seed = tuple(int(v) for v in loom_seed)
    if len(seed) != 3:
        raise ValueError("loom_seed must be exactly three bytes")

    payload = _tablet_payload(
        origin_biome=snap.biome_name,
        fired_day=snap.day_index,
        tzolkin_label=snap.tzolkin_label,
        loom_fold=fold,
        loom_seed=seed,
        novelty_n=novelty_n,
        velocity_dn=velocity_dn,
        d_eff=d_eff,
        motif_tones=motif_tones,
        covenant_id=covenant_id,
        preserved_skills=skills,
        lineage_names=names,
        epoch_title=epoch_title,
        epoch_verse=epoch_verse,
    )
    return ClayTablet(
        tablet_hash=_digest(payload),
        origin_biome=snap.biome_name,
        fired_day=int(snap.day_index),
        tzolkin_label=snap.tzolkin_label,
        loom_fold=fold,
        loom_seed=seed,  # type: ignore[arg-type]
        novelty_n=round(float(novelty_n), 4),
        velocity_dn=round(float(velocity_dn), 4),
        d_eff=round(float(d_eff), 3),
        motif_tones=tuple(int(t) for t in motif_tones),  # type: ignore[arg-type]
        covenant_id=covenant_id,
        preserved_skills=skills,
        lineage_names=names,
        epoch_title=epoch_title,
        epoch_verse=epoch_verse,
    )


def verify_and_render_tablet(tablet: ClayTablet) -> tuple[bool, int, list[list[int]]]:
    """Recompute the digest and render the mandala.

    The payload is rebuilt from the tablet's **stored** fields, in stored order:
    re-sorting here would silently repair a reordered tablet and make order
    tampering invisible.

    Args:
        tablet: the tablet to check.

    Returns:
        ``(valid, fold, grid)``. ``valid`` is False when the recomputed digest
        differs from the stored one; the fold and grid are always produced so a
        caller can display a rejected tablet next to an accepted one.
    """
    payload = _tablet_payload(
        origin_biome=tablet.origin_biome,
        fired_day=tablet.fired_day,
        tzolkin_label=tablet.tzolkin_label,
        loom_fold=tablet.loom_fold,
        loom_seed=tablet.loom_seed,
        novelty_n=tablet.novelty_n,
        velocity_dn=tablet.velocity_dn,
        d_eff=tablet.d_eff,
        motif_tones=tablet.motif_tones,
        covenant_id=tablet.covenant_id,
        preserved_skills=tablet.preserved_skills,
        lineage_names=tablet.lineage_names,
        epoch_title=tablet.epoch_title,
        epoch_verse=tablet.epoch_verse,
        schema_version=tablet.schema_version,
    )
    valid = _digest(payload) == tablet.tablet_hash
    fold, grid = generate_16x16_loom(
        tablet.loom_seed, tablet.novelty_n, tablet.velocity_dn, tablet.d_eff
    )
    return valid, fold, grid


__all__ = [
    "KILN_MIN_D_EFF",
    "KILN_MIN_FOLD",
    "ClayTablet",
    "GlyphUtterance",
    "IntentGlyph",
    "canonical_json_bytes",
    "canonical_sha256",
    "fire_clay_tablet",
    "validate_utterance",
    "verify_and_render_tablet",
]
