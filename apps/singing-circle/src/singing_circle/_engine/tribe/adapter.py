"""Tier 2 adapter: bind Tier 0 contracts to the Tier 1 harness."""

from __future__ import annotations

import math
from collections.abc import Mapping

from singing_circle.daykeeper.contracts import BiomeSnapshot
from singing_circle.daykeeper.protocol import GlyphUtterance, IntentGlyph, validate_utterance
from singing_circle._engine.scicyber.harness import RejectionCode, TruthContext, TruthVerdict
from singing_circle._engine.scicyber.topology import TopologyState, participation_ratio


def _finite(name: str, value: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else min(value, high)


def snapshot_to_topology(
    snapshot: BiomeSnapshot,
    *,
    fiedler: float = 0.0,
    mean_trust: float | None = None,
    clash_phi: float = 0.0,
    famine_stress: float = 0.0,
    strain: float | None = None,
) -> TopologyState:
    """Map a Tier 0 snapshot plus Tier 2 world metrics to a topology state.

    Args:
        snapshot: the live read-only view produced by Tier 2.
        fiedler: normalised-Laplacian connectivity; carried as spectral
            telemetry, not used by M3 regime classification.
        mean_trust: mean trust in ``[0, 1]``; falls back to ``trust_cut``.
        clash_phi: clash friction in ``[0, 1]``.
        famine_stress: fraction of distressed units in ``[0, 1]``.
        strain: optional explicit strain; otherwise the largest of ecological
            stress, famine stress and clash friction.

    Returns:
        A validated :class:`TopologyState`.
    """
    novelty = _clamp(_finite("novelty_n", snapshot.novelty_n), 0.0, 1.0)
    eco = _clamp(_finite("eco", snapshot.eco), 0.0, 1.0)
    trust_cut = _clamp(_finite("trust_cut", snapshot.trust_cut), 0.0, 1.0)
    surplus = _clamp(_finite("surplus_food", snapshot.surplus_food), 0.0, 1.0)
    lam2 = _clamp(_finite("fiedler", fiedler), 0.0, 2.0)
    coherence_source = trust_cut if mean_trust is None else mean_trust
    coherence = _clamp(_finite("mean_trust", coherence_source), 0.0, 1.0)
    phi = _clamp(_finite("clash_phi", clash_phi), 0.0, 1.0)
    famine = _clamp(_finite("famine_stress", famine_stress), 0.0, 1.0)

    raw_d_eff = _finite("d_eff", snapshot.d_eff)
    if raw_d_eff > 0.0:
        d_eff = _clamp(raw_d_eff, 1.0, 4.0)
    else:
        d_eff = participation_ratio((novelty, eco, trust_cut, surplus))

    if strain is None:
        derived_strain = max(1.0 - eco, famine, phi)
    else:
        derived_strain = _finite("strain", strain)

    return TopologyState(
        lambda_2=lam2,
        d_eff=d_eff,
        coherence=coherence,
        novelty=novelty,
        strain=_clamp(derived_strain, 0.0, 1.0),
        resonance_window=bool(snapshot.is_wayeb),
    )


def glyphlang_truth_validator(
    proposal: Mapping[str, object],
    context: TruthContext,
) -> TruthVerdict:
    """Bind a domain-neutral proposal to the Tier 0 utterance contract.

    This is the only place the game vocabulary is interpreted. Tier 1 sees an
    opaque ``symbol`` string; here it becomes an :class:`IntentGlyph`.
    """
    if not isinstance(proposal, Mapping):
        return TruthVerdict(
            False, "proposal must be a mapping", RejectionCode.MALFORMED
        )
    symbol = proposal.get("symbol")
    if not isinstance(symbol, str) or not symbol:
        return TruthVerdict(
            False, "symbol must be a non-empty string", RejectionCode.MALFORMED
        )
    try:
        intent = IntentGlyph(symbol)
    except ValueError:
        return TruthVerdict(
            False, f"unknown symbol {symbol!r}", RejectionCode.SYMBOL
        )

    raw_fields = proposal.get("fields", {})
    if not isinstance(raw_fields, Mapping):
        return TruthVerdict(False, "fields must be a mapping", RejectionCode.MALFORMED)
    raw_tones = proposal.get("tones", ())
    if not isinstance(raw_tones, (list, tuple)):
        return TruthVerdict(False, "tones must be a sequence", RejectionCode.MOTIF)
    try:
        tones = tuple(int(tone) for tone in raw_tones)
        sender = str(raw_fields.get("sender", "unknown"))
        target = str(raw_fields.get("target", "unknown"))
        day = int(raw_fields.get("day", 0))
        novelty = float(raw_fields.get("novelty", 0.0))
        raw_seed = raw_fields.get("loom_seed", (0, 0, 0))
        if not isinstance(raw_seed, (list, tuple)) or len(raw_seed) != 3:
            return TruthVerdict(
                False, "loom_seed must have three entries", RejectionCode.MALFORMED
            )
        loom_seed = tuple(int(value) for value in raw_seed)
        attached = raw_fields.get("attached_tablet_hash")
        if attached is None and context.sealed_artifact:
            attached = "sealed-artifact"
        snapshot = BiomeSnapshot(
            biome_name=sender,
            day_index=day,
            surplus_food=float(context.resource_level),
            is_wayeb=bool(context.special_window),
        )
        utterance = GlyphUtterance(
            sender_biome=sender,
            target_biome=target,
            day_index=day,
            intent=intent,
            motif_tones=tones,
            loom_seed=loom_seed,  # type: ignore[arg-type]
            novelty_n=novelty,
            attached_tablet_hash=None if attached is None else str(attached),
        )
    except (TypeError, ValueError) as exc:
        return TruthVerdict(
            False, f"malformed proposal: {exc}", RejectionCode.MALFORMED
        )

    ok, reason = validate_utterance(utterance, snapshot)
    return TruthVerdict(ok, reason, None if ok else RejectionCode.HONESTY)


__all__ = ["glyphlang_truth_validator", "snapshot_to_topology"]
