"""Tier 2 Sacred Unmaking: epoch erasure to sealed ClayTablet + eroded trust & ledger."""

from __future__ import annotations

from dataclasses import dataclass

from glyphlang.causal import ActorId, EventId
from glyphlang.contracts import ClayTablet
from glyphlang.hashing import canonical_sha256
from shamanic_engine.ledger import FlowLedger
from shamanic_engine.trust import TrustGraph


@dataclass(frozen=True, slots=True)
class EpochRecord:
    tablet: ClayTablet
    eroded_trust: TrustGraph
    decayed_ledger: FlowLedger


def seal_and_erode_epoch(
    *,
    epoch: int,
    lamport_clock: int,
    prev_tablet_digest: str,
    surviving_glyph_digests: tuple[str, ...],
    invariant_summary: str,
    mean_kula_ratio: float,
    mean_ftle: float,
    trust_graph: TrustGraph,
    ledger: FlowLedger,
    domain_state_digest: str = "",
    causal_frontier: tuple[tuple[ActorId, int], ...] = (),
    damping_g: float = 0.25,
    demurrage_bps: int = 0,
) -> EpochRecord:
    """Seal epoch digests into ClayTablet, damp trust inertia, and apply ledger decay."""
    erode_id = EventId(
        lamport_clock=lamport_clock,
        actor_id="__unmaking__",
        digest=canonical_sha256({"epoch": epoch, "kind": "trust_erode", "g": damping_g}),
    )
    eroded_trust = trust_graph.erode_inertia(damping_g=damping_g, event_id=erode_id)

    decayed_ledger = ledger
    if demurrage_bps > 0:
        decay_id = EventId(
            lamport_clock=lamport_clock,
            actor_id="__unmaking__",
            digest=canonical_sha256({"epoch": epoch, "kind": "ledger_decay", "bps": demurrage_bps}),
        )
        decayed_ledger = ledger.apply_unmaking_decay(
            demurrage_bps=demurrage_bps, event_id=decay_id
        )

    tablet = ClayTablet(
        epoch=epoch,
        prev_tablet_digest=prev_tablet_digest,
        surviving_glyph_digests=tuple(sorted(surviving_glyph_digests)),
        invariant_summary=invariant_summary,
        mean_kula_ratio=mean_kula_ratio,
        mean_ftle=mean_ftle,
        domain_state_digest=domain_state_digest,
        ledger_digest=decayed_ledger.digest(),
        causal_frontier=tuple(sorted(causal_frontier, key=lambda pair: pair[0])),
    )
    return EpochRecord(
        tablet=tablet,
        eroded_trust=eroded_trust,
        decayed_ledger=decayed_ledger,
    )
