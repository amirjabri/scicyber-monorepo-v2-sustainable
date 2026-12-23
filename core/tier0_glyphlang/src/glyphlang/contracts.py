"""Tier 0 frozen wire contracts preserving WIRE_VERSION = 1 compatibility."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from glyphlang.causal import ActorId
from glyphlang.hashing import canonical_sha256

WIRE_VERSION: int = 1


@dataclass(frozen=True, slots=True)
class TurnEnvelope:
    """Immutable proposal emitted by an actor before Tier 1/2 validation."""

    epoch: int
    lamport_clock: int
    actor_id: ActorId
    proposal_kind: str
    payload: tuple[tuple[str, Any], ...]
    wire_version: int = WIRE_VERSION

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "actor_id": self.actor_id,
            "epoch": self.epoch,
            "lamport_clock": self.lamport_clock,
            "payload": {k: v for k, v in sorted(self.payload, key=lambda kv: kv[0])},
            "proposal_kind": self.proposal_kind,
            "wire_version": self.wire_version,
        }

    def digest(self) -> str:
        return canonical_sha256(self.to_canonical_dict())


@dataclass(frozen=True, slots=True)
class ClayTablet:
    """Sealed epoch checkpoint surviving Sacred Unmaking and offline partition merges."""

    epoch: int
    prev_tablet_digest: str
    surviving_glyph_digests: tuple[str, ...]
    invariant_summary: str
    mean_kula_ratio: float
    mean_ftle: float
    domain_state_digest: str = ""
    ledger_digest: str = ""
    causal_frontier: tuple[tuple[ActorId, int], ...] = ()
    wire_version: int = WIRE_VERSION

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "causal_frontier": [
                [actor, clk]
                for actor, clk in sorted(self.causal_frontier, key=lambda pair: pair[0])
            ],
            "domain_state_digest": self.domain_state_digest,
            "epoch": self.epoch,
            "invariant_summary": self.invariant_summary,
            "ledger_digest": self.ledger_digest,
            "mean_ftle": round(self.mean_ftle, 6),
            "mean_kula_ratio": round(self.mean_kula_ratio, 6),
            "prev_tablet_digest": self.prev_tablet_digest,
            "surviving_glyph_digests": sorted(self.surviving_glyph_digests),
            "wire_version": self.wire_version,
        }

    def digest(self) -> str:
        return canonical_sha256(self.to_canonical_dict())
