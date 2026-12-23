"""Tier 0 partition-safe causal identities, roles, and signed event envelopes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from glyphlang.ed25519 import verify_ed25519
from glyphlang.hashing import canonical_json, canonical_sha256

ActorId = str


class ActorRole(str, Enum):
    """Domain-neutral role classification inside any circle, game, or economic cell."""

    SUBSTRATE = "substrate"
    PEER = "peer"
    TRICKSTER = "trickster"


@dataclass(frozen=True, order=True, slots=True)
class EventId:
    """Partition-safe totally ordered causal event identifier (no wall clocks)."""

    lamport_clock: int
    actor_id: ActorId
    digest: str

    def __post_init__(self) -> None:
        if self.lamport_clock < 0:
            raise ValueError("lamport_clock must be non-negative")
        if not self.actor_id.strip():
            raise ValueError("actor_id must be non-empty")
        if not self.digest.strip():
            raise ValueError("digest must be non-empty")

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "actor_id": self.actor_id,
            "digest": self.digest,
            "lamport_clock": self.lamport_clock,
        }


@dataclass(frozen=True, slots=True)
class SignedEventEnvelope:
    """Tamper-evident event wrapper verifiable offline across LoRa/BLE/Wi-Fi Direct."""

    event_id: EventId
    epoch: int
    actor_id: ActorId
    proposal_kind: str
    payload: tuple[tuple[str, Any], ...]
    public_key_hex: str
    signature_hex: str
    wire_version: int = 1

    def signing_dict(self) -> dict[str, Any]:
        return {
            "actor_id": self.actor_id,
            "epoch": self.epoch,
            "event_id": self.event_id.to_canonical_dict(),
            "payload": {k: v for k, v in sorted(self.payload, key=lambda kv: kv[0])},
            "proposal_kind": self.proposal_kind,
            "public_key_hex": self.public_key_hex,
            "wire_version": self.wire_version,
        }

    def signing_bytes(self) -> bytes:
        return canonical_json(self.signing_dict()).encode("utf-8")

    def digest(self) -> str:
        return canonical_sha256(
            {
                **self.signing_dict(),
                "signature_hex": self.signature_hex,
            }
        )

    def verify_signature(self) -> bool:
        try:
            pk = bytes.fromhex(self.public_key_hex)
            sig = bytes.fromhex(self.signature_hex)
        except ValueError:
            return False
        return verify_ed25519(pk, sig, self.signing_bytes())
