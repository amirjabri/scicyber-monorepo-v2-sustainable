"""Tier 2 opaque ActorId roster with deterministic ordering and V1 circle7_preset()."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from glyphlang.causal import ActorId, ActorRole


@dataclass(frozen=True, slots=True)
class ActorSpec:
    """Member registration inside a circle, game, or decentralized economic cell."""

    actor_id: ActorId
    role: ActorRole
    public_key_hex: str = ""
    healthy: bool = True


@dataclass(frozen=True, slots=True)
class Roster:
    """Immutable, canonically sorted registry of actors (supports dynamic sizes)."""

    actors: tuple[ActorSpec, ...]

    @classmethod
    def from_specs(cls, specs: Iterable[ActorSpec]) -> Roster:
        by_id: dict[ActorId, ActorSpec] = {}
        for spec in specs:
            by_id[spec.actor_id] = spec
        ordered = tuple(by_id[aid] for aid in sorted(by_id.keys()))
        return cls(actors=ordered)

    def get(self, actor_id: ActorId) -> ActorSpec | None:
        for spec in self.actors:
            if spec.actor_id == actor_id:
                return spec
        return None

    def role_of(self, actor_id: ActorId) -> ActorRole | None:
        spec = self.get(actor_id)
        return None if spec is None else spec.role

    def peer_ids(self) -> tuple[ActorId, ...]:
        return tuple(s.actor_id for s in self.actors if s.role == ActorRole.PEER)

    def trickster_ids(self) -> tuple[ActorId, ...]:
        return tuple(s.actor_id for s in self.actors if s.role == ActorRole.TRICKSTER)

    def healthy_peer_map(self) -> dict[ActorId, bool]:
        return {s.actor_id: s.healthy for s in self.actors if s.role == ActorRole.PEER}

    def with_actor(self, spec: ActorSpec) -> Roster:
        return Roster.from_specs((*self.actors, spec))

    def merge(self, other: Roster) -> Roster:
        """Associative, commutative, idempotent union of two rosters."""
        merged: dict[ActorId, ActorSpec] = {a.actor_id: a for a in self.actors}
        for spec in other.actors:
            prev = merged.get(spec.actor_id)
            if prev is None:
                merged[spec.actor_id] = spec
            else:
                pk = prev.public_key_hex if prev.public_key_hex >= spec.public_key_hex else spec.public_key_hex
                merged[spec.actor_id] = ActorSpec(
                    actor_id=spec.actor_id,
                    role=prev.role if prev.role.value <= spec.role.value else spec.role,
                    public_key_hex=pk,
                    healthy=prev.healthy and spec.healthy,
                )
        return Roster(actors=tuple(merged[aid] for aid in sorted(merged.keys())))


def circle7_preset() -> Roster:
    """V1 singing-circle preset binding seat_0 (substrate), seat_1..5 (peers), seat_6 (trickster)."""
    return Roster.from_specs(
        (
            ActorSpec("seat_0", ActorRole.SUBSTRATE),
            ActorSpec("seat_1", ActorRole.PEER),
            ActorSpec("seat_2", ActorRole.PEER),
            ActorSpec("seat_3", ActorRole.PEER),
            ActorSpec("seat_4", ActorRole.PEER),
            ActorSpec("seat_5", ActorRole.PEER),
            ActorSpec("seat_6", ActorRole.TRICKSTER),
        )
    )
