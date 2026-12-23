"""Tier 2 opaque-ActorId TrustGraph (CRDT-mergeable) and healthy-peer LIMINAL_SWAP."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from glyphlang.causal import ActorId, EventId


def gini_coefficient(values: Sequence[float]) -> float:
    """Compute Gini coefficient over non-negative values (0.0 = equal)."""
    cleaned = sorted(max(0.0, float(v)) for v in values)
    n = len(cleaned)
    if n <= 1:
        return 0.0
    total = sum(cleaned)
    if total <= 1e-12:
        return 0.0
    weighted_sum = sum((idx + 1) * val for idx, val in enumerate(cleaned))
    return (2.0 * weighted_sum) / (n * total) - (n + 1.0) / n


@dataclass(frozen=True, slots=True)
class TrustEdgeOp:
    """Causal trust exchange or erosion event enabling exact offline CRDT replay."""

    event_id: EventId
    op_kind: str            # "exchange" | "erode"
    src_actor: ActorId | None
    dst_actor: ActorId | None
    value: float            # positive delta for exchange; damping_g for erode


@dataclass(frozen=True, slots=True)
class TrustGraph:
    """Immutable, actor-keyed directed reputation graph with CRDT merge."""

    ops: tuple[TrustEdgeOp, ...] = ()

    @classmethod
    def empty(cls) -> TrustGraph:
        return cls(ops=())

    def _insert(self, op: TrustEdgeOp) -> TrustGraph:
        by_id: dict[EventId, TrustEdgeOp] = {o.event_id: o for o in self.ops}
        by_id[op.event_id] = op
        return TrustGraph(ops=tuple(by_id[eid] for eid in sorted(by_id.keys())))

    def record_exchange(
        self,
        src_actor: ActorId,
        dst_actor: ActorId,
        delta: float = 1.0,
        *,
        event_id: EventId,
    ) -> TrustGraph:
        if src_actor == dst_actor or delta <= 0.0:
            return self
        return self._insert(
            TrustEdgeOp(
                event_id=event_id,
                op_kind="exchange",
                src_actor=src_actor,
                dst_actor=dst_actor,
                value=round(float(delta), 9),
            )
        )

    def erode_inertia(self, damping_g: float = 0.25, *, event_id: EventId) -> TrustGraph:
        """Apply Sacred Unmaking reputation damping eta / (1 + g)."""
        return self._insert(
            TrustEdgeOp(
                event_id=event_id,
                op_kind="erode",
                src_actor=None,
                dst_actor=None,
                value=max(0.0, float(damping_g)),
            )
        )

    def edge_weights(self) -> dict[tuple[ActorId, ActorId], float]:
        weights: dict[tuple[ActorId, ActorId], float] = {}
        for op in self.ops:
            if op.op_kind == "exchange":
                assert op.src_actor is not None and op.dst_actor is not None
                key = (op.src_actor, op.dst_actor)
                weights[key] = round(weights.get(key, 0.0) + op.value, 9)
            elif op.op_kind == "erode":
                factor = 1.0 / (1.0 + op.value)
                for key in sorted(weights.keys()):
                    weights[key] = round(weights[key] * factor, 9)
        return {k: weights[k] for k in sorted(weights.keys())}

    def weight(self, src_actor: ActorId, dst_actor: ActorId) -> float:
        return self.edge_weights().get((src_actor, dst_actor), 0.0)

    def to_adjacency_matrix(self, ordered_peers: Sequence[ActorId]) -> list[list[float]]:
        """Project directed weights onto square matrix for Tier 1 Kula evaluation."""
        edges = self.edge_weights()
        n = len(ordered_peers)
        return [
            [
                0.0 if i == j else edges.get((ordered_peers[i], ordered_peers[j]), 0.0)
                for j in range(n)
            ]
            for i in range(n)
        ]

    def merge(self, other: TrustGraph) -> TrustGraph:
        """Associative, commutative, idempotent causal union of two TrustGraphs."""
        by_id: dict[EventId, TrustEdgeOp] = {o.event_id: o for o in self.ops}
        for op in other.ops:
            by_id[op.event_id] = op
        return TrustGraph(ops=tuple(by_id[eid] for eid in sorted(by_id.keys())))


def select_liminal_swap(
    contributions: Mapping[ActorId, float],
    healthy_mask: Mapping[ActorId, bool],
    *,
    gini_threshold: float = 0.25,
) -> tuple[ActorId, ActorId] | None:
    """Return (dominant_actor, underutilized_actor) strictly among healthy peers."""
    healthy_actors = sorted(aid for aid, ok in healthy_mask.items() if ok)
    if len(healthy_actors) < 2:
        return None
    vals = [float(contributions.get(aid, 0.0)) for aid in healthy_actors]
    if gini_coefficient(vals) < gini_threshold:
        return None
    dominant = max(healthy_actors, key=lambda aid: (contributions.get(aid, 0.0), aid))
    underutilized = min(healthy_actors, key=lambda aid: (contributions.get(aid, 0.0), aid))
    if dominant == underutilized:
        return None
    return (dominant, underutilized)
