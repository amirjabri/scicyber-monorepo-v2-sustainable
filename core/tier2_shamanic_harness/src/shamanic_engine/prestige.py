"""Tier 2 prestige-through-circulation & hxaro aid coupling (pure stdlib).

Turns status incentives into an anti-hoarding engine:
  - Hoarding above the group median yields ZERO prestige.
  - Outward hxaro surplus transfers to below-median stressed peers and verified
    cross-actor Kintsugi mends mint non-transferable standing in TrustGraph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from glyphlang.causal import ActorId, EventId
from glyphlang.hashing import canonical_sha256
from shamanic_engine.ledger import COMMONS_POOL_ACTOR, MICRO_UNIT, FlowLedger, LedgerResult
from shamanic_engine.trust import TrustGraph


@dataclass(frozen=True, slots=True)
class PrestigePolicy:
    aid_trust_per_unit: float = 0.50
    max_aid_trust_per_tx: float = 2.0
    hoarder_balance_multiplier: float = 1.25


@dataclass(frozen=True, slots=True)
class HxaroAidOutcome:
    ledger_result: LedgerResult
    trust_graph: TrustGraph
    prestige_minted: float
    reason: str


def _median_int(values: Sequence[int]) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) // 2


def apply_hxaro_aid_transfer(
    *,
    ledger: FlowLedger,
    trust: TrustGraph,
    peer_ids: Sequence[ActorId],
    donor_id: ActorId,
    recipient_id: ActorId,
    amount_micro: int,
    event_id: EventId,
    policy: PrestigePolicy = PrestigePolicy(),
) -> HxaroAidOutcome:
    """Execute DT-CBF-bounded integer transfer and mint circulation prestige if aiding a stressed peer."""
    balances_before = ledger.balances()
    peer_bals = [balances_before.get(aid, 0) for aid in peer_ids if aid != COMMONS_POOL_ACTOR]
    median_bal = _median_int(peer_bals)
    recipient_before = balances_before.get(recipient_id, 0)

    res = ledger.apply_transfer(
        src_actor=donor_id,
        dst_actor=recipient_id,
        amount_micro=amount_micro,
        event_id=event_id,
        allow_partial_projection=True,
    )
    if res.executed_micro <= 0:
        return HxaroAidOutcome(res, trust, 0.0, f"no_transfer:{res.reason}")

    if recipient_before < median_bal:
        units = res.executed_micro / float(MICRO_UNIT)
        minted = round(min(policy.max_aid_trust_per_tx, units * policy.aid_trust_per_unit), 6)
        trust_eid = EventId(
            lamport_clock=event_id.lamport_clock,
            actor_id=donor_id,
            digest=canonical_sha256({"hxaro_prestige": event_id.digest}),
        )
        next_trust = trust.record_exchange(donor_id, recipient_id, minted, event_id=trust_eid)
        return HxaroAidOutcome(res, next_trust, minted, "hxaro_aid_prestige_minted")

    return HxaroAidOutcome(res, trust, 0.0, "transfer_no_aid_prestige")


def evaluate_prestige_scores(
    *,
    trust: TrustGraph,
    ledger: FlowLedger,
    peer_ids: Sequence[ActorId],
    policy: PrestigePolicy = PrestigePolicy(),
) -> dict[ActorId, float]:
    """Compute non-transferable circulation standing per peer (hoarders receive damped standing)."""
    edges = trust.edge_weights()
    balances = ledger.balances()
    peer_bals = [balances.get(aid, 0) for aid in peer_ids]
    median_bal = max(1, _median_int(peer_bals))

    scores: dict[ActorId, float] = {}
    for aid in sorted(peer_ids):
        outward = sum(w for (src, _dst), w in edges.items() if src == aid)
        inward = sum(w for (_src, dst), w in edges.items() if dst == aid)
        raw_standing = 0.75 * outward + 0.25 * inward
        bal = balances.get(aid, 0)
        if bal > int(median_bal * policy.hoarder_balance_multiplier) and bal > 0:
            excess_ratio = bal / float(median_bal)
            raw_standing /= excess_ratio
        scores[aid] = round(raw_standing, 6)
    return scores


@dataclass(frozen=True, slots=True)
class LeadershipRotation:
    """One seasonal, non-heritable coordinator hand-off at a renewal boundary."""

    renewal_index: int
    previous_coordinator: ActorId
    next_coordinator: ActorId
    rotated: bool
    standing_before: tuple[tuple[ActorId, float], ...]
    standing_after: tuple[tuple[ActorId, float], ...]
    reason: str


def rotate_leadership_at_renewal(
    *,
    trust: TrustGraph,
    ledger: FlowLedger,
    peer_ids: Sequence[ActorId],
    renewal_index: int,
    policy: PrestigePolicy = PrestigePolicy(),
) -> LeadershipRotation:
    """Force an UNMAKING_RENEWAL coordinator hand-off so no chief/priest crystallizes.

    Non-heritable rules: the coordinator slot round-robins over sorted peer ids
    (one actor can never hold two consecutive renewals), and the outgoing
    coordinator's standing is capped at the peer median so high prestige returns
    to regular peer status for the next season.
    """
    if int(renewal_index) < 1:
        raise ValueError("renewal_index must be >= 1")
    peers = tuple(sorted(dict.fromkeys(peer_ids)))
    if not peers:
        raise ValueError("peer_ids must not be empty")
    scores = evaluate_prestige_scores(
        trust=trust, ledger=ledger, peer_ids=peers, policy=policy
    )
    standing_before = tuple((aid, scores.get(aid, 0.0)) for aid in peers)
    # Deterministic pick: highest standing, tie-break by actor id.
    previous = min(peers, key=lambda aid: (-scores.get(aid, 0.0), aid))
    if len(peers) > 1:
        next_coordinator = peers[(peers.index(previous) + 1) % len(peers)]
    else:
        next_coordinator = previous
    ordered_scores = sorted(scores.get(aid, 0.0) for aid in peers)
    median = ordered_scores[len(ordered_scores) // 2]
    standing_after = tuple(
        (aid, round(min(score, median), 6) if aid == previous else score)
        for aid, score in standing_before
    )
    return LeadershipRotation(
        renewal_index=int(renewal_index),
        previous_coordinator=previous,
        next_coordinator=next_coordinator,
        rotated=next_coordinator != previous,
        standing_before=standing_before,
        standing_after=standing_after,
        reason="seasonal_non_heritable_rotation",
    )
