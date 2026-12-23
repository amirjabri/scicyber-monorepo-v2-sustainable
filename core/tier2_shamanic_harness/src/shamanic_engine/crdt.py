"""Tier 2 partition-safe join-semilattice state merge (associative, commutative, idempotent)."""

from __future__ import annotations

from glyphlang.causal import ActorId
from glyphlang.contracts import ClayTablet
from shamanic_engine.engine import RitualArcState


def merge_states(state_a: RitualArcState, state_b: RitualArcState) -> RitualArcState:
    """Deterministically merge two diverged offline RitualArcState snapshots.

    Satisfies strict join-semilattice laws:
      - Commutative:  merge(A, B) == merge(B, A)
      - Associative:  merge(merge(A, B), C) == merge(A, merge(B, C))
      - Idempotent:   merge(A, A) == A
    """
    roster = state_a.roster.merge(state_b.roster)
    trust = state_a.trust.merge(state_b.trust)
    ledger = state_a.ledger.merge(state_b.ledger)

    frontier: dict[ActorId, int] = dict(state_a.causal_frontier)
    for aid, clk in state_b.causal_frontier:
        frontier[aid] = max(frontier.get(aid, 0), clk)

    contribs: dict[ActorId, float] = dict(state_a.contributions)
    for aid, val in state_b.contributions:
        contribs[aid] = max(contribs.get(aid, 0.0), val)

    tablet_by_digest: dict[str, ClayTablet] = {t.digest(): t for t in state_a.tablets}
    for t in state_b.tablets:
        tablet_by_digest[t.digest()] = t
    merged_tablets = tuple(
        tablet_by_digest[d]
        for d in sorted(tablet_by_digest.keys(), key=lambda d: (tablet_by_digest[d].epoch, d))
    )

    lamport_clock = max(state_a.lamport_clock, state_b.lamport_clock)
    epoch = max(state_a.epoch, state_b.epoch)
    ftle = max(state_a.ftle, state_b.ftle)
    parse_rate = max(state_a.parse_failure_rate, state_b.parse_failure_rate)
    beat_period = min(state_a.beat_period_s, state_b.beat_period_s)

    ka, kb = state_a.kintsugi, state_b.kintsugi
    if ka.open_rupture_actor is None:
        kintsugi = kb
    elif kb.open_rupture_actor is None:
        kintsugi = ka
    elif (ka.open_rupture_actor, ka.open_rupture_elapsed_s) <= (
        kb.open_rupture_actor,
        kb.open_rupture_elapsed_s,
    ):
        kintsugi = ka
    else:
        kintsugi = kb

    ta, tb = state_a.last_loop_telemetry, state_b.last_loop_telemetry
    if ta is None:
        last_tele = tb
    elif tb is None:
        last_tele = ta
    else:
        last_tele = ta if (ta.kv_tokens_used, ta.mean_effective_depth) >= (
            tb.kv_tokens_used,
            tb.mean_effective_depth,
        ) else tb

    return RitualArcState(
        epoch=epoch,
        lamport_clock=lamport_clock,
        beat_period_s=beat_period,
        ftle=ftle,
        parse_failure_rate=parse_rate,
        roster=roster,
        trust=trust,
        ledger=ledger,
        kintsugi=kintsugi,
        contributions=tuple((k, contribs[k]) for k in sorted(contribs.keys())),
        causal_frontier=tuple((k, frontier[k]) for k in sorted(frontier.keys())),
        tablets=merged_tablets,
        last_loop_telemetry=last_tele,
    )
