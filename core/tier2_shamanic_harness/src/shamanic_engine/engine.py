"""Tier 2 ShamanicRitualEngine: opaque-ActorId, partition-safe pure state machine."""

from __future__ import annotations

from dataclasses import dataclass, field

from glyphlang.causal import ActorId, ActorRole, EventId
from glyphlang.contracts import ClayTablet
from glyphlang.hashing import canonical_sha256
from glyphlang.loop_contracts import LatentLoopTelemetry, RecurrentSteeringSchedule
from scicyber.kula import KulaAssessment, evaluate_kula_circulation
from scicyber.ouro_ctrl import compute_ouro_schedule
from shamanic_engine.actors import Roster, circle7_preset
from shamanic_engine.kintsugi import KintsugiEvent, KintsugiRepairTracker
from shamanic_engine.ledger import FlowLedger
from shamanic_engine.trust import TrustGraph, select_liminal_swap


@dataclass(frozen=True, slots=True)
class RitualArcState:
    """Immutable Tier 2 coordination state (beat_period_s stays internal for V1 UBO)."""

    epoch: int = 1
    lamport_clock: int = 0
    beat_period_s: float = 0.5
    ftle: float = 0.52
    parse_failure_rate: float = 0.0
    roster: Roster = field(default_factory=circle7_preset)
    trust: TrustGraph = field(default_factory=TrustGraph.empty)
    ledger: FlowLedger = field(default_factory=FlowLedger)
    kintsugi: KintsugiRepairTracker = field(default_factory=KintsugiRepairTracker)
    contributions: tuple[tuple[ActorId, float], ...] = ()
    causal_frontier: tuple[tuple[ActorId, int], ...] = ()
    tablets: tuple[ClayTablet, ...] = ()
    last_loop_telemetry: LatentLoopTelemetry | None = None

    def contribution_map(self) -> dict[ActorId, float]:
        base = {aid: 0.0 for aid in self.roster.peer_ids()}
        for aid, val in self.contributions:
            base[aid] = val
        return base

    def frontier_map(self) -> dict[ActorId, int]:
        return {aid: clk for aid, clk in self.causal_frontier}

    def digest(self) -> str:
        return canonical_sha256(
            {
                "causal_frontier": sorted(self.causal_frontier, key=lambda x: x[0]),
                "contributions": sorted(self.contributions, key=lambda x: x[0]),
                "epoch": self.epoch,
                "ftle": round(self.ftle, 6),
                "lamport_clock": self.lamport_clock,
                "ledger_digest": self.ledger.digest(),
                "roster": [a.actor_id for a in self.roster.actors],
                "tablets": [t.digest() for t in self.tablets],
                "trust_edges": [[a, b, w] for (a, b), w in self.trust.edge_weights().items()],
            }
        )


@dataclass(frozen=True, slots=True)
class DownwardCue:
    """Strictly typed control cue emitted downward to Tier 3 apps."""

    kintsugi_eligible: bool
    kintsugi_gold: bool
    kula_assessment: KulaAssessment
    liminal_swap: tuple[ActorId, ActorId] | None
    steering_schedule: RecurrentSteeringSchedule
    force_unmaking: bool


class ShamanicRitualEngine:
    """Pure-function coordination kernel shared by games, agents, and economies."""

    def __init__(self, *, layer_start: int = 8, layer_end: int = 20) -> None:
        self.layer_start = layer_start
        self.layer_end = layer_end

    def step(
        self,
        state: RitualArcState,
        *,
        dt: float,
        actor_id: ActorId,
        target_actor: ActorId | None = None,
        rupture_detected: bool = False,
        mend_verified: bool = False,
        ftle_sample: float | None = None,
        parse_failed: bool = False,
        loop_telemetry: LatentLoopTelemetry | None = None,
        event_id: EventId | None = None,
    ) -> tuple[RitualArcState, DownwardCue]:
        next_clock = state.lamport_clock + (0 if dt == 0.0 and actor_id == "seat_0" else 1)
        eid = event_id or EventId(
            lamport_clock=next_clock,
            actor_id=actor_id,
            digest=canonical_sha256(
                {
                    "actor_id": actor_id,
                    "clock": next_clock,
                    "mend": mend_verified,
                    "rupture": rupture_detected,
                    "target": target_actor,
                }
            ),
        )

        tracker = state.kintsugi.advance(dt, state.beat_period_s)
        trust = state.trust
        contribs = state.contribution_map()
        frontier = state.frontier_map()
        frontier[actor_id] = max(frontier.get(actor_id, 0), eid.lamport_clock)

        peers = state.roster.peer_ids()
        peer_role = state.roster.role_of(actor_id) == ActorRole.PEER
        kintsugi_event: KintsugiEvent | None = None

        if peer_role:
            contribs[actor_id] = round(contribs.get(actor_id, 0.0) + 1.0, 6)
            if (
                target_actor is not None
                and target_actor != actor_id
                and state.roster.role_of(target_actor) == ActorRole.PEER
            ):
                trust = trust.record_exchange(actor_id, target_actor, 1.0, event_id=eid)

        if rupture_detected:
            tracker = tracker.register_rupture(actor_id, peers)
        elif mend_verified:
            tracker, kintsugi_event = tracker.attempt_mend(actor_id, state.beat_period_s, peers)
            if kintsugi_event is not None:
                mend_eid = EventId(
                    lamport_clock=eid.lamport_clock,
                    actor_id=kintsugi_event.mender_actor,
                    digest=canonical_sha256({"kintsugi_mend": eid.digest}),
                )
                trust = trust.record_exchange(
                    kintsugi_event.mender_actor,
                    kintsugi_event.rupture_actor,
                    kintsugi_event.trust_boost,
                    event_id=mend_eid,
                )

        new_ftle = state.ftle if ftle_sample is None else ftle_sample
        new_parse_rate = round(
            0.8 * state.parse_failure_rate + (0.2 if parse_failed else 0.0), 6
        )
        new_tele = loop_telemetry if loop_telemetry is not None else state.last_loop_telemetry

        adj = trust.to_adjacency_matrix(peers)
        kula = evaluate_kula_circulation(adj)
        swap = select_liminal_swap(contribs, state.roster.healthy_peer_map())
        schedule, force_unmaking = compute_ouro_schedule(
            ftle=new_ftle,
            kula_ratio=kula.ratio,
            parse_failure_rate=new_parse_rate,
            last_telemetry=new_tele,
            layer_start=self.layer_start,
            layer_end=self.layer_end,
        )

        next_state = RitualArcState(
            epoch=state.epoch,
            lamport_clock=max(next_clock, eid.lamport_clock),
            beat_period_s=state.beat_period_s,
            ftle=new_ftle,
            parse_failure_rate=new_parse_rate,
            roster=state.roster,
            trust=trust,
            ledger=state.ledger,
            kintsugi=tracker,
            contributions=tuple((k, contribs[k]) for k in sorted(contribs.keys())),
            causal_frontier=tuple((k, frontier[k]) for k in sorted(frontier.keys())),
            tablets=state.tablets,
            last_loop_telemetry=new_tele,
        )
        cue = DownwardCue(
            kintsugi_eligible=tracker.is_eligible(state.beat_period_s),
            kintsugi_gold=kintsugi_event is not None,
            kula_assessment=kula,
            liminal_swap=swap,
            steering_schedule=schedule,
            force_unmaking=force_unmaking,
        )
        return next_state, cue
