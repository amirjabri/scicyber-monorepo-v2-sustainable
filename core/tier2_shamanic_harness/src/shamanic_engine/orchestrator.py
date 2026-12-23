"""Tier 2 ShamanicOrchestrator: deterministic commons coordination policy (pure stdlib).

Lifts the coordination rules shared by games, economies, and benchmarks into Tier 2
so that callers exercise the real policy instead of hard-coding favourable outcomes:

  - bounded extraction claims: per-peer claims are capped at an institutional ceiling
    derived from the governance regime's extraction throttle, so greedy over-claims
    are clipped rather than honoured;
  - bounded equal-share harvest allocation through the exact-integer FlowLedger;
  - hxaro risk-pooling: stressed peers below a threshold receive aid from the richest
    *willing* surplus donors (unwilling actors are skipped), with circulation prestige
    minted by prestige.apply_hxaro_aid_transfer;
  - Kula 3-cycle routing pressure: adaptive-weight directed triangles dilute bilateral
    cliques in TrustGraph (pressure scales as 1 - kula_ratio);
  - Sacred Unmaking renewal: ClayTablet seal, trust inertia erosion, demurrage (basis
    points), commons stipend distribution, and deterministic epoch compaction.

Every loop iterates sorted actor ids or fixed tuples so behaviour is identical across
PYTHONHASHSEED values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from glyphlang.causal import ActorId, EventId
from glyphlang.hashing import canonical_sha256
from scicyber.kula import evaluate_kula_circulation
from shamanic_engine.ledger import COMMONS_POOL_ACTOR, MICRO_UNIT, BalanceEnvelope, FlowLedger
from shamanic_engine.prestige import apply_hxaro_aid_transfer
from shamanic_engine.trust import TrustGraph
from shamanic_engine.unmaking import EpochRecord, seal_and_erode_epoch


def _ordered_unique(items: Sequence[ActorId]) -> tuple[ActorId, ...]:
    return tuple(sorted(dict.fromkeys(items)))


@dataclass(frozen=True, slots=True)
class OrchestrationPolicy:
    """Declarative parameters for the Tier 2 commons coordination policy."""

    base_claim_units: float = 7.0
    max_claim_multiplier: float = 1.0
    watershed_share: float = 0.55
    forest_share: float = 0.45
    hxaro_stress_threshold_micro: int = 22 * MICRO_UNIT
    hxaro_surplus_threshold_micro: int = 30 * MICRO_UNIT
    hxaro_aid_micro: int = 10 * MICRO_UNIT
    hxaro_max_aid_rounds: int = 64
    kula_base_weight: float = 1.20
    kula_pressure_gain: float = 1.20
    renewal_damping_g: float = 0.25

    def __post_init__(self) -> None:
        if self.base_claim_units < 0.0:
            raise ValueError("base_claim_units must be non-negative")
        if self.max_claim_multiplier < 0.0:
            raise ValueError("max_claim_multiplier must be non-negative")
        if self.watershed_share < 0.0 or self.forest_share < 0.0:
            raise ValueError("resource shares must be non-negative")
        if self.hxaro_aid_micro <= 0:
            raise ValueError("hxaro_aid_micro must be positive")
        if self.kula_base_weight < 0.0 or self.kula_pressure_gain < 0.0:
            raise ValueError("kula weights must be non-negative")


@dataclass(frozen=True, slots=True)
class ExtractionPlan:
    """Per-peer claims after institutional ceilings are enforced."""

    admitted_claims: tuple[tuple[ActorId, float], ...]
    watershed_request: float
    forest_request: float
    admitted_units: float
    clipped_units: float


@dataclass(frozen=True, slots=True)
class HarvestAllocation:
    ledger: FlowLedger
    lamport_clock: int
    per_peer_micro: int
    recipients: tuple[ActorId, ...]


@dataclass(frozen=True, slots=True)
class AidRoundOutcome:
    ledger: FlowLedger
    trust_graph: TrustGraph
    lamport_clock: int
    transfers: int
    prestige_minted: float


@dataclass(frozen=True, slots=True)
class CirculationOutcome:
    trust_graph: TrustGraph
    lamport_clock: int
    edges_recorded: int
    kula_ratio_before: float
    kula_ratio_after: float


@dataclass(frozen=True, slots=True)
class RenewalOutcome:
    trust_graph: TrustGraph
    ledger: FlowLedger
    lamport_clock: int
    epoch_record: EpochRecord


class ShamanicOrchestrator:
    """Stateless policy object made of pure functions over Tier 2 immutable state."""

    def __init__(self, policy: OrchestrationPolicy = OrchestrationPolicy()) -> None:
        self.policy = policy

    def claim_ceiling(self, throttle: float) -> float:
        """Per-peer extraction ceiling for the active governance throttle."""
        return round(
            self.policy.base_claim_units
            * max(0.0, float(throttle))
            * self.policy.max_claim_multiplier,
            9,
        )

    def plan_extraction(
        self, *, claims: Mapping[ActorId, float], throttle: float
    ) -> ExtractionPlan:
        """Clip every claim to the institutional ceiling and split across substrates."""
        ceiling = self.claim_ceiling(throttle)
        admitted: list[tuple[ActorId, float]] = []
        admitted_units = 0.0
        clipped_units = 0.0
        for aid in sorted(claims.keys()):
            requested = max(0.0, float(claims[aid]))
            granted = round(min(requested, ceiling), 9)
            clipped_units += max(0.0, requested - granted)
            admitted.append((aid, granted))
            admitted_units += granted
        admitted_units = round(admitted_units, 9)
        return ExtractionPlan(
            admitted_claims=tuple(admitted),
            watershed_request=round(admitted_units * self.policy.watershed_share, 9),
            forest_request=round(admitted_units * self.policy.forest_share, 9),
            admitted_units=admitted_units,
            clipped_units=round(clipped_units, 9),
        )

    def allocate_harvest(
        self,
        *,
        ledger: FlowLedger,
        lamport_clock: int,
        epoch: int,
        recipients: Sequence[ActorId],
        harvest_total_units: float,
    ) -> HarvestAllocation:
        """Split admitted harvest equally across recipients as exact integer micro-units."""
        ordered = _ordered_unique(recipients)
        if harvest_total_units <= 0.0 or not ordered:
            return HarvestAllocation(ledger, lamport_clock, 0, ordered)
        per_peer_micro = int((float(harvest_total_units) / float(len(ordered))) * MICRO_UNIT)
        if per_peer_micro <= 0:
            return HarvestAllocation(ledger, lamport_clock, 0, ordered)
        clock = lamport_clock
        cur = ledger
        for aid in ordered:
            clock += 1
            cur = cur.apply_pool_delta(
                actor_id=aid,
                delta_micro=per_peer_micro,
                event_id=EventId(
                    lamport_clock=clock,
                    actor_id="__orchestrator__",
                    digest=canonical_sha256({"kind": "harvest", "epoch": epoch, "actor": aid}),
                ),
            ).ledger
        return HarvestAllocation(cur, clock, per_peer_micro, ordered)

    def run_hxaro_pooling(
        self,
        *,
        ledger: FlowLedger,
        trust: TrustGraph,
        lamport_clock: int,
        epoch: int,
        active_peers: Sequence[ActorId],
        willing_donors: Sequence[ActorId] | None = None,
    ) -> AidRoundOutcome:
        """Aid stressed peers from the richest willing surplus donors, minting prestige.

        willing_donors=None defaults to active_peers. Actors outside willing_donors
        are never asked to donate (voluntary hxaro; defectors may refuse).
        """
        peers = _ordered_unique(active_peers)
        donors_pool = peers if willing_donors is None else _ordered_unique(willing_donors)
        clock = lamport_clock
        cur_ledger = ledger
        cur_trust = trust
        transfers = 0
        prestige_minted = 0.0

        for round_index in range(max(0, self.policy.hxaro_max_aid_rounds)):
            bals = cur_ledger.balances()
            stressed = sorted(
                [
                    aid
                    for aid in peers
                    if bals.get(aid, 0) < self.policy.hxaro_stress_threshold_micro
                ],
                key=lambda aid: (bals.get(aid, 0), aid),
            )
            if not stressed:
                break
            donors = sorted(
                [
                    aid
                    for aid in donors_pool
                    if bals.get(aid, 0) > self.policy.hxaro_surplus_threshold_micro
                ],
                key=lambda aid: (-bals.get(aid, 0), aid),
            )
            recipient = stressed[0]
            donor = None
            for candidate in donors:
                if candidate != recipient:
                    donor = candidate
                    break
            if donor is None:
                break
            clock += 1
            outcome = apply_hxaro_aid_transfer(
                ledger=cur_ledger,
                trust=cur_trust,
                peer_ids=peers,
                donor_id=donor,
                recipient_id=recipient,
                amount_micro=self.policy.hxaro_aid_micro,
                event_id=EventId(
                    lamport_clock=clock,
                    actor_id="__orchestrator__",
                    digest=canonical_sha256(
                        {
                            "kind": "hxaro",
                            "epoch": epoch,
                            "round": round_index,
                            "donor": donor,
                            "recipient": recipient,
                        }
                    ),
                ),
            )
            if outcome.ledger_result.executed_micro <= 0:
                break
            cur_ledger = outcome.ledger_result.ledger
            cur_trust = outcome.trust_graph
            transfers += 1
            prestige_minted = round(prestige_minted + outcome.prestige_minted, 6)

        return AidRoundOutcome(cur_ledger, cur_trust, clock, transfers, prestige_minted)

    def apply_circulation_pressure(
        self,
        *,
        trust: TrustGraph,
        lamport_clock: int,
        epoch: int,
        peer_ids: Sequence[ActorId],
    ) -> CirculationOutcome:
        """Record adaptive-weight directed triangles to dissolve bilateral clique lock-in."""
        peers = _ordered_unique(peer_ids)
        before = evaluate_kula_circulation(trust.to_adjacency_matrix(peers))
        pressure = max(0.0, 1.0 - before.ratio)
        weight = round(
            self.policy.kula_base_weight + self.policy.kula_pressure_gain * pressure, 6
        )
        clock = lamport_clock
        cur = trust
        edges_recorded = 0
        n = len(peers)
        if weight > 0.0 and n >= 3:
            offset = epoch % n
            for start in range(0, n, 3):
                a = peers[(offset + start) % n]
                b = peers[(offset + start + 1) % n]
                c = peers[(offset + start + 2) % n]
                for src, dst in ((a, b), (b, c), (c, a)):
                    clock += 1
                    cur = cur.record_exchange(
                        src,
                        dst,
                        weight,
                        event_id=EventId(
                            lamport_clock=clock,
                            actor_id=src,
                            digest=canonical_sha256(
                                {"kind": "kula_routing", "epoch": epoch, "src": src, "dst": dst}
                            ),
                        ),
                    )
                    edges_recorded += 1
        after = evaluate_kula_circulation(cur.to_adjacency_matrix(peers))
        return CirculationOutcome(
            trust_graph=cur,
            lamport_clock=clock,
            edges_recorded=edges_recorded,
            kula_ratio_before=round(before.ratio, 9),
            kula_ratio_after=round(after.ratio, 9),
        )

    def apply_renewal(
        self,
        *,
        trust: TrustGraph,
        ledger: FlowLedger,
        lamport_clock: int,
        epoch: int,
        prev_tablet_digest: str,
        invariant_summary: str,
        mean_kula_ratio: float,
        mean_ftle: float,
        active_peers: Sequence[ActorId],
        demurrage_bps: int,
    ) -> RenewalOutcome:
        """Seal an epoch into a ClayTablet, erode trust inertia, apply demurrage, compact logs."""
        clock = lamport_clock + 1
        epoch_record = seal_and_erode_epoch(
            epoch=epoch,
            lamport_clock=clock,
            prev_tablet_digest=prev_tablet_digest,
            surviving_glyph_digests=(),
            invariant_summary=invariant_summary,
            mean_kula_ratio=mean_kula_ratio,
            mean_ftle=mean_ftle,
            trust_graph=trust,
            ledger=ledger,
            damping_g=self.policy.renewal_damping_g,
            demurrage_bps=max(0, int(demurrage_bps)),
        )
        cur_ledger = epoch_record.decayed_ledger
        cur_trust = epoch_record.eroded_trust
        peers = _ordered_unique(active_peers)

        pool_balance = cur_ledger.balances().get(COMMONS_POOL_ACTOR, 0)
        if pool_balance > 0 and peers:
            stipend = pool_balance // len(peers)
            if stipend > 0:
                for aid in peers:
                    clock += 1
                    cur_ledger = cur_ledger.apply_transfer(
                        src_actor=COMMONS_POOL_ACTOR,
                        dst_actor=aid,
                        amount_micro=stipend,
                        event_id=EventId(
                            lamport_clock=clock,
                            actor_id=COMMONS_POOL_ACTOR,
                            digest=canonical_sha256(
                                {"kind": "commons_stipend", "epoch": epoch, "actor": aid}
                            ),
                        ),
                    ).ledger

        compacted_ledger, ledger_clock = self._compact_ledger(
            cur_ledger, epoch=epoch, lamport_clock=clock
        )
        compacted_trust, trust_clock = self._compact_trust(
            cur_trust, epoch=epoch, lamport_clock=ledger_clock
        )
        return RenewalOutcome(
            trust_graph=compacted_trust,
            ledger=compacted_ledger,
            lamport_clock=trust_clock,
            epoch_record=epoch_record,
        )

    def _compact_ledger(
        self, ledger: FlowLedger, *, epoch: int, lamport_clock: int
    ) -> tuple[FlowLedger, int]:
        """Re-materialise exact balances as a fresh op-log (Sacred Unmaking epoch erasure)."""
        if ledger.conserved:
            return ledger, lamport_clock
        snapshot = ledger.balances()
        base_env = ledger.default_envelope
        peak = max([0] + [abs(value) for value in snapshot.values()])
        wide_env = BalanceEnvelope(
            min_micro=min(base_env.min_micro, -peak - MICRO_UNIT),
            max_micro=max(base_env.max_micro, peak * 2 + MICRO_UNIT),
            gamma=base_env.gamma,
        )
        rebuilt = FlowLedger(conserved=False, default_envelope=wide_env)
        clock = lamport_clock
        for aid in sorted(snapshot.keys()):
            if snapshot[aid] == 0:
                continue
            clock += 1
            rebuilt = rebuilt.apply_pool_delta(
                actor_id=aid,
                delta_micro=snapshot[aid],
                event_id=EventId(
                    lamport_clock=clock,
                    actor_id="__orchestrator__",
                    digest=canonical_sha256(
                        {"kind": "epoch_checkpoint", "epoch": epoch, "actor": aid}
                    ),
                ),
            ).ledger
        restored = FlowLedger(
            conserved=False,
            default_envelope=base_env,
            envelopes=ledger.envelopes,
            ops=rebuilt.ops,
        )
        return restored, clock

    def _compact_trust(
        self, trust: TrustGraph, *, epoch: int, lamport_clock: int
    ) -> tuple[TrustGraph, int]:
        """Re-materialise trust edge weights as a fresh causal op-log."""
        edges = trust.edge_weights()
        rebuilt = TrustGraph.empty()
        clock = lamport_clock
        for src, dst in sorted(edges.keys()):
            weight = edges[(src, dst)]
            if weight <= 1e-4:
                continue
            clock += 1
            rebuilt = rebuilt.record_exchange(
                src,
                dst,
                weight,
                event_id=EventId(
                    lamport_clock=clock,
                    actor_id="__orchestrator__",
                    digest=canonical_sha256(
                        {"kind": "trust_checkpoint", "epoch": epoch, "src": src, "dst": dst}
                    ),
                ),
            )
        return rebuilt, clock
