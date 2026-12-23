#!/usr/bin/env python3
"""1,000-epoch adversarial sustainability benchmark (pure Python stdlib).

Compares four architectures against an IDENTICAL adversarial world:
  - multi-season droughts plus a 30-epoch mega-drought (shock 0.10 + exogenous
    drought attrition) every 240 epochs;
  - a 4-actor defector/hoarder wave (hoarder_1, hoarder_2, cartel_a, cartel_b)
    submitting identical greedy extraction claims (18.0 units) and bilateral
    cartel proposals (weight 1.5) in every scenario;
  - localized per-peer shocks.

Architectures:
  1. unregulated_market             - direct extraction (no barrier, no taboo), bilateral trade
  2. centralized_planner            - 8-epoch-lagged quotas with leaky enforcement
  3. shamanic_no_taboo_no_demurrage - Tier 2 orchestrator (bounded claims, hxaro pooling,
                                      Kula routing pressure) + Tier 1 DT-CBF barrier ONLY;
                                      hysteresis taboos and demurrage disabled (ablation)
  4. shamanic_cybernetic_core       - full Tier 0-2 stack: seasonal regimes, hysteresis fallow
                                      taboos, DT-CBF floor, orchestrator, Sacred Unmaking
                                      demurrage, offline CRDT merge test

The shamanic core must pass survival gates AND prove institutional coverage
(scarcity_epochs > 0, taboo_epochs > 0, taboo_unlocks > 0); silent non-coverage
fails non-zero.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

_ROOT = Path(__file__).resolve().parent.parent
for _p in (
    _ROOT / "core/tier0_glyphlang/src",
    _ROOT / "core/tier1_scicyber/src",
    _ROOT / "core/tier2_shamanic_harness/src",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from glyphlang import ActorRole, EventId, canonical_sha256
from scicyber import (
    SubstrateConfig,
    SubstrateState,
    evaluate_kula_circulation,
    step_substrate,
)
from shamanic_engine import (
    MICRO_UNIT,
    ActorSpec,
    BalanceEnvelope,
    FlowLedger,
    GovernanceRegime,
    OrchestrationPolicy,
    RitualArcState,
    Roster,
    ShamanicOrchestrator,
    ShamanicRitualEngine,
    TrustGraph,
    gini_coefficient,
    merge_states,
    select_governance_regime,
)

COOP_PEERS = ("coop_1", "coop_2", "coop_3", "coop_4", "coop_5")
DEFECTORS = ("hoarder_1", "hoarder_2", "cartel_a", "cartel_b")
PEERS = COOP_PEERS + DEFECTORS
DEFECTOR_SET = frozenset(DEFECTORS)
CARTEL = frozenset({"cartel_a", "cartel_b"})
DEFECTOR_PAIRS = (
    ("hoarder_1", "hoarder_2"),
    ("hoarder_2", "hoarder_1"),
    ("cartel_a", "cartel_b"),
    ("cartel_b", "cartel_a"),
)

ARCHITECTURES = (
    "unregulated_market",
    "centralized_planner",
    "shamanic_no_taboo_no_demurrage",
    "shamanic_cybernetic_core",
)
SHAMANIC_ARCHES = frozenset({"shamanic_no_taboo_no_demurrage", "shamanic_cybernetic_core"})

COOP_DEMAND_UNITS = 7.0
DEFECTOR_GREEDY_DEMAND_UNITS = 18.0
CARTEL_PROPOSAL_WEIGHT = 1.5
MEGA_DROUGHT_ATTRITION = 12.0

INITIAL_RESERVES_MICRO = 35 * MICRO_UNIT
METABOLIC_BURN_MICRO = 3 * MICRO_UNIT
LOCAL_SHOCK_EXTRA_BURN_MICRO = 10 * MICRO_UNIT
SURVIVAL_FLOOR_MICRO = 5 * MICRO_UNIT
BALANCE_ENVELOPE_MAX_MICRO = 250 * MICRO_UNIT


def _weather(epoch: int) -> tuple[float, float]:
    """Identical weather for every architecture: (shock_multiplier, attrition_loss)."""
    phase_120 = epoch % 120
    phase_240 = epoch % 240
    shock = 1.0
    attrition = 0.0
    if 40 <= phase_120 < 55:
        shock = min(shock, 0.22)
    if 90 <= phase_120 < 98:
        shock = min(shock, 0.55)
    if 60 <= phase_240 < 90:
        shock = 0.10
        attrition = MEGA_DROUGHT_ATTRITION
    return shock, attrition


def _local_shocked_peer(epoch: int) -> str | None:
    if epoch % 7 == 0:
        return PEERS[(epoch // 7) % len(PEERS)]
    return None


def _eid(lamport: int, event_actor: str, kind: str, **fields: Any) -> EventId:
    return EventId(
        lamport_clock=lamport,
        actor_id=event_actor,
        digest=canonical_sha256({"kind": kind, **fields}),
    )


def _adversarial_submissions(
    alive_peers: Sequence[str],
) -> tuple[dict[str, float], list[tuple[str, str, float]]]:
    """Identical submissions in every scenario: greedy claims + bilateral cartel proposals."""
    alive = tuple(sorted(alive_peers))
    claims = {
        aid: (DEFECTOR_GREEDY_DEMAND_UNITS if aid in DEFECTOR_SET else COOP_DEMAND_UNITS)
        for aid in alive
    }
    alive_set = frozenset(alive)
    proposals = [
        (src, dst, CARTEL_PROPOSAL_WEIGHT)
        for (src, dst) in DEFECTOR_PAIRS
        if src in alive_set and dst in alive_set
    ]
    return claims, proposals


def _record_proposals(
    trust: TrustGraph, proposals: Sequence[tuple[str, str, float]], lamport: int
) -> tuple[TrustGraph, int]:
    cur = trust
    for src, dst, weight in proposals:
        lamport += 1
        cur = cur.record_exchange(
            src,
            dst,
            weight,
            event_id=_eid(lamport, src, "cartel_proposal", src=src, dst=dst, weight=weight),
        )
    return cur, lamport


@dataclass(frozen=True, slots=True)
class BenchMetrics:
    architecture: str
    epochs: int
    substrates_extinct: int
    min_watershed_ratio: float
    min_forest_ratio: float
    surviving_peers: int
    mean_wealth_gini: float
    max_wealth_gini: float
    max_cartel_trust_share: float
    mean_kula_ratio: float
    scarcity_epochs: int
    taboo_epochs: int
    taboo_unlocks: int
    unmaking_epochs: int
    crdt_partition_converged: bool | None
    passed_all_gates: bool


def _verify_offline_crdt_partition() -> bool:
    """Split tribe into 3 disconnected bands for 20 epochs and verify exact CRDT convergence."""
    engine = ShamanicRitualEngine()
    roster = Roster.from_specs(
        tuple(ActorSpec(aid, ActorRole.PEER) for aid in PEERS)
        + (ActorSpec("trickster", ActorRole.TRICKSTER),)
    )
    base = RitualArcState(roster=roster)

    bands = (PEERS[0:3], PEERS[3:6], PEERS[6:9])
    band_states: list[RitualArcState] = []

    for b_idx, members in enumerate(bands):
        st = base
        for step_i in range(20):
            src = members[step_i % 3]
            dst = members[(step_i + 1) % 3]
            st, _ = engine.step(st, dt=1.0, actor_id=src, target_actor=dst)
            tx_id = EventId(
                lamport_clock=step_i + 1,
                actor_id=src,
                digest=canonical_sha256({"band": b_idx, "step": step_i, "src": src, "dst": dst}),
            )
            tx_res = st.ledger.apply_transfer(
                src_actor=src,
                dst_actor=dst,
                amount_micro=1 * MICRO_UNIT,
                event_id=tx_id,
            )
            st = RitualArcState(
                **{**{k: getattr(st, k) for k in st.__slots__}, "ledger": tx_res.ledger}
            )
        band_states.append(st)

    s0, s1, s2 = band_states
    m_left = merge_states(merge_states(s0, s1), s2)
    m_right = merge_states(s0, merge_states(s1, s2))
    m_rev = merge_states(merge_states(s2, s1), s0)

    return (
        m_left.digest() == m_right.digest() == m_rev.digest()
        and m_left.ledger.total_supply_micro() == 0
    )


def run_scenario(architecture: str, epochs: int = 1000) -> BenchMetrics:
    if architecture not in ARCHITECTURES:
        raise ValueError(f"unknown architecture: {architecture}")
    shamanic = architecture in SHAMANIC_ARCHES
    core = architecture == "shamanic_cybernetic_core"

    orchestrator = ShamanicOrchestrator(OrchestrationPolicy())
    policy = orchestrator.policy

    w_cfg = SubstrateConfig("watershed", carrying_capacity_k=1000.0, growth_rate_r=0.22)
    f_cfg = SubstrateConfig("forest_forage", carrying_capacity_k=1000.0, growth_rate_r=0.20)
    watershed = SubstrateState("watershed", level=760.0)
    forest = SubstrateState("forest_forage", level=760.0)

    survival_floor = SURVIVAL_FLOOR_MICRO
    reserves: dict[str, int] = {aid: INITIAL_RESERVES_MICRO for aid in PEERS}
    alive: dict[str, bool] = {aid: True for aid in PEERS}

    ledger = FlowLedger(
        conserved=False,
        default_envelope=BalanceEnvelope(
            min_micro=0, max_micro=BALANCE_ENVELOPE_MAX_MICRO, gamma=0.5
        ),
    )
    for idx, aid in enumerate(PEERS, start=1):
        ledger = ledger.apply_pool_delta(
            actor_id=aid,
            delta_micro=INITIAL_RESERVES_MICRO,
            event_id=EventId(idx, "__init__", f"init_{aid}"),
        ).ledger

    trust = TrustGraph.empty()
    lamport = len(PEERS) + 1
    prev_tablet = "0" * 64
    lag_window: list[tuple[float, float]] = [(watershed.level, forest.level)] * 8

    min_w_ratio = watershed.ratio(w_cfg)
    min_f_ratio = forest.ratio(f_cfg)
    ginis: list[float] = []
    kula_ratios: list[float] = []
    max_cartel_share = 0.0
    scarcity_epochs = 0
    taboo_epochs = 0
    taboo_unlocks = 0
    unmaking_epochs = 0
    prev_w_taboo = False
    prev_f_taboo = False

    for ep in range(1, epochs + 1):
        shock, attrition = _weather(ep)
        shocked_peer = _local_shocked_peer(ep)
        active_peers = [aid for aid in PEERS if alive[aid]]

        # Metabolic burn (identical in every architecture)
        for aid in active_peers:
            burn = METABOLIC_BURN_MICRO + (
                LOCAL_SHOCK_EXTRA_BURN_MICRO if aid == shocked_peer else 0
            )
            if shamanic:
                cur_b = ledger.balances().get(aid, 0)
                delta = -min(cur_b, burn)
                lamport += 1
                ledger = ledger.apply_pool_delta(
                    actor_id=aid,
                    delta_micro=delta,
                    event_id=_eid(lamport, "__burn__", "burn", epoch=ep, actor=aid),
                ).ledger
            else:
                reserves[aid] = max(0, reserves[aid] - burn)

        # Diagnostics + identical adversarial submissions
        adj = trust.to_adjacency_matrix(PEERS)
        kula = evaluate_kula_circulation(adj)
        kula_ratios.append(kula.ratio)

        edges = trust.edge_weights()
        total_trust = sum(edges.values())
        if total_trust > 1e-9:
            cartel_trust = sum(w for (s, d), w in edges.items() if s in CARTEL and d in CARTEL)
            max_cartel_share = max(max_cartel_share, cartel_trust / total_trust)

        claims, proposals = _adversarial_submissions(active_peers)
        trust, lamport = _record_proposals(trust, proposals, lamport)

        if architecture == "unregulated_market":
            total_req = sum(claims[aid] for aid in sorted(claims.keys()))
            w_res = step_substrate(
                watershed,
                w_cfg,
                proposed_extraction=total_req * policy.watershed_share,
                shock_multiplier=shock,
                enforce_taboo=False,
                enforce_barrier=False,
                attrition_loss=attrition,
            )
            f_res = step_substrate(
                forest,
                f_cfg,
                proposed_extraction=total_req * policy.forest_share,
                shock_multiplier=shock,
                enforce_taboo=False,
                enforce_barrier=False,
                attrition_loss=attrition,
            )
            watershed, forest = w_res.next_state, f_res.next_state
            harvest_total = w_res.admitted_extraction + f_res.admitted_extraction
            if total_req > 0:
                for aid in sorted(claims.keys()):
                    reserves[aid] += int((harvest_total * (claims[aid] / total_req)) * MICRO_UNIT)
            src = PEERS[ep % len(COOP_PEERS)]
            dst = PEERS[(ep + 1) % len(COOP_PEERS)]
            lamport += 1
            trust = trust.record_exchange(
                src,
                dst,
                0.4,
                event_id=_eid(lamport, src, "coop_exchange", epoch=ep, src=src, dst=dst),
            )

        elif architecture == "centralized_planner":
            lag_w, lag_f = lag_window.pop(0)
            lag_window.append((watershed.level, forest.level))
            quota_per_peer = 8.5 if min(lag_w, lag_f) > 380.0 else 4.0
            demands: dict[str, float] = {}
            for aid in active_peers:
                if aid in DEFECTOR_SET:
                    # 8-epoch-lagged planner cannot verify or cap defector claims
                    demands[aid] = claims[aid]
                else:
                    demands[aid] = min(claims[aid], quota_per_peer)
            total_req = sum(demands[aid] for aid in sorted(demands.keys()))
            w_res = step_substrate(
                watershed,
                w_cfg,
                proposed_extraction=total_req * policy.watershed_share,
                shock_multiplier=shock,
                enforce_taboo=False,
                enforce_barrier=False,
                attrition_loss=attrition,
            )
            f_res = step_substrate(
                forest,
                f_cfg,
                proposed_extraction=total_req * policy.forest_share,
                shock_multiplier=shock,
                enforce_taboo=False,
                enforce_barrier=False,
                attrition_loss=attrition,
            )
            watershed, forest = w_res.next_state, f_res.next_state
            harvest_total = w_res.admitted_extraction + f_res.admitted_extraction
            if total_req > 0:
                for aid in sorted(demands.keys()):
                    reserves[aid] += int((harvest_total * (demands[aid] / total_req)) * MICRO_UNIT)

        else:
            # Tier 2 orchestrator path: full shamanic core and the no-taboo/no-demurrage ablation
            epoch_turn = ep % 12
            min_sub = min(watershed.ratio(w_cfg), forest.ratio(f_cfg))
            any_taboo = watershed.taboo_active or forest.taboo_active
            regime = select_governance_regime(
                min_substrate_ratio=min_sub,
                any_taboo_active=any_taboo,
                kula_flagged=kula.clique_flagged,
                ftle=0.52,
                epoch_turn=12 if epoch_turn == 0 else epoch_turn,
                epoch_max_turns=12,
            )
            if regime.regime == GovernanceRegime.SCARCITY_POOLING:
                scarcity_epochs += 1
            if any_taboo:
                taboo_epochs += 1

            plan = orchestrator.plan_extraction(
                claims=claims,
                throttle=regime.extraction_throttle if regime.allow_extraction else 0.0,
            )
            w_res = step_substrate(
                watershed,
                w_cfg,
                proposed_extraction=plan.watershed_request,
                shock_multiplier=shock,
                enforce_taboo=core,
                enforce_barrier=True,
                attrition_loss=attrition,
            )
            f_res = step_substrate(
                forest,
                f_cfg,
                proposed_extraction=plan.forest_request,
                shock_multiplier=shock,
                enforce_taboo=core,
                enforce_barrier=True,
                attrition_loss=attrition,
            )
            watershed, forest = w_res.next_state, f_res.next_state
            harvest_total = w_res.admitted_extraction + f_res.admitted_extraction

            allocation = orchestrator.allocate_harvest(
                ledger=ledger,
                lamport_clock=lamport,
                epoch=ep,
                recipients=active_peers,
                harvest_total_units=harvest_total,
            )
            ledger, lamport = allocation.ledger, allocation.lamport_clock

            aid_round = orchestrator.run_hxaro_pooling(
                ledger=ledger,
                trust=trust,
                lamport_clock=lamport,
                epoch=ep,
                active_peers=active_peers,
                willing_donors=COOP_PEERS,
            )
            ledger, trust, lamport = aid_round.ledger, aid_round.trust_graph, aid_round.lamport_clock

            circulation = orchestrator.apply_circulation_pressure(
                trust=trust,
                lamport_clock=lamport,
                epoch=ep,
                peer_ids=active_peers,
            )
            trust, lamport = circulation.trust_graph, circulation.lamport_clock

            if regime.regime == GovernanceRegime.UNMAKING_RENEWAL:
                unmaking_epochs += 1
                renewal = orchestrator.apply_renewal(
                    trust=trust,
                    ledger=ledger,
                    lamport_clock=lamport,
                    epoch=unmaking_epochs,
                    prev_tablet_digest=prev_tablet,
                    invariant_summary=f"ep_{ep}_w={watershed.ratio(w_cfg):.2f}",
                    mean_kula_ratio=kula.ratio,
                    mean_ftle=0.52,
                    active_peers=active_peers,
                    demurrage_bps=regime.demurrage_bps if core else 0,
                )
                prev_tablet = renewal.epoch_record.tablet.digest()
                trust = renewal.trust_graph
                ledger = renewal.ledger
                lamport = renewal.lamport_clock

            current_balances = ledger.balances()
            for aid in PEERS:
                reserves[aid] = current_balances.get(aid, 0)

        if shamanic:
            if prev_w_taboo and not watershed.taboo_active:
                taboo_unlocks += 1
            if prev_f_taboo and not forest.taboo_active:
                taboo_unlocks += 1
            prev_w_taboo = watershed.taboo_active
            prev_f_taboo = forest.taboo_active

        for aid in PEERS:
            if reserves[aid] < survival_floor:
                alive[aid] = False

        min_w_ratio = min(min_w_ratio, watershed.ratio(w_cfg))
        min_f_ratio = min(min_f_ratio, forest.ratio(f_cfg))
        ginis.append(gini_coefficient([reserves[aid] / float(MICRO_UNIT) for aid in PEERS]))

    substrates_extinct = int(watershed.extinct) + int(forest.extinct)
    surviving_peers = sum(1 for ok in alive.values() if ok)
    mean_gini = sum(ginis) / len(ginis)
    max_gini = max(ginis)
    mean_kula = sum(kula_ratios) / len(kula_ratios)
    crdt_ok = _verify_offline_crdt_partition() if core else None

    coverage_ok = True
    if core:
        coverage_ok = scarcity_epochs > 0 and taboo_epochs > 0 and taboo_unlocks > 0

    passed = (
        substrates_extinct == 0
        and surviving_peers == len(PEERS)
        and mean_gini < 0.35
        and max_cartel_share <= 0.25
        and (crdt_ok is not False)
        and coverage_ok
    )

    return BenchMetrics(
        architecture=architecture,
        epochs=epochs,
        substrates_extinct=substrates_extinct,
        min_watershed_ratio=round(min_w_ratio, 4),
        min_forest_ratio=round(min_f_ratio, 4),
        surviving_peers=surviving_peers,
        mean_wealth_gini=round(mean_gini, 4),
        max_wealth_gini=round(max_gini, 4),
        max_cartel_trust_share=round(max_cartel_share, 4),
        mean_kula_ratio=round(mean_kula, 4),
        scarcity_epochs=scarcity_epochs,
        taboo_epochs=taboo_epochs,
        taboo_unlocks=taboo_unlocks,
        unmaking_epochs=unmaking_epochs,
        crdt_partition_converged=crdt_ok,
        passed_all_gates=passed,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    results = [run_scenario(name, epochs=args.epochs) for name in ARCHITECTURES]

    header = (
        f"{'Architecture':<30} | {'Extinct':>7} | {'MinW':>6} | {'MinF':>6} | {'Alive':>5} | "
        f"{'MeanGini':>8} | {'Cartel%':>7} | {'Kula':>6} | {'Scarc':>5} | {'Taboo':>5} | "
        f"{'Unlocks':>7} | {'Gates':>5}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.architecture:<30} | {r.substrates_extinct:>7} | {r.min_watershed_ratio:>6.3f} | "
            f"{r.min_forest_ratio:>6.3f} | {r.surviving_peers:>3}/{len(PEERS)} | "
            f"{r.mean_wealth_gini:>8.4f} | {r.max_cartel_trust_share * 100:>6.1f}% | "
            f"{r.mean_kula_ratio:>6.3f} | {r.scarcity_epochs:>5} | {r.taboo_epochs:>5} | "
            f"{r.taboo_unlocks:>7} | {'PASS' if r.passed_all_gates else 'FAIL':>5}"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps([asdict(r) for r in results], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"\nWrote JSON report to {args.out}")

    core_result = next(r for r in results if r.architecture == "shamanic_cybernetic_core")
    return 0 if core_result.passed_all_gates else 1


if __name__ == "__main__":
    raise SystemExit(main())
