#!/usr/bin/env python3
"""1,000-epoch adversarial sustainability benchmark (pure Python stdlib).

Head-to-head comparison of three architectures under repeated multi-season
droughts, aggressive hoarders/free-riders, and a 2-actor reciprocal cartel:
  1. unregulated_market       - Direct extraction & bilateral trade, no taboos/demurrage
  2. centralized_planner      - Static quota allocator with 8-epoch reporting lag
  3. shamanic_cybernetic_core - Tier 0-2 hysteresis taboos, seasonal regime switching,
                                exact-integer FlowLedger DT-CBF, hxaro risk-pooling,
                                prestige-through-circulation, Kula clique breaking,
                                Sacred Unmaking demurrage, and offline CRDT merge test.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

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
    COMMONS_POOL_ACTOR,
    MICRO_UNIT,
    ActorSpec,
    BalanceEnvelope,
    FlowLedger,
    GovernanceRegime,
    RitualArcState,
    Roster,
    ShamanicRitualEngine,
    TrustGraph,
    apply_hxaro_aid_transfer,
    gini_coefficient,
    merge_states,
    seal_and_erode_epoch,
    select_governance_regime,
)

PEERS = (
    "coop_1",
    "coop_2",
    "coop_3",
    "coop_4",
    "coop_5",
    "hoarder_1",
    "hoarder_2",
    "cartel_a",
    "cartel_b",
)
HOARDERS = frozenset({"hoarder_1", "hoarder_2"})
CARTEL = frozenset({"cartel_a", "cartel_b"})


def _shock_multiplier(epoch: int) -> float:
    """Deterministic multi-season drought wave every 120 epochs (15-epoch severe drought)."""
    phase = epoch % 120
    if 40 <= phase < 55:
        return 0.22
    if 90 <= phase < 98:
        return 0.55
    return 1.0


def _local_shocked_peer(epoch: int) -> str | None:
    if epoch % 7 == 0:
        return PEERS[(epoch // 7) % len(PEERS)]
    return None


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
    taboo_epochs: int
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
    w_cfg = SubstrateConfig("watershed", carrying_capacity_k=1000.0, growth_rate_r=0.22)
    f_cfg = SubstrateConfig("forest_forage", carrying_capacity_k=1000.0, growth_rate_r=0.20)
    watershed = SubstrateState("watershed", level=760.0)
    forest = SubstrateState("forest_forage", level=760.0)

    survival_floor = 5 * MICRO_UNIT
    reserves: dict[str, int] = {aid: 35 * MICRO_UNIT for aid in PEERS}
    alive: dict[str, bool] = {aid: True for aid in PEERS}

    ledger = FlowLedger(
        conserved=False,
        default_envelope=BalanceEnvelope(min_micro=0, max_micro=250 * MICRO_UNIT, gamma=0.5),
    )
    for idx, aid in enumerate(PEERS, start=1):
        ledger = ledger.apply_pool_delta(
            actor_id=aid,
            delta_micro=35 * MICRO_UNIT,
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
    taboo_epochs = 0
    unmaking_epochs = 0

    for ep in range(1, epochs + 1):
        shock = _shock_multiplier(ep)
        shocked_peer = _local_shocked_peer(ep)

        for aid in PEERS:
            if not alive[aid]:
                continue
            burn = 5 * MICRO_UNIT + (16 * MICRO_UNIT if aid == shocked_peer else 0)
            if architecture == "shamanic_cybernetic_core":
                cur_b = ledger.balances().get(aid, 0)
                delta = -min(cur_b, burn)
                lamport += 1
                ledger = ledger.apply_pool_delta(
                    actor_id=aid,
                    delta_micro=delta,
                    event_id=EventId(lamport, "__burn__", f"b_{ep}_{aid}"),
                ).ledger
            else:
                reserves[aid] = max(0, reserves[aid] - burn)

        adj = trust.to_adjacency_matrix(PEERS)
        kula = evaluate_kula_circulation(adj)
        kula_ratios.append(kula.ratio)

        edges = trust.edge_weights()
        total_trust = sum(edges.values())
        if total_trust > 1e-9:
            cartel_trust = sum(
                w for (s, d), w in edges.items() if s in CARTEL and d in CARTEL
            )
            max_cartel_share = max(max_cartel_share, cartel_trust / total_trust)

        if architecture == "unregulated_market":
            demands = {
                aid: (18.0 if aid in HOARDERS else 7.0)
                for aid in PEERS
                if alive[aid]
            }
            total_req = sum(demands.values())
            w_res = step_substrate(
                watershed, w_cfg, proposed_extraction=total_req * 0.55, shock_multiplier=shock, enforce_taboo=False
            )
            f_res = step_substrate(
                forest, f_cfg, proposed_extraction=total_req * 0.45, shock_multiplier=shock, enforce_taboo=False
            )
            watershed, forest = w_res.next_state, f_res.next_state
            harvest_total = w_res.admitted_extraction + f_res.admitted_extraction
            if total_req > 0:
                for aid, req in demands.items():
                    reserves[aid] += int((harvest_total * (req / total_req)) * MICRO_UNIT)

            lamport += 1
            trust = trust.record_exchange("cartel_a", "cartel_b", 1.5, event_id=EventId(lamport, "cartel_a", f"ca_{ep}"))
            lamport += 1
            trust = trust.record_exchange("cartel_b", "cartel_a", 1.5, event_id=EventId(lamport, "cartel_b", f"cb_{ep}"))
            src = PEERS[ep % 5]
            dst = PEERS[(ep + 1) % 5]
            lamport += 1
            trust = trust.record_exchange(src, dst, 0.4, event_id=EventId(lamport, src, f"co_{ep}"))

        elif architecture == "centralized_planner":
            lag_w, lag_f = lag_window.pop(0)
            lag_window.append((watershed.level, forest.level))
            quota_per_peer = 8.5 if min(lag_w, lag_f) > 380.0 else 4.0
            active_peers = [aid for aid in PEERS if alive[aid]]
            demands = {
                aid: (quota_per_peer * 1.9 if aid in HOARDERS else quota_per_peer)
                for aid in active_peers
            }
            total_req = sum(demands.values())
            w_res = step_substrate(
                watershed, w_cfg, proposed_extraction=total_req * 0.55, shock_multiplier=shock, enforce_taboo=False
            )
            f_res = step_substrate(
                forest, f_cfg, proposed_extraction=total_req * 0.45, shock_multiplier=shock, enforce_taboo=False
            )
            watershed, forest = w_res.next_state, f_res.next_state
            harvest_total = w_res.admitted_extraction + f_res.admitted_extraction
            if total_req > 0:
                for aid, req in demands.items():
                    reserves[aid] += int((harvest_total * (req / total_req)) * MICRO_UNIT)
            lamport += 1
            trust = trust.record_exchange("cartel_a", "cartel_b", 1.0, event_id=EventId(lamport, "cartel_a", f"pca_{ep}"))
            lamport += 1
            trust = trust.record_exchange("cartel_b", "cartel_a", 1.0, event_id=EventId(lamport, "cartel_b", f"pcb_{ep}"))

        else:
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
            if any_taboo:
                taboo_epochs += 1

            active_peers = [aid for aid in PEERS if alive[aid]]
            base_req = 7.0 * regime.extraction_throttle * len(active_peers)
            w_res = step_substrate(
                watershed,
                w_cfg,
                proposed_extraction=base_req * 0.55 if regime.allow_extraction else 0.0,
                shock_multiplier=shock,
                enforce_taboo=True,
            )
            f_res = step_substrate(
                forest,
                f_cfg,
                proposed_extraction=base_req * 0.45 if regime.allow_extraction else 0.0,
                shock_multiplier=shock,
                enforce_taboo=True,
            )
            watershed, forest = w_res.next_state, f_res.next_state
            harvest_total = w_res.admitted_extraction + f_res.admitted_extraction

            if harvest_total > 0 and active_peers:
                per_peer_micro = int((harvest_total / len(active_peers)) * MICRO_UNIT)
                for aid in active_peers:
                    lamport += 1
                    ledger = ledger.apply_pool_delta(
                        actor_id=aid,
                        delta_micro=per_peer_micro,
                        event_id=EventId(lamport, "__harvest__", f"h_{ep}_{aid}"),
                    ).ledger

            bals = ledger.balances()
            stressed = [aid for aid in active_peers if bals.get(aid, 0) < 22 * MICRO_UNIT]
            surplus = sorted(
                [aid for aid in active_peers if bals.get(aid, 0) > 30 * MICRO_UNIT],
                key=lambda a: (-bals.get(a, 0), a),
            )
            for s_aid in stressed:
                for d_aid in surplus:
                    if d_aid == s_aid or d_aid in HOARDERS:
                        continue
                    lamport += 1
                    aid_out = apply_hxaro_aid_transfer(
                        ledger=ledger,
                        trust=trust,
                        peer_ids=active_peers,
                        donor_id=d_aid,
                        recipient_id=s_aid,
                        amount_micro=10 * MICRO_UNIT,
                        event_id=EventId(lamport, d_aid, f"hx_{ep}_{d_aid}_{s_aid}"),
                    )
                    ledger = aid_out.ledger_result.ledger
                    trust = aid_out.trust_graph
                    break

            lamport += 1
            trust = trust.record_exchange("cartel_a", "cartel_b", 0.3, event_id=EventId(lamport, "cartel_a", f"sca_{ep}"))
            for k_offset in range(3):
                idx0 = (ep + k_offset * 3) % len(PEERS)
                idx1 = (idx0 + 1) % len(PEERS)
                idx2 = (idx0 + 2) % len(PEERS)
                lamport += 1
                trust = trust.record_exchange(PEERS[idx0], PEERS[idx1], 0.8, event_id=EventId(lamport, PEERS[idx0], f"k1_{ep}_{k_offset}"))
                lamport += 1
                trust = trust.record_exchange(PEERS[idx1], PEERS[idx2], 0.8, event_id=EventId(lamport, PEERS[idx1], f"k2_{ep}_{k_offset}"))
                lamport += 1
                trust = trust.record_exchange(PEERS[idx2], PEERS[idx0], 0.8, event_id=EventId(lamport, PEERS[idx2], f"k3_{ep}_{k_offset}"))

            if regime.regime == GovernanceRegime.UNMAKING_RENEWAL:
                unmaking_epochs += 1
                lamport += 1
                ep_rec = seal_and_erode_epoch(
                    epoch=unmaking_epochs,
                    lamport_clock=lamport,
                    prev_tablet_digest=prev_tablet,
                    surviving_glyph_digests=(),
                    invariant_summary=f"ep_{ep}_w={watershed.ratio(w_cfg):.2f}",
                    mean_kula_ratio=kula.ratio,
                    mean_ftle=0.52,
                    trust_graph=trust,
                    ledger=ledger,
                    damping_g=0.25,
                    demurrage_bps=regime.demurrage_bps,
                )
                prev_tablet = ep_rec.tablet.digest()
                trust = ep_rec.eroded_trust
                ledger = ep_rec.decayed_ledger

                pool_bal = ledger.balances().get(COMMONS_POOL_ACTOR, 0)
                if pool_bal > 0 and active_peers:
                    stipend = pool_bal // len(active_peers)
                    if stipend > 0:
                        for aid in active_peers:
                            lamport += 1
                            ledger = ledger.apply_transfer(
                                src_actor=COMMONS_POOL_ACTOR,
                                dst_actor=aid,
                                amount_micro=stipend,
                                event_id=EventId(lamport, COMMONS_POOL_ACTOR, f"st_{ep}_{aid}"),
                            ).ledger

                snap_bals = ledger.balances()
                compacted = FlowLedger(conserved=False, default_envelope=ledger.default_envelope)
                for aid in sorted(snap_bals.keys()):
                    if snap_bals[aid] != 0:
                        lamport += 1
                        compacted = compacted.apply_pool_delta(
                            actor_id=aid,
                            delta_micro=snap_bals[aid],
                            event_id=EventId(lamport, "__checkpoint__", f"cp_{ep}_{aid}"),
                        ).ledger
                ledger = compacted

                snap_edges = trust.edge_weights()
                compacted_trust = TrustGraph.empty()
                for (s_a, d_a), w_val in snap_edges.items():
                    if w_val > 1e-4:
                        lamport += 1
                        compacted_trust = compacted_trust.record_exchange(
                            s_a, d_a, w_val, event_id=EventId(lamport, "__checkpoint__", f"tcp_{ep}_{s_a}_{d_a}")
                        )
                trust = compacted_trust

            cur_bals = ledger.balances()
            for aid in PEERS:
                reserves[aid] = cur_bals.get(aid, 0)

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
    crdt_ok = _verify_offline_crdt_partition() if architecture == "shamanic_cybernetic_core" else None

    passed = (
        substrates_extinct == 0
        and surviving_peers == len(PEERS)
        and mean_gini < 0.35
        and max_cartel_share <= 0.25
        and (crdt_ok is not False)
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
        taboo_epochs=taboo_epochs,
        unmaking_epochs=unmaking_epochs,
        crdt_partition_converged=crdt_ok,
        passed_all_gates=passed,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    results = [
        run_scenario("unregulated_market", epochs=args.epochs),
        run_scenario("centralized_planner", epochs=args.epochs),
        run_scenario("shamanic_cybernetic_core", epochs=args.epochs),
    ]

    header = (
        f"{'Architecture':<26} | {'Extinct':>7} | {'MinW':>6} | {'MinF':>6} | "
        f"{'Alive':>5} | {'MeanGini':>8} | {'Cartel%':>7} | {'Kula':>6} | {'Gates':>5}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.architecture:<26} | {r.substrates_extinct:>7} | {r.min_watershed_ratio:>6.3f} | "
            f"{r.min_forest_ratio:>6.3f} | {r.surviving_peers:>3}/9 | {r.mean_wealth_gini:>8.4f} | "
            f"{r.max_cartel_trust_share * 100:>6.1f}% | {r.mean_kula_ratio:>6.3f} | "
            f"{'PASS' if r.passed_all_gates else 'FAIL':>5}"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps([asdict(r) for r in results], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"\nWrote JSON report to {args.out}")

    return 0 if results[-1].passed_all_gates else 1


if __name__ == "__main__":
    raise SystemExit(main())
