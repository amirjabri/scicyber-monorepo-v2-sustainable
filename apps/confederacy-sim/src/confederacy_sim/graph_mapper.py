"""Lift confederacy simulation states into Tier 2 ``CyberneticGraphSnapshot`` graphs."""

from __future__ import annotations

import math

from scicyber import kuramoto_order_parameter, kula_circulation_ratio
from shamanic_engine import gini_coefficient
from shamanic_engine.graph_snapshot import (
    ActorToken,
    CommonsToken,
    CyberneticGraphSnapshot,
    FlowEdgeToken,
    GlobalContextToken,
    OperatorActionToken,
)

from confederacy_sim.simulation import (
    ConfederacyAction,
    ConfederacyState,
)

OPERATOR_KIND_MAP: dict[str, str] = {
    "none": "no_op",
    "extract": "extraction",
    "redistribute": "kula_redistribution",
    "enforce_taboo": "taboo_closure",
    "repair": "kintsugi_repair",
    "audit": "counter_power_audit",
    "rotate_steward": "stewardship_rotation",
    "invest": "regenerative_investment",
}
SYMMETRIC_KINDS: frozenset[str] = frozenset(
    {"redistribute", "repair", "invest", "rotate_steward"}
)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    if not math.isfinite(value):
        return low
    return max(low, min(high, float(value)))


def _adjacency(state: ConfederacyState) -> list[list[float]]:
    n = len(state.actors)
    matrix = [[0.0] * n for _ in range(n)]
    for link in state.links:
        if link.src_idx < n and link.dst_idx < n and link.src_idx != link.dst_idx:
            matrix[link.src_idx][link.dst_idx] = round(_clamp(link.weight), 6)
    return matrix


def to_cybernetic_graph(
    state: ConfederacyState,
    action: ConfederacyAction | None = None,
) -> CyberneticGraphSnapshot:
    """Convert a ``ConfederacyState`` into the universal dimensionless graph."""
    actors = tuple(
        ActorToken(
            actor_id=actor.actor_id,
            reserve_ratio=_clamp(actor.reserve_ratio),
            extraction_demand=_clamp(actor.extraction_demand, 0.0, 2.0),
            compliance_score=_clamp(actor.compliance_score),
            local_centrality=_clamp(actor.centrality),
            stress_heat=_clamp(actor.stress_heat),
            cooldown_norm=round(
                0.0
                if not any(
                    commons.fallow_locked and commons.region == actor.region
                    for commons in state.commons
                )
                else 1.0,
                6,
            ),
            hoarding_ratio=_clamp(actor.hoarding_ratio),
        )
        for actor in state.actors
    )
    edges = tuple(
        FlowEdgeToken(
            src_idx=link.src_idx,
            dst_idx=link.dst_idx,
            weight=_clamp(link.weight),
            asymmetry=_clamp(link.asymmetry),
            kula_participation=round(_clamp(0.5 + 0.5 * link.weight), 6),
            solidity=round(_clamp(0.75 + 0.25 * link.weight), 6),
            rupture_flag=bool(link.asymmetry > 0.75),
        )
        for link in state.links
    )
    commons = tuple(
        CommonsToken(
            commons_id=commons_item.commons_id,
            stock_ratio=_clamp(commons_item.stock_ratio),
            cbf_margin=round(_clamp(commons_item.stock_ratio - 0.38), 6),
            fallow_locked=bool(commons_item.fallow_locked),
            regen_rate=_clamp(commons_item.regen_rate, 0.0, 1.0),
            shock_intensity=_clamp(commons_item.shock_intensity),
        )
        for commons_item in state.commons
    )
    phases = [
        2.0 * math.pi * _clamp(actor.reserve_ratio) for actor in state.actors
    ]
    adjacency = _adjacency(state)
    global_ctx = GlobalContextToken(
        kuramoto_r=round(_clamp(kuramoto_order_parameter(phases)), 6),
        kula_ratio=round(_clamp(kula_circulation_ratio(adjacency)), 6),
        wealth_gini=round(
            _clamp(gini_coefficient([a.reserve_ratio for a in state.actors])), 6
        ),
        max_centrality=round(
            _clamp(max((a.centrality for a in state.actors), default=0.0)), 6
        ),
        unmaking_phase=round((state.epoch % 10) / 10.0, 6),
        concern_level=round(
            _clamp(
                sum(a.stress_heat for a in state.actors)
                / max(1, len(state.actors))
            ),
            6,
        ),
    )
    action_token: OperatorActionToken | None = None
    if action is not None:
        kind = OPERATOR_KIND_MAP.get(action.kind, "no_op")
        action_token = OperatorActionToken(
            operator_kind=kind,
            target_actor_idx=max(0, min(len(actors) - 1, int(action.target_actor_idx))),
            target_commons_idx=max(
                0, min(len(commons) - 1, int(action.target_commons_idx))
            ),
            magnitude=round(float(action.magnitude), 6),
            symmetry_flag=bool(action.kind in SYMMETRIC_KINDS),
        )
    return CyberneticGraphSnapshot(
        actors=actors,
        edges=edges,
        commons=commons,
        global_ctx=global_ctx,
        action=action_token,
    )


__all__ = ["OPERATOR_KIND_MAP", "SYMMETRIC_KINDS", "to_cybernetic_graph"]
