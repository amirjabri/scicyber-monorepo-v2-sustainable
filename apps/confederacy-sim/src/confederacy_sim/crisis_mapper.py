"""Map the 13 hidden mechanisms onto 5 planetary crisis gauges x 6 regions (2026-2060)."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from confederacy_sim.mechanisms import MECHANISMS, MECHANISM_BY_KEY
from confederacy_sim.simulation import (
    REGIONS,
    ConfederacyAction,
    ConfederacySimulator,
    ConfederacyState,
)

GAUGE_NAMES: tuple[str, ...] = (
    "warming",
    "toxicity",
    "corruption",
    "conflict",
    "debt_stress",
)
HORIZON_START_YEAR = 2026
HORIZON_END_YEAR = 2060
HORIZON_EPOCHS = HORIZON_END_YEAR - HORIZON_START_YEAR + 1

#: Each mechanism's primary planetary gauge and mitigation weight.
MECHANISM_GAUGE_MAP: dict[str, tuple[str, float]] = {
    mechanism.key: (mechanism.primary_gauge, 0.06) for mechanism in MECHANISMS
}


def _clamp(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))


def regional_gauges(state: ConfederacyState) -> dict[str, dict[str, float]]:
    """Compute the 5 crisis gauges for each of the 6 regions from a state."""
    mitigation: dict[str, float] = {}
    for key in state.active_mechanisms:
        gauge, weight = MECHANISM_GAUGE_MAP[key]
        mitigation[gauge] = mitigation.get(gauge, 0.0) + weight

    gauges: dict[str, dict[str, float]] = {}
    for region in REGIONS:
        actors = [actor for actor in state.actors if actor.region == region]
        commons = [item for item in state.commons if item.region == region]
        stocks = [item.stock_ratio for item in commons] or [
            sum(a.reserve_ratio for a in state.actors) / max(1, len(state.actors))
        ]
        extraction = [actor.extraction_demand for actor in actors] or [0.0]
        hoarding = [actor.hoarding_ratio for actor in actors] or [0.0]
        centrality = [actor.centrality for actor in actors] or [0.0]
        reserves = [actor.reserve_ratio for actor in actors] or [1.0]
        stress = [actor.stress_heat for actor in actors] or [0.0]
        mean = lambda values: sum(values) / max(1, len(values))  # noqa: E731

        region_links = [
            link for link in state.links if link.src_idx < len(state.actors)
        ]
        asymmetry = mean([link.asymmetry for link in region_links] or [0.0])

        warming = _clamp(
            0.60 * (1.0 - mean(stocks)) + 0.40 * min(1.0, mean(extraction) / 1.5)
        )
        toxicity = _clamp(0.50 * mean(hoarding) + 0.50 * (1.0 - mean(stocks)))
        corruption = _clamp(0.60 * max(centrality) + 0.40 * mean(hoarding))
        conflict = _clamp(0.50 * mean(stress) + 0.50 * asymmetry)
        debt_stress = _clamp(0.60 * (1.0 - mean(reserves)) + 0.40 * mean(stress))

        raw = {
            "warming": warming,
            "toxicity": toxicity,
            "corruption": corruption,
            "conflict": conflict,
            "debt_stress": debt_stress,
        }
        gauges[region] = {
            name: round(_clamp(value * max(0.55, 1.0 - mitigation.get(name, 0.0))), 6)
            for name, value in raw.items()
        }
    return gauges


def global_gauges(regional: dict[str, dict[str, float]]) -> dict[str, float]:
    """Mean of each gauge across the 6 regions."""
    if not regional:
        return {name: 0.0 for name in GAUGE_NAMES}
    rows = list(regional.values())
    return {
        name: round(sum(row[name] for row in rows) / len(rows), 6)
        for name in GAUGE_NAMES
    }


def crisis_trajectory(
    *,
    simulator: ConfederacySimulator | None = None,
    epochs: int = HORIZON_EPOCHS,
    actions: Sequence[ConfederacyAction | None] | None = None,
) -> list[dict[str, object]]:
    """Roll the simulator forward and record gauges for 2026..2060."""
    sim = simulator or ConfederacySimulator()
    state = sim.initial_state()
    frames: list[dict[str, object]] = []
    for epoch in range(epochs):
        action = actions[epoch] if actions is not None and epoch < len(actions) else None
        if epoch > 0 or action is not None:
            state = sim.step(state, action)
        regional = regional_gauges(state)
        frames.append(
            {
                "epoch": epoch,
                "year": HORIZON_START_YEAR + epoch,
                "global": global_gauges(regional),
                "regions": regional,
            }
        )
    return frames


def mechanism_gauge_table() -> list[dict[str, str]]:
    """Readable mapping of the 13 mechanisms to their primary crisis gauge."""
    return [
        {
            "mechanism": mechanism.key,
            "family": mechanism.family,
            "gauge": MECHANISM_GAUGE_MAP[mechanism.key][0],
            "label": mechanism.label,
        }
        for mechanism in MECHANISMS
    ]


def disabled_mechanism_impact(
    disabled: Iterable[str], *, epochs: int = 24
) -> dict[str, float]:
    """Global gauge means when the given mechanisms are disabled (ablation)."""
    sim = ConfederacySimulator(disabled=tuple(disabled))
    frames = crisis_trajectory(simulator=sim, epochs=epochs)
    tail = frames[-1]["global"]
    assert isinstance(tail, dict)
    return {name: float(tail[name]) for name in GAUGE_NAMES}


__all__ = [
    "GAUGE_NAMES",
    "HORIZON_END_YEAR",
    "HORIZON_EPOCHS",
    "HORIZON_START_YEAR",
    "MECHANISM_BY_KEY",
    "MECHANISM_GAUGE_MAP",
    "crisis_trajectory",
    "disabled_mechanism_impact",
    "global_gauges",
    "mechanism_gauge_table",
    "regional_gauges",
]
