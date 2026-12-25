"""Deterministic pure-stdlib confederacy simulation (6 regions, 13 mechanisms)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from glyphlang import canonical_sha256

from confederacy_sim.mechanisms import MECHANISM_BY_KEY, MECHANISM_EFFECTS, resolve_mechanisms

REGIONS: tuple[str, ...] = (
    "north_atlantic",
    "mediterranean",
    "east_asia",
    "south_asia",
    "sub_saharan_africa",
    "andean_pacific",
)

ACTION_KINDS: tuple[str, ...] = (
    "none",
    "extract",
    "redistribute",
    "enforce_taboo",
    "repair",
    "audit",
    "rotate_steward",
    "invest",
)


def _unit_hash(digest: str, salt: str) -> float:
    raw = canonical_sha256({"digest": digest, "salt": salt})
    return int(raw[:8], 16) / float(1 << 32)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    if not math.isfinite(value):
        return low
    return max(low, min(high, float(value)))


@dataclass(frozen=True, slots=True)
class ActorState:
    actor_id: str
    region: str
    reserve_ratio: float
    extraction_demand: float
    compliance_score: float
    hoarding_ratio: float
    centrality: float
    stress_heat: float


@dataclass(frozen=True, slots=True)
class CommonsState:
    commons_id: str
    region: str
    stock_ratio: float
    regen_rate: float
    shock_intensity: float
    fallow_locked: bool


@dataclass(frozen=True, slots=True)
class FlowLink:
    src_idx: int
    dst_idx: int
    weight: float
    asymmetry: float


@dataclass(frozen=True, slots=True)
class ConfederacyAction:
    kind: str = "none"
    target_actor_idx: int = 0
    target_commons_idx: int = 0
    magnitude: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in ACTION_KINDS:
            raise ValueError(f"unknown action kind: {self.kind!r}")


@dataclass(frozen=True, slots=True)
class ConfederacyState:
    epoch: int
    actors: tuple[ActorState, ...]
    commons: tuple[CommonsState, ...]
    links: tuple[FlowLink, ...]
    active_mechanisms: tuple[str, ...]
    disabled_mechanisms: tuple[str, ...]

    @property
    def year(self) -> int:
        """Planetary horizon 2026 -> 2060 mapped onto 34 epochs."""
        return 2026 + int(self.epoch)

    def summary(self) -> dict[str, float]:
        """Compact scalar read-out used by the UI and crisis mapper."""
        mean_reserve = sum(a.reserve_ratio for a in self.actors) / max(1, len(self.actors))
        mean_stock = sum(c.stock_ratio for c in self.commons) / max(1, len(self.commons))
        mean_hoard = sum(a.hoarding_ratio for a in self.actors) / max(1, len(self.actors))
        max_cent = max((a.centrality for a in self.actors), default=0.0)
        mean_stress = sum(a.stress_heat for a in self.actors) / max(1, len(self.actors))
        return {
            "epoch": float(self.epoch),
            "year": float(self.year),
            "mean_reserve_ratio": round(mean_reserve, 6),
            "mean_commons_stock": round(mean_stock, 6),
            "mean_hoarding": round(mean_hoard, 6),
            "max_centrality": round(max_cent, 6),
            "mean_stress_heat": round(mean_stress, 6),
        }


class ConfederacySimulator:
    """Deterministic multi-region confederacy dynamics (no RNG, no IO)."""

    def __init__(
        self,
        *,
        n_actors: int = 7,
        n_commons: int = 2,
        mechanisms: tuple[str, ...] | None = None,
        disabled: tuple[str, ...] = (),
        seed_digest: str = "confederacy-sim-v1",
    ) -> None:
        if not 3 <= n_actors <= 16:
            raise ValueError("n_actors must be within [3, 16]")
        if not 1 <= n_commons <= 6:
            raise ValueError("n_commons must be within [1, 6]")
        self.n_actors = int(n_actors)
        self.n_commons = int(n_commons)
        self.seed_digest = seed_digest
        self.active_mechanisms = resolve_mechanisms(
            enabled=mechanisms, disabled=disabled
        )
        self.disabled_mechanisms = tuple(disabled)

    def initial_state(self) -> ConfederacyState:
        actors: list[ActorState] = []
        for index in range(self.n_actors):
            region = REGIONS[index % len(REGIONS)]
            salt = f"actor:{index}"
            actors.append(
                ActorState(
                    actor_id=f"{region[:3]}-a{index}",
                    region=region,
                    reserve_ratio=round(
                        0.32 + 0.30 * _unit_hash(self.seed_digest, salt), 6
                    ),
                    extraction_demand=round(
                        0.35 + 0.35 * _unit_hash(self.seed_digest, salt + ":d"), 6
                    ),
                    compliance_score=round(
                        0.45 + 0.25 * _unit_hash(self.seed_digest, salt + ":c"), 6
                    ),
                    hoarding_ratio=round(
                        0.10 + 0.15 * _unit_hash(self.seed_digest, salt + ":h"), 6
                    ),
                    centrality=round(1.0 / self.n_actors, 6),
                    stress_heat=round(
                        0.15 + 0.20 * _unit_hash(self.seed_digest, salt + ":s"), 6
                    ),
                )
            )
        commons: list[CommonsState] = []
        for index in range(self.n_commons):
            region = REGIONS[(index * 2) % len(REGIONS)]
            salt = f"commons:{index}"
            commons.append(
                CommonsState(
                    commons_id=f"commons-{index}",
                    region=region,
                    stock_ratio=round(
                        0.62 + 0.20 * _unit_hash(self.seed_digest, salt), 6
                    ),
                    regen_rate=round(
                        0.05 + 0.05 * _unit_hash(self.seed_digest, salt + ":r"), 6
                    ),
                    shock_intensity=round(
                        0.05 + 0.10 * _unit_hash(self.seed_digest, salt + ":k"), 6
                    ),
                    fallow_locked=False,
                )
            )
        links = self._build_links(actors, commons)
        return ConfederacyState(
            epoch=0,
            actors=tuple(actors),
            commons=tuple(commons),
            links=links,
            active_mechanisms=self.active_mechanisms,
            disabled_mechanisms=self.disabled_mechanisms,
        )

    def _build_links(
        self, actors: list[ActorState], commons: list[CommonsState]
    ) -> tuple[FlowLink, ...]:
        links: list[FlowLink] = []
        n = len(actors)
        for index in range(n):
            nxt = (index + 1) % n
            weight = 0.5 * (
                actors[index].reserve_ratio / max(0.001, actors[nxt].reserve_ratio)
            ) / (1.0 + actors[index].reserve_ratio)
            asymmetry = abs(actors[index].reserve_ratio - actors[nxt].reserve_ratio) / max(
                0.05, actors[index].reserve_ratio + actors[nxt].reserve_ratio
            )
            links.append(
                FlowLink(
                    src_idx=index,
                    dst_idx=nxt,
                    weight=round(min(1.0, weight), 6),
                    asymmetry=round(min(1.0, asymmetry), 6),
                )
            )
        if commons:
            links.append(
                FlowLink(
                    src_idx=0,
                    dst_idx=0,
                    weight=round(0.3 + 0.3 * commons[0].stock_ratio, 6),
                    asymmetry=round(0.1 + 0.2 * commons[0].shock_intensity, 6),
                )
            )
        return tuple(links)

    def step(
        self,
        state: ConfederacyState,
        action: ConfederacyAction | None = None,
    ) -> ConfederacyState:
        action = action or ConfederacyAction()
        effects: dict[str, float] = {}
        for key in state.active_mechanisms:
            for name, value in MECHANISM_EFFECTS.get(key, {}).items():
                effects[name] = effects.get(name, 0.0) + value

        epoch = state.epoch + 1
        actors = list(state.actors)
        commons = list(state.commons)

        # --- commons dynamics ------------------------------------------------
        pressure = [0.0] * len(commons)
        for index, actor in enumerate(actors):
            target = self._commons_for(actor.region, commons)
            demand = max(0.0, actor.extraction_demand)
            if "claim_ceiling" in state.active_mechanisms:
                demand = min(demand, 1.0)
            if (
                "taboo_ceiling" in state.active_mechanisms
                and commons[target].stock_ratio < 0.40
            ):
                demand *= 0.5
            if action.kind == "extract" and action.target_actor_idx == index:
                demand += max(0.0, float(action.magnitude))
            pressure[target] += demand

        new_commons: list[CommonsState] = []
        for index, commons_state in enumerate(commons):
            stock = commons_state.stock_ratio
            if action.kind == "invest" and index == action.target_commons_idx:
                stock = _clamp(stock + max(0.0, float(action.magnitude)) * 0.05)
            regen = commons_state.regen_rate + effects.get("regen", 0.0)
            effective_pressure = pressure[index] * (
                0.3 if commons_state.fallow_locked else 1.0
            )
            stock = _clamp(
                stock
                + regen * (1.0 - stock)
                - effective_pressure * 0.05
                - commons_state.shock_intensity * 0.04
                - effects.get("shock", 0.0) * 0.5
            )
            next_fallow = False
            if "fallow_rotation" in state.active_mechanisms and epoch % 5 == 0:
                next_fallow = True
                stock = _clamp(stock + 0.05)
            if action.kind == "enforce_taboo" and index == action.target_commons_idx:
                next_fallow = True
                stock = _clamp(
                    stock + 0.03 + max(0.0, float(action.magnitude)) * 0.02
                )
            new_commons.append(
                CommonsState(
                    commons_id=commons_state.commons_id,
                    region=commons_state.region,
                    stock_ratio=round(stock, 6),
                    regen_rate=commons_state.regen_rate,
                    shock_intensity=commons_state.shock_intensity,
                    fallow_locked=next_fallow,
                )
            )
        commons = new_commons

        # --- actor dynamics ---------------------------------------------------
        updated: list[ActorState] = []
        for index, actor in enumerate(actors):
            target = self._commons_for(actor.region, commons)
            stock = commons[target].stock_ratio
            demand = max(0.0, actor.extraction_demand)
            if "claim_ceiling" in state.active_mechanisms:
                demand = min(demand, 1.0)
            income = demand * 0.15 * stock
            reserve = _clamp(actor.reserve_ratio + income - 0.06)
            compliance = actor.compliance_score
            stress = _clamp(
                actor.stress_heat
                + effects.get("debt_stress", 0.0) * 0.5
                - actor.compliance_score * 0.02
            )
            hoard = _clamp(actor.hoarding_ratio + effects.get("hoarding", 0.0) * 0.5)
            if action.kind == "redistribute":
                if action.target_actor_idx == index:
                    reserve = _clamp(
                        reserve - max(0.0, float(action.magnitude)) * 0.05
                    )
                else:
                    reserve = _clamp(reserve + 0.005)
                hoard = _clamp(hoard - 0.01)
            if action.kind == "audit" and action.target_actor_idx == index:
                compliance = _clamp(
                    compliance + 0.08 + max(0.0, float(action.magnitude)) * 0.02
                )
                hoard = _clamp(hoard - 0.03)
            if action.kind == "repair":
                compliance = _clamp(compliance + 0.03)
                stress = _clamp(stress - 0.04)
            if action.kind == "rotate_steward" and action.target_actor_idx == index:
                compliance = _clamp(compliance + 0.04)
            updated.append(
                ActorState(
                    actor_id=actor.actor_id,
                    region=actor.region,
                    reserve_ratio=round(reserve, 6),
                    extraction_demand=round(
                        _clamp(
                            demand + effects.get("extraction", 0.0) * 0.5, 0.0, 2.0
                        ),
                        6,
                    ),
                    compliance_score=round(compliance, 6),
                    hoarding_ratio=round(hoard, 6),
                    centrality=actor.centrality,
                    stress_heat=round(stress, 6),
                )
            )
        actors = updated

        if "kula_redistribution" in state.active_mechanisms and actors:
            richest = max(range(len(actors)), key=lambda i: actors[i].reserve_ratio)
            poorest = min(range(len(actors)), key=lambda i: actors[i].reserve_ratio)
            if richest != poorest:
                transfer = 0.02
                candidates = list(actors)
                candidates[richest] = _replace_reserve(
                    candidates[richest], candidates[richest].reserve_ratio - transfer
                )
                candidates[poorest] = _replace_reserve(
                    candidates[poorest], candidates[poorest].reserve_ratio + transfer
                )
                actors = candidates

        links = self._build_links(actors, commons)
        total_weight = sum(link.weight for link in links) or 1.0
        inflow = [0.0] * len(actors)
        for link in links:
            inflow[link.dst_idx] += link.weight / total_weight
        centrality_cap = (
            0.35 if "bridge_diversity_audit" in state.active_mechanisms else 1.0
        )
        actors = [
            _replace_centrality(actor, min(centrality_cap, max(0.0, inflow[i])))
            for i, actor in enumerate(actors)
        ]
        return ConfederacyState(
            epoch=epoch,
            actors=tuple(actors),
            commons=tuple(commons),
            links=links,
            active_mechanisms=state.active_mechanisms,
            disabled_mechanisms=state.disabled_mechanisms,
        )

    @staticmethod
    def _commons_for(region: str, commons: list[CommonsState]) -> int:
        for index, commons_state in enumerate(commons):
            if commons_state.region == region:
                return index
        return 0


def _replace_reserve(actor: ActorState, reserve: float) -> ActorState:
    return ActorState(
        actor_id=actor.actor_id,
        region=actor.region,
        reserve_ratio=round(_clamp(reserve), 6),
        extraction_demand=actor.extraction_demand,
        compliance_score=actor.compliance_score,
        hoarding_ratio=actor.hoarding_ratio,
        centrality=actor.centrality,
        stress_heat=actor.stress_heat,
    )


def _replace_centrality(actor: ActorState, centrality: float) -> ActorState:
    return ActorState(
        actor_id=actor.actor_id,
        region=actor.region,
        reserve_ratio=actor.reserve_ratio,
        extraction_demand=actor.extraction_demand,
        compliance_score=actor.compliance_score,
        hoarding_ratio=actor.hoarding_ratio,
        centrality=round(_clamp(centrality), 6),
        stress_heat=actor.stress_heat,
    )


__all__ = [
    "ACTION_KINDS",
    "REGIONS",
    "ActorState",
    "CommonsState",
    "ConfederacyAction",
    "ConfederacySimulator",
    "ConfederacyState",
    "FlowLink",
]
