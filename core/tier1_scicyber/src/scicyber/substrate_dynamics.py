"""Tier 1 slow-variable carrying capacity, DT-CBF floor, and hysteresis taboo barriers (pure stdlib).

Formalizes ecological homeostatic regulation:
  S_{t+1} = S_t + r * shock * S_t * (1 - S_t / K) - E_t - attrition
with three strictly ordered stock fractions:
  - tipping_point_frac  (0.15 K): irreversible collapse cliff
  - cbf_floor_frac      (0.22 K): catastrophic DT-CBF safety floor limiting extraction admission
  - taboo_lock_frac     (0.38 K) -> taboo_release_frac (0.62 K): mid-level hysteresis fallow
    institution (locks extraction to 0.0 below 0.38 K and refuses to unlock until the
    stock recovers to >= 0.62 K)
"""

from __future__ import annotations

from dataclasses import dataclass

from glyphlang.causal import ActorId
from scicyber.dt_cbf import project_dt_cbf


@dataclass(frozen=True, slots=True)
class SubstrateConfig:
    """Ecological / commons stock dynamics and adaptive taboo thresholds."""

    stock_id: ActorId
    carrying_capacity_k: float = 1000.0
    growth_rate_r: float = 0.22
    tipping_point_frac: float = 0.15
    cbf_floor_frac: float = 0.22
    taboo_lock_frac: float = 0.38
    taboo_release_frac: float = 0.62
    max_extraction_frac: float = 0.18
    cbf_gamma: float = 0.40

    def __post_init__(self) -> None:
        if self.carrying_capacity_k <= 0.0:
            raise ValueError("carrying_capacity_k must be positive")
        if not (
            0.0
            < self.tipping_point_frac
            < self.cbf_floor_frac
            < self.taboo_lock_frac
            < self.taboo_release_frac
            <= 1.0
        ):
            raise ValueError(
                "fractions must satisfy 0 < tipping_point < cbf_floor < taboo_lock < taboo_release <= 1"
            )


@dataclass(frozen=True, slots=True)
class SubstrateState:
    """Immutable state of a non-human commons stock (watershed, forest, battery)."""

    stock_id: ActorId
    level: float
    taboo_active: bool = False
    extinct: bool = False
    epochs_in_taboo: int = 0

    def ratio(self, config: SubstrateConfig) -> float:
        return round(self.level / config.carrying_capacity_k, 9)


@dataclass(frozen=True, slots=True)
class SubstrateStepResult:
    next_state: SubstrateState
    admitted_extraction: float
    rupture_triggered: bool
    reason: str


def step_substrate(
    state: SubstrateState,
    config: SubstrateConfig,
    *,
    proposed_extraction: float,
    shock_multiplier: float = 1.0,
    enforce_taboo: bool = True,
    enforce_barrier: bool = True,
    attrition_loss: float = 0.0,
) -> SubstrateStepResult:
    """Advance slow ecological stock by one epoch under optional hysteresis taboo + DT-CBF floor.

    enforce_barrier=True keeps the catastrophic DT-CBF extraction floor at
    cbf_floor_frac * K. enforce_taboo=True keeps the mid-level hysteresis fallow
    institution (locks extraction to 0.0 below taboo_lock_frac * K and releases
    only once the stock recovers to >= taboo_release_frac * K). When
    enforce_taboo=False the taboo state machine does not run at all
    (taboo_active stays False) so unregulated and ablation worlds cannot be
    silently protected through regime signals. attrition_loss is exogenous
    drought die-off applied after extraction and before growth.
    """
    k = config.carrying_capacity_k
    tipping_level = config.tipping_point_frac * k
    cbf_floor_level = config.cbf_floor_frac * k
    lock_level = config.taboo_lock_frac * k
    release_level = config.taboo_release_frac * k

    if state.extinct or state.level <= tipping_level:
        collapsed = SubstrateState(
            stock_id=state.stock_id,
            level=0.0,
            taboo_active=enforce_taboo,
            extinct=True,
            epochs_in_taboo=state.epochs_in_taboo + 1,
        )
        return SubstrateStepResult(collapsed, 0.0, True, "substrate_extinct")

    req = max(0.0, float(proposed_extraction))
    attrition = max(0.0, float(attrition_loss))
    rupture_triggered = False

    if enforce_taboo and state.taboo_active:
        admitted_extraction = 0.0
        reason = "taboo_fallow_lock"
    elif enforce_barrier:
        capped_req = min(req, config.max_extraction_frac * state.level)
        dec = project_dt_cbf(
            state=state.level,
            proposed_action=-capped_req,
            lower_bound=cbf_floor_level,
            upper_bound=k,
            gamma=config.cbf_gamma,
        )
        admitted_extraction = max(0.0, -dec.safe_action)
        reason = "admitted" if dec.admitted and capped_req == req else "dt_cbf_extraction_clamped"
    else:
        admitted_extraction = min(req, state.level)
        reason = "unregulated_extraction"

    post_extract = max(0.0, state.level - admitted_extraction - attrition)
    growth = (
        config.growth_rate_r
        * max(0.0, shock_multiplier)
        * post_extract
        * (1.0 - post_extract / k)
    )
    next_level = min(k, max(0.0, post_extract + growth))

    if next_level <= tipping_level:
        collapsed = SubstrateState(
            stock_id=state.stock_id,
            level=0.0,
            taboo_active=enforce_taboo,
            extinct=True,
            epochs_in_taboo=state.epochs_in_taboo + 1,
        )
        return SubstrateStepResult(collapsed, round(admitted_extraction, 9), True, "crossed_tipping_point")

    if enforce_taboo:
        if state.taboo_active:
            next_taboo = next_level < release_level
        else:
            next_taboo = next_level < lock_level
            if next_taboo:
                rupture_triggered = True
    else:
        next_taboo = False

    next_state = SubstrateState(
        stock_id=state.stock_id,
        level=round(next_level, 9),
        taboo_active=next_taboo,
        extinct=False,
        epochs_in_taboo=(state.epochs_in_taboo + 1) if next_taboo else 0,
    )
    return SubstrateStepResult(next_state, round(admitted_extraction, 9), rupture_triggered, reason)
