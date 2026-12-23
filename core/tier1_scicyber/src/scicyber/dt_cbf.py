"""Tier 1 scalar and multi-constraint Discrete-Time Control Barrier Functions (DT-CBF)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True, slots=True)
class BarrierDecision:
    """Result of evaluating a scalar state/action pair against a DT-CBF bound."""

    admitted: bool
    safe_action: float
    barrier_now: float
    barrier_next: float
    margin: float
    reason: str


@dataclass(frozen=True, slots=True)
class ConstraintSpec:
    """Named scalar barrier coordinate for simultaneous multi-constraint filtering."""

    name: str
    state: float
    proposed_action: float
    lower_bound: float
    upper_bound: float
    gamma: float = 0.5


@dataclass(frozen=True, slots=True)
class VectorBarrierDecision:
    """Joint fail-closed verdict over multiple coupled barrier constraints."""

    admitted: bool
    safe_actions: tuple[tuple[str, float], ...]
    violated_constraints: tuple[str, ...]
    min_margin: float
    reason: str


def project_dt_cbf(
    *,
    state: float,
    proposed_action: float,
    lower_bound: float,
    upper_bound: float,
    gamma: float = 0.5,
) -> BarrierDecision:
    """Enforce forward invariance B(x_next) >= (1 - gamma) * B(x) on a scalar interval."""
    if not (0.0 < gamma <= 1.0):
        raise ValueError("gamma must lie in (0, 1]")
    if lower_bound >= upper_bound:
        raise ValueError("lower_bound must be strictly less than upper_bound")

    b_low_now = state - lower_bound
    b_high_now = upper_bound - state
    barrier_now = min(b_low_now, b_high_now)

    min_next = lower_bound + max(0.0, (1.0 - gamma) * b_low_now)
    max_next = upper_bound - max(0.0, (1.0 - gamma) * b_high_now)

    raw_next = state + proposed_action
    clamped_next = min(max(raw_next, min_next), max_next)
    safe_action = clamped_next - state

    b_next = min(clamped_next - lower_bound, upper_bound - clamped_next)
    margin = b_next - (1.0 - gamma) * barrier_now
    admitted = abs(safe_action - proposed_action) <= 1e-12

    return BarrierDecision(
        admitted=admitted,
        safe_action=round(safe_action, 9),
        barrier_now=round(barrier_now, 9),
        barrier_next=round(b_next, 9),
        margin=round(margin, 9),
        reason="admitted" if admitted else "dt_cbf_projected",
    )


def project_dt_cbf_vector(
    constraints: Sequence[ConstraintSpec],
    *,
    coupled_scale: bool = True,
) -> VectorBarrierDecision:
    """Filter multiple simultaneous DT-CBF constraints fail-closed.

    When coupled_scale=True (e.g., atomic multi-party transfer or coupled reserve
    ratio), all proposed actions are scaled down uniformly by the tightest barrier
    scale s in [0, 1] so conservation laws hold identically after projection.
    """
    if not constraints:
        return VectorBarrierDecision(
            admitted=True,
            safe_actions=(),
            violated_constraints=(),
            min_margin=0.0,
            reason="empty_constraints",
        )

    per_item: list[tuple[ConstraintSpec, BarrierDecision]] = []
    violated: list[str] = []
    min_scale = 1.0

    for spec in constraints:
        dec = project_dt_cbf(
            state=spec.state,
            proposed_action=spec.proposed_action,
            lower_bound=spec.lower_bound,
            upper_bound=spec.upper_bound,
            gamma=spec.gamma,
        )
        per_item.append((spec, dec))
        if not dec.admitted:
            violated.append(spec.name)
            if abs(spec.proposed_action) > 1e-12:
                ratio = dec.safe_action / spec.proposed_action
                min_scale = min(min_scale, max(0.0, min(1.0, ratio)))
            else:
                min_scale = 0.0

    if not violated:
        actions = tuple((spec.name, round(spec.proposed_action, 9)) for spec, _ in per_item)
        min_margin = min(dec.margin for _, dec in per_item)
        return VectorBarrierDecision(
            admitted=True,
            safe_actions=actions,
            violated_constraints=(),
            min_margin=round(min_margin, 9),
            reason="admitted",
        )

    if coupled_scale:
        safe_actions = tuple(
            (spec.name, round(spec.proposed_action * min_scale, 9))
            for spec, _ in per_item
        )
    else:
        safe_actions = tuple((spec.name, dec.safe_action) for spec, dec in per_item)

    min_margin = min(dec.margin for _, dec in per_item)
    return VectorBarrierDecision(
        admitted=False,
        safe_actions=safe_actions,
        violated_constraints=tuple(sorted(violated)),
        min_margin=round(min_margin, 9),
        reason="dt_cbf_vector_projected",
    )
