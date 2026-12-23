"""Tier 1 closed-loop steering vector controller for feedforward LLMs (e.g. Qwen4)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SteeringAxis:
    name: str
    layer_start: int
    layer_end: int
    alpha_min: float
    alpha_max: float


@dataclass(frozen=True, slots=True)
class SteeringCommand:
    scales: tuple[tuple[str, float], ...]
    layer_start: int
    layer_end: int
    reason: str


def compute_steering_command(
    *,
    ftle: float,
    kula_ratio: float,
    parse_failure_rate: float,
    axis: SteeringAxis,
    ftle_low: float = 0.45,
    ftle_high: float = 0.65,
    kula_threshold: float = 0.25,
) -> SteeringCommand:
    """Compute bounded steering scale alpha from Tier 1 dynamical telemetry."""
    if parse_failure_rate >= 0.20 or ftle > ftle_high:
        alpha = max(axis.alpha_min, 0.15)
        reason = "coherence_barrier_clamp"
    elif ftle < ftle_low or kula_ratio < kula_threshold:
        deficit = max(ftle_low - ftle, kula_threshold - kula_ratio, 0.0)
        alpha = min(axis.alpha_max, 0.40 + 2.0 * deficit)
        reason = "novelty_injection_ramp"
    else:
        alpha = 0.35
        reason = "nominal_band"

    return SteeringCommand(
        scales=((axis.name, round(alpha, 4)),),
        layer_start=axis.layer_start,
        layer_end=axis.layer_end,
        reason=reason,
    )
