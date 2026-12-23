"""Tier 1 closed-loop per-loop steering scheduler for looped LLMs (Ouro)."""

from __future__ import annotations

import math

from glyphlang.loop_contracts import LatentLoopTelemetry, RecurrentSteeringSchedule


def loop_contraction_log_ratio(deltas: tuple[float, ...], eps: float = 1e-9) -> float:
    """Negative = contracting/stable latent trajectory; non-negative = expanding/unstable."""
    if len(deltas) < 2:
        return 0.0
    return math.log((deltas[-1] + eps) / (deltas[0] + eps))


def compute_ouro_schedule(
    *,
    ftle: float,
    kula_ratio: float,
    parse_failure_rate: float,
    last_telemetry: LatentLoopTelemetry | None,
    axis_name: str = "analogical_iso",
    layer_start: int = 8,
    layer_end: int = 20,
    kv_limit_tokens: int = 3072,
) -> tuple[RecurrentSteeringSchedule, bool]:
    """Return (RecurrentSteeringSchedule, force_unmaking) under coherence & KV barriers.

    Invariant: Loops 3 and 4 ALWAYS stay unsteered (alpha == 0.0).
    """
    force_unmaking = (
        last_telemetry is not None and last_telemetry.kv_tokens_used >= kv_limit_tokens
    )
    latent_unstable = (
        last_telemetry is not None
        and loop_contraction_log_ratio(last_telemetry.mean_loop_deltas) >= 0.0
    )

    if parse_failure_rate >= 0.20 or ftle > 0.65 or latent_unstable:
        schedule = RecurrentSteeringSchedule(
            axis_name=axis_name,
            loop_alphas=(0.15, 0.0, 0.0, 0.0),
            min_loops=2,
            max_loops=4,
            layer_start=layer_start,
            layer_end=layer_end,
        )
    elif ftle < 0.45 or kula_ratio < 0.25:
        deficit = max(0.45 - ftle, 0.25 - kula_ratio, 0.0)
        a1 = round(min(1.10, 0.55 + 1.8 * deficit), 4)
        a2 = round(min(0.80, 0.35 + 1.2 * deficit), 4)
        schedule = RecurrentSteeringSchedule(
            axis_name=axis_name,
            loop_alphas=(a1, a2, 0.0, 0.0),
            min_loops=4,
            max_loops=4,
            layer_start=layer_start,
            layer_end=layer_end,
        )
    else:
        schedule = RecurrentSteeringSchedule(
            axis_name=axis_name,
            loop_alphas=(0.35, 0.15, 0.0, 0.0),
            min_loops=1,
            max_loops=4,
            layer_start=layer_start,
            layer_end=layer_end,
        )

    return schedule, force_unmaking
