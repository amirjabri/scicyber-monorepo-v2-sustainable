"""Tier 1 heterogeneous per-actor steering swarm via conformist-contrarian Kuramoto coupling."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from glyphlang.causal import ActorId
from glyphlang.loop_contracts import (
    ActorReasoningProfile,
    LatentLoopTelemetry,
    MultiAxisSteeringSchedule,
)
from scicyber.dt_cbf import project_dt_cbf
from scicyber.oscillators import TWO_PI, kuramoto_order_parameter
from scicyber.ouro_ctrl import loop_contraction_log_ratio


def step_signed_kuramoto(
    phases: Sequence[float],
    natural_freqs: Sequence[float],
    couplings_k: Sequence[float],
    dt: float,
    weights: Sequence[Sequence[float]] | None = None,
) -> tuple[float, ...]:
    """Hong-Strogatz conformist (K_i > 0) / contrarian (K_i < 0) coupled oscillator step."""
    n = len(phases)
    if len(natural_freqs) != n or len(couplings_k) != n:
        raise ValueError("phases, natural_freqs, and couplings_k must have equal length")
    if n == 0:
        return ()

    out: list[float] = []
    for i in range(n):
        interaction = 0.0
        if weights is None:
            for j in range(n):
                if i != j:
                    interaction += math.sin(phases[j] - phases[i])
            interaction /= max(n, 1)
        else:
            row = weights[i]
            row_sum = sum(max(0.0, float(row[j])) for j in range(n) if j != i)
            if row_sum > 1e-12:
                for j in range(n):
                    if i != j:
                        w_ij = max(0.0, float(row[j]))
                        interaction += (w_ij / row_sum) * math.sin(phases[j] - phases[i])
        theta = (phases[i] + dt * (natural_freqs[i] + couplings_k[i] * interaction)) % TWO_PI
        out.append(round(theta, 12))
    return tuple(out)


def compute_swarm_schedules(
    *,
    ordered_actors: Sequence[ActorId],
    profiles: Mapping[ActorId, ActorReasoningProfile],
    phases: Sequence[float],
    ftle: float,
    kula_ratio: float,
    parse_failure_rate: float,
    telemetry_by_actor: Mapping[ActorId, LatentLoopTelemetry] | None = None,
    contrarian_gain: float = 1.0,
    coherer_gain: float = 1.0,
) -> tuple[float, tuple[tuple[ActorId, MultiAxisSteeringSchedule], ...]]:
    """Compute per-actor multi-axis Ouro steering schedules from swarm Kuramoto order + FTLE.

    Invariant: Loops 3 and 4 are ALWAYS strictly 0.0 for every actor.
    """
    order_r = kuramoto_order_parameter(phases)
    tele_map = telemetry_by_actor or {}

    over_synced = order_r > 0.80 or ftle < 0.45 or kula_ratio < 0.25
    fragmented = order_r < 0.30 or ftle > 0.65 or parse_failure_rate >= 0.20

    schedules: list[tuple[ActorId, MultiAxisSteeringSchedule]] = []
    for aid in ordered_actors:
        prof = profiles[aid]
        is_contrarian = prof.coupling_k < 0.0
        actor_tele = tele_map.get(aid)
        actor_unstable = (
            actor_tele is not None
            and loop_contraction_log_ratio(actor_tele.mean_loop_deltas) >= 0.0
        )

        regime_mult = contrarian_gain if is_contrarian else coherer_gain
        raw_a1 = prof.base_alpha_l1 * regime_mult
        raw_a2 = prof.base_alpha_l2 * regime_mult
        min_loops = prof.min_loops

        if actor_unstable or (fragmented and is_contrarian):
            dec = project_dt_cbf(
                state=raw_a1,
                proposed_action=-raw_a1,
                lower_bound=0.0,
                upper_bound=1.20,
                gamma=0.75,
            )
            a1 = round(min(0.15, max(0.0, raw_a1 + dec.safe_action)), 4)
            a2 = 0.0
            min_loops = max(2, min(prof.max_loops, min_loops))
        elif over_synced and is_contrarian:
            deficit = max(order_r - 0.80, 0.45 - ftle, 0.25 - kula_ratio, 0.0)
            a1 = round(min(1.15, raw_a1 + 1.5 * deficit), 4)
            a2 = round(min(0.85, raw_a2 + 1.0 * deficit), 4)
            min_loops = prof.max_loops
        elif fragmented and not is_contrarian:
            a1 = round(min(0.95, raw_a1 * 1.15), 4)
            a2 = round(min(0.60, raw_a2 * 1.10), 4)
        else:
            a1 = round(min(1.10, max(0.0, raw_a1)), 4)
            a2 = round(min(0.80, max(0.0, raw_a2)), 4)

        schedules.append(
            (
                aid,
                MultiAxisSteeringSchedule(
                    actor_id=aid,
                    profile_id=prof.profile_id,
                    axis_weights=prof.axis_weights,
                    loop_alphas=(a1, a2, 0.0, 0.0),
                    min_loops=min_loops,
                    max_loops=prof.max_loops,
                    layer_start=prof.layer_start,
                    layer_end=prof.layer_end,
                ),
            )
        )

    return round(order_r, 9), tuple(schedules)
