"""Tier 1 pure-stdlib Kuramoto coupled oscillator dynamics."""

from __future__ import annotations

import math
from typing import Sequence

TWO_PI = 2.0 * math.pi


def kuramoto_order_parameter(phases: Sequence[float]) -> float:
    """Return phase coherence r in [0, 1] (0 = incoherent, 1 = phase-locked)."""
    n = len(phases)
    if n == 0:
        return 0.0
    re = sum(math.cos(theta) for theta in phases) / n
    im = sum(math.sin(theta) for theta in phases) / n
    return math.hypot(re, im)


def step_kuramoto(
    phases: Sequence[float],
    natural_freqs: Sequence[float],
    coupling_k: float,
    dt: float,
    weights: Sequence[Sequence[float]] | None = None,
) -> tuple[float, ...]:
    """Advance coupled phase oscillators by dt with optional directed adjacency weights."""
    n = len(phases)
    if len(natural_freqs) != n:
        raise ValueError("phases and natural_freqs must have equal length")
    if n == 0:
        return ()

    next_phases: list[float] = []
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
        theta_next = (phases[i] + dt * (natural_freqs[i] + coupling_k * interaction)) % TWO_PI
        next_phases.append(round(theta_next, 12))
    return tuple(next_phases)
