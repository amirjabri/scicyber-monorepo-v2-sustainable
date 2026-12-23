"""Frustrated oscillators, spectral interleaving and prosodic echo (Tier 1).

The functions are pure and deterministic.  Seat 0 is an exogenous bath: its
phase is supplied by the caller and its derivative is always zero, so agent
coupling never drives the bath.  Anti-phase lags are per directed edge.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def _finite(name: str, value: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _vector(name: str, values: Sequence[float]) -> tuple[float, ...]:
    items = tuple(
        _finite(f"{name}[{index}]", value) for index, value in enumerate(values)
    )
    if not items:
        raise ValueError(f"{name} must not be empty")
    return items


def _square_matrix(
    name: str, rows: Sequence[Sequence[float]], size: int
) -> list[list[float]]:
    matrix = [
        [_finite(f"{name}[{i}][{j}]", value) for j, value in enumerate(row)]
        for i, row in enumerate(rows)
    ]
    if len(matrix) != size or any(len(row) != size for row in matrix):
        raise ValueError(f"{name} must be a square matrix of size {size}")
    return matrix


def frustrated_phase_derivative(
    theta: Sequence[float],
    omega: Sequence[float],
    coupling: Sequence[Sequence[float]],
    alpha: Sequence[Sequence[float]],
    *,
    bath_coupling: Sequence[float] | None = None,
    bath_phase: float | None = None,
    u_arc: float = 1.0,
    u_tr: float = 1.0,
) -> tuple[float, ...]:
    """Kuramoto-Sakaguchi derivative with an unpoliced Seat-0 bath.

    For ``i >= 1``::

        dtheta_i/dt = omega_i
            + u_tr * sum_{j >= 1, j != i} K_ij sin(theta_j - theta_i - alpha_ij)
            + u_arc * bath_coupling_i * sin(phi_0 - theta_i - alpha_i0)

    Seat 0 is the exogenous bath (``dtheta_0/dt = 0``); ``bath_phase`` defaults
    to ``theta[0]``.  ``alpha`` is the per-directed-edge anti-phase lag matrix.
    """
    phases = _vector("theta", theta)
    frequencies = _vector("omega", omega)
    size = len(phases)
    if len(frequencies) != size:
        raise ValueError("theta and omega must have the same length")
    k_matrix = _square_matrix("coupling", coupling, size)
    alpha_matrix = _square_matrix("alpha", alpha, size)
    arc = _finite("u_arc", u_arc)
    transfer = _finite("u_tr", u_tr)
    if bath_coupling is None:
        bath_gain = [0.0] * size
    else:
        bath_gain = list(_vector("bath_coupling", bath_coupling))
        if len(bath_gain) != size:
            raise ValueError("bath_coupling must have the same length as theta")
    if bath_phase is None:
        phase_zero = phases[0]
    else:
        phase_zero = _finite("bath_phase", bath_phase)

    derivative = [0.0] * size
    for i in range(1, size):
        internal = sum(
            k_matrix[i][j]
            * math.sin(phases[j] - phases[i] - alpha_matrix[i][j])
            for j in range(1, size)
            if j != i
        )
        bath = bath_gain[i] * math.sin(
            phase_zero - phases[i] - alpha_matrix[i][0]
        )
        derivative[i] = frequencies[i] + transfer * internal + arc * bath
    return tuple(derivative)


def spectral_interleaving(
    s_agent: Sequence[float], s_env: Sequence[float], eps: float = 1e-12
) -> float:
    """Return ``1 - <s_agent, s_env> / (||s_agent|| ||s_env|| + eps)``."""
    agent = _vector("s_agent", s_agent)
    environment = _vector("s_env", s_env)
    if len(agent) != len(environment):
        raise ValueError("s_agent and s_env must have the same length")
    floor = _finite("eps", eps)
    if floor <= 0.0:
        raise ValueError(f"eps must be positive, got {floor!r}")
    dot = sum(a * b for a, b in zip(agent, environment))
    norms = math.sqrt(sum(a * a for a in agent)) * math.sqrt(
        sum(b * b for b in environment)
    )
    return 1.0 - dot / (norms + floor)


def phase_complementarity(
    phases_a: Sequence[int],
    phases_b: Sequence[int],
    *,
    width: int = 16,
    collision_penalty: float = 1.0,
    alternation_reward: float = 1.0,
    max_gap: int = 4,
) -> float:
    """Reward hocketing alternation across gaps, penalise zero-lag collisions.

    Phases are folded into ``0..width-1``.  Every pair at the same phase counts
    as a zero-lag collision; every pair separated by a cyclic gap in
    ``1..max_gap`` counts as alternation.  The score is normalised by the
    number of input phases (``0.0`` for empty input).
    """
    if not isinstance(width, int) or isinstance(width, bool) or width < 2:
        raise ValueError("width must be an integer >= 2")
    if not isinstance(max_gap, int) or isinstance(max_gap, bool) or max_gap < 1:
        raise ValueError("max_gap must be an integer >= 1")
    if max_gap > width - 1:
        raise ValueError("max_gap must be smaller than width")
    penalty = _finite("collision_penalty", collision_penalty)
    reward = _finite("alternation_reward", alternation_reward)
    if penalty < 0.0 or reward < 0.0:
        raise ValueError("penalties and rewards must be non-negative")
    left = _counts(phases_a, width)
    right = _counts(phases_b, width)
    total = sum(left) + sum(right)
    if total == 0:
        return 0.0
    collisions = sum(left[p] * right[p] for p in range(width))
    alternating = sum(
        left[p] * right[(p + gap) % width]
        for p in range(width)
        for gap in range(1, max_gap + 1)
    )
    return (reward * alternating - penalty * collisions) / total


def _counts(phases: Sequence[int], width: int) -> list[int]:
    counts = [0] * width
    for phase in phases:
        if isinstance(phase, bool) or not isinstance(phase, int):
            raise TypeError(f"phase must be an integer, got {phase!r}")
        counts[phase % width] += 1
    return counts


def prosodic_echo_similarity(
    previous_curve: Sequence[float],
    current_curve: Sequence[float],
    lag_steps: int = 0,
    eps: float = 1e-12,
) -> float:
    """Cosine similarity of ``previous_curve`` against a delayed current contour.

    ``current_curve`` is compared with ``previous_curve`` at offset
    ``lag_steps``: ``previous[:m]`` vs ``current[lag:lag+m]``.  A contour that
    is an exact delayed copy therefore peaks at the matching lag.  If there is
    no overlap the similarity is ``0.0``; a zero norm returns ``0.0``.
    """
    previous = _vector("previous_curve", previous_curve)
    current = _vector("current_curve", current_curve)
    if not isinstance(lag_steps, int) or isinstance(lag_steps, bool) or lag_steps < 0:
        raise ValueError("lag_steps must be a non-negative integer")
    floor = _finite("eps", eps)
    if floor <= 0.0:
        raise ValueError(f"eps must be positive, got {floor!r}")
    if lag_steps >= len(current):
        return 0.0
    length = min(len(previous), len(current) - lag_steps)
    if length <= 0:
        return 0.0
    left = previous[:length]
    right = current[lag_steps:lag_steps + length]
    norm_left = math.sqrt(sum(value * value for value in left))
    norm_right = math.sqrt(sum(value * value for value in right))
    if norm_left <= floor or norm_right <= floor:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    return dot / (norm_left * norm_right + floor)


__all__ = [
    "frustrated_phase_derivative",
    "phase_complementarity",
    "prosodic_echo_similarity",
    "spectral_interleaving",
]

