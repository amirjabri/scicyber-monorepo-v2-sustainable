"""Tier 1 pure-stdlib geodesic RK4 integration on S^n and Benettin FTLE estimator."""

from __future__ import annotations

import math
from typing import Callable, Sequence

VectorField = Callable[[tuple[float, ...]], tuple[float, ...]]


def normalize_sphere(vec: Sequence[float], eps: float = 1e-12) -> tuple[float, ...]:
    """Project vector onto the unit hypersphere S^(n-1)."""
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= eps:
        raise ValueError("cannot normalize zero-length vector onto sphere")
    return tuple(v / norm for v in vec)


def _tangent_project(x: tuple[float, ...], v: tuple[float, ...]) -> tuple[float, ...]:
    dot = sum(xi * vi for xi, vi in zip(x, v))
    return tuple(vi - dot * xi for xi, vi in zip(x, v))


def _add_scaled(x: tuple[float, ...], v: tuple[float, ...], scale: float) -> tuple[float, ...]:
    return tuple(xi + scale * vi for xi, vi in zip(x, v))


def step_rk4_sphere(
    state: Sequence[float],
    field: VectorField,
    dt: float,
) -> tuple[float, ...]:
    """One RK4 integration step projected onto the tangent bundle and re-normalized onto S^(n-1)."""
    x0 = normalize_sphere(state)
    k1 = _tangent_project(x0, field(x0))
    x1 = normalize_sphere(_add_scaled(x0, k1, 0.5 * dt))
    k2 = _tangent_project(x1, field(x1))
    x2 = normalize_sphere(_add_scaled(x0, k2, 0.5 * dt))
    k3 = _tangent_project(x2, field(x2))
    x3 = normalize_sphere(_add_scaled(x0, k3, dt))
    k4 = _tangent_project(x3, field(x3))

    combined = tuple(
        x0[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
        for i in range(len(x0))
    )
    return normalize_sphere(combined)


def benettin_ftle(
    initial_state: Sequence[float],
    field: VectorField,
    *,
    dt: float,
    steps: int,
    perturbation: float = 1e-6,
) -> float:
    """Estimate Finite-Time Lyapunov Exponent on S^(n-1) via Benettin renormalization."""
    if steps <= 0 or dt <= 0.0:
        raise ValueError("steps and dt must be positive")
    x = normalize_sphere(initial_state)
    n = len(x)
    basis = [0.0] * n
    min_idx = min(range(n), key=lambda i: abs(x[i]))
    basis[min_idx] = 1.0
    tan = _tangent_project(x, tuple(basis))
    tan_unit = normalize_sphere(tan)
    y = normalize_sphere(_add_scaled(x, tan_unit, perturbation))

    log_sum = 0.0
    for _ in range(steps):
        x_next = step_rk4_sphere(x, field, dt)
        y_next = step_rk4_sphere(y, field, dt)
        diff = tuple(y_next[i] - x_next[i] for i in range(n))
        dist = math.sqrt(sum(d * d for d in diff))
        if dist <= 1e-15:
            dist = 1e-15
            dir_vec = tan_unit
        else:
            dir_vec = tuple(d / dist for d in diff)
        log_sum += math.log(dist / perturbation)
        x = x_next
        y = normalize_sphere(_add_scaled(x, _tangent_project(x, dir_vec), perturbation))

    return log_sum / (steps * dt)
