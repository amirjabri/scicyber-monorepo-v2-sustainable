"""Rate-based discrete-time control-barrier projection (Tier 1, pure stdlib).

A barrier is a linear half-space on the control ``u``.  The rate-based
discrete-time CBF condition used by the kernel is::

    h_val + dt * (grad_u . u + drift_c) >= (1 - gamma * dt) * h_val

which is equivalent (for ``dt > 0``) to::

    grad_u . u + drift_c + gamma * h_val >= 0,   0 < gamma * dt <= 1.

The exporter is deliberately honest about failure: if coupled half-spaces are
infeasible, or a violating barrier has a zero normal, the caller receives the
safe fallback ``u_safe`` with ``intervened=True`` rather than a fabricated
point.  No wall clock, randomness or third-party arithmetic is used here.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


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


@dataclass(frozen=True)
class BarrierConstraint:
    """One linear DT-CBF inequality ``grad_u . u + drift_c + gamma*h_val >= 0``."""

    grad_u: tuple[float, ...]
    drift_c: float
    h_val: float
    gamma: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "grad_u", _vector("grad_u", self.grad_u))
        object.__setattr__(self, "drift_c", _finite("drift_c", self.drift_c))
        object.__setattr__(self, "h_val", _finite("h_val", self.h_val))
        gamma = _finite("gamma", self.gamma)
        if gamma <= 0.0:
            raise ValueError(f"gamma must be positive, got {gamma!r}")
        object.__setattr__(self, "gamma", gamma)


def _slack(barrier: BarrierConstraint, u: Sequence[float]) -> float:
    return (
        sum(g * value for g, value in zip(barrier.grad_u, u))
        + barrier.drift_c
        + barrier.gamma * barrier.h_val
    )


def _min_slack(barriers: Sequence[BarrierConstraint], u: Sequence[float]) -> float:
    if not barriers:
        return float("inf")
    return min(_slack(barrier, u) for barrier in barriers)


def _fail_closed(
    u_safe: tuple[float, ...], barriers: Sequence[BarrierConstraint]
) -> tuple[tuple[float, ...], bool, float]:
    return (u_safe, True, _min_slack(barriers, u_safe))


def project_dt_cbf(
    u_nom: Sequence[float],
    barriers: Sequence[BarrierConstraint],
    dt: float,
    u_safe: Sequence[float],
    max_iters: int = 32,
    tol: float = 1e-9,
    eps: float = 1e-12,
) -> tuple[tuple[float, ...], bool, float]:
    """Project ``u_nom`` onto the intersection of rate-based DT-CBF half-spaces.

    Returns ``(u_star, intervened, min_slack)``.  A fail-closed result is
    ``(tuple(u_safe), True, min_slack_at_u_safe)``.  An empty barrier sequence
    is a no-op with ``min_slack == inf``.
    """
    nominal = _vector("u_nom", u_nom)
    safe = _vector("u_safe", u_safe)
    if len(safe) != len(nominal):
        raise ValueError("u_safe and u_nom must have the same dimension")
    dt_value = _finite("dt", dt)
    if dt_value <= 0.0:
        raise ValueError(f"dt must be positive, got {dt_value!r}")
    if not isinstance(max_iters, int) or isinstance(max_iters, bool) or max_iters < 1:
        raise ValueError(f"max_iters must be an integer >= 1, got {max_iters!r}")
    tol_value = _finite("tol", tol)
    if tol_value < 0.0:
        raise ValueError(f"tol must be non-negative, got {tol_value!r}")
    eps_value = _finite("eps", eps)
    if eps_value <= 0.0:
        raise ValueError(f"eps must be positive, got {eps_value!r}")

    constraint_list = list(barriers)
    if not constraint_list:
        return (nominal, False, float("inf"))

    for barrier in constraint_list:
        if len(barrier.grad_u) != len(nominal):
            raise ValueError(
                "barrier grad_u dimension does not match u_nom "
                f"({len(barrier.grad_u)} != {len(nominal)})"
            )
        product = barrier.gamma * dt_value
        if not (0.0 < product <= 1.0):
            raise ValueError(
                "gamma * dt must satisfy 0 < gamma * dt <= 1, "
                f"got gamma={barrier.gamma!r}, dt={dt_value!r}, product={product!r}"
            )

    nominal_slacks = [_slack(barrier, nominal) for barrier in constraint_list]
    if all(slack >= 0.0 for slack in nominal_slacks):
        return (nominal, False, min(nominal_slacks))

    dimension = len(nominal)
    norm_sqs = [sum(g * g for g in barrier.grad_u) for barrier in constraint_list]
    for barrier, slack, norm_sq in zip(constraint_list, nominal_slacks, norm_sqs):
        if slack < 0.0 and math.sqrt(norm_sq) <= eps_value:
            return _fail_closed(safe, constraint_list)

    # Exact closed-form Euclidean projection for a single active barrier.
    if len(constraint_list) == 1:
        barrier = constraint_list[0]
        slack = nominal_slacks[0]
        norm_sq = norm_sqs[0]
        projected = tuple(
            nominal[j] - (slack / norm_sq) * barrier.grad_u[j]
            for j in range(dimension)
        )
        residual = _slack(barrier, projected)
        if residual < -tol_value:
            return _fail_closed(safe, constraint_list)
        return (projected, True, residual)

    # True Dykstra alternating projections with per-barrier increment vectors.
    x = list(nominal)
    increments: list[list[float]] = [[0.0] * dimension for _ in constraint_list]
    for _ in range(max_iters):
        previous = list(x)
        for index, barrier in enumerate(constraint_list):
            y = [x[j] + increments[index][j] for j in range(dimension)]
            norm_sq = norm_sqs[index]
            if math.sqrt(norm_sq) <= eps_value:
                if _slack(barrier, y) < -tol_value:
                    return _fail_closed(safe, constraint_list)
                x = y
                increments[index] = [0.0] * dimension
                continue
            slack = _slack(barrier, y)
            if slack < 0.0:
                factor = -slack / norm_sq
                x_new = [y[j] + factor * barrier.grad_u[j] for j in range(dimension)]
            else:
                x_new = y
            increments[index] = [y[j] - x_new[j] for j in range(dimension)]
            x = x_new
        violations = [_slack(barrier, x) for barrier in constraint_list]
        max_violation = max(max(0.0, -value) for value in violations)
        movement = max(abs(x[j] - previous[j]) for j in range(dimension))
        if max_violation <= tol_value and movement <= tol_value:
            break

    min_slack = _min_slack(constraint_list, x)
    if -min_slack > tol_value:
        return _fail_closed(safe, constraint_list)
    return (tuple(x), True, min_slack)

