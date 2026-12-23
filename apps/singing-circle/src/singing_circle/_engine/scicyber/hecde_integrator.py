"""HECDE kernel: geodesic sphere transport, coupled RK4 and Benettin FTLE (Tier 1).

Pure standard library; every dynamical step takes an explicit positive ``dt``.
The state separates agent phases on the torus ``T^N`` (``theta``), a directed
coupling matrix (``W``), a predictive manifold state on ``S^(d-1)`` (``z``),
the 3-D Thomas attractor state (``a``) and its unit tangent vector, plus the
homeostatic telemetry fields.  This module owns the single-source Thomas RHS
and analytic Jacobian used for online FTLE estimation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

TWO_PI = 2.0 * math.pi
DEFAULT_XI: tuple[float, float, float] = (0.0, 0.0, 0.0)


def _finite(name: str, value: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else min(value, high)


def _wrap_angle(angle: float) -> float:
    wrapped = _finite("angle", angle) % TWO_PI
    return 0.0 if wrapped == TWO_PI else wrapped


def _triple(name: str, values: Sequence[float]) -> tuple[float, float, float]:
    items = tuple(_finite(f"{name}[{i}]", value) for i, value in enumerate(values))
    if len(items) != 3:
        raise ValueError(f"{name} must have exactly three components")
    return (items[0], items[1], items[2])


def _normalise(name: str, values: Sequence[float], eps: float = 1e-12) -> tuple[float, ...]:
    items = tuple(_finite(f"{name}[{i}]", value) for i, value in enumerate(values))
    if not items:
        raise ValueError(f"{name} must not be empty")
    norm = math.sqrt(sum(value * value for value in items))
    if norm <= eps:
        raise ValueError(f"{name} must have non-zero norm")
    return tuple(value / norm for value in items)


def thomas_rhs(
    a: Sequence[float],
    b_param: float,
    xi: Sequence[float] = DEFAULT_XI,
) -> tuple[float, float, float]:
    """Cyclic Thomas flow ``x' = sin(y) - b x + xi_x`` (and cyclic)."""
    x, y, z = _triple("a", a)
    b = _finite("b_param", b_param)
    forcing = _triple("xi", xi)
    return (
        math.sin(y) - b * x + forcing[0],
        math.sin(z) - b * y + forcing[1],
        math.sin(x) - b * z + forcing[2],
    )


def thomas_jacobian(
    a: Sequence[float], b_param: float
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Analytic Jacobian of :func:`thomas_rhs` with respect to ``a``."""
    x, y, z = _triple("a", a)
    b = _finite("b_param", b_param)
    return (
        (-b, math.cos(y), 0.0),
        (0.0, -b, math.cos(z)),
        (math.cos(x), 0.0, -b),
    )


@dataclass(frozen=True)
class HecdeParams:
    """Explicit Tier-1 constants (documented in GDD/ARCHITECTURE)."""

    dim: int = 12
    n_agents: int = 7
    eps_lambda: float = 0.02
    b_min: float = 0.05
    b_max: float = 0.60
    b_homeostasis_rate: float = 0.8
    ftle_ema: float = 0.05
    entropy_floor: float = 0.5
    g_max: float = 2.0
    stillness_tau: float = 2.0
    surprise_threshold: float = 0.05
    surprise_decay: float = 0.1
    surprise_drive: float = 0.0
    silence_decay: float = 0.5
    theta_coupling: float = 0.1
    theta_lag: float = 0.0
    w_plasticity: float = 0.05
    q_rate: float = 0.1
    q_target: float = 0.5
    z_drive_scale: float = 0.05

    def __post_init__(self) -> None:
        if not isinstance(self.dim, int) or isinstance(self.dim, bool) or self.dim < 2:
            raise ValueError("dim must be an integer >= 2")
        if (
            not isinstance(self.n_agents, int)
            or isinstance(self.n_agents, bool)
            or self.n_agents < 1
        ):
            raise ValueError("n_agents must be an integer >= 1")
        float_fields = (
            "eps_lambda", "b_min", "b_max", "b_homeostasis_rate", "ftle_ema",
            "entropy_floor", "g_max", "stillness_tau", "surprise_threshold",
            "surprise_decay", "surprise_drive", "silence_decay", "theta_coupling",
            "theta_lag", "w_plasticity", "q_rate", "q_target", "z_drive_scale",
        )
        for name in float_fields:
            object.__setattr__(self, name, _finite(name, getattr(self, name)))
        if self.eps_lambda < 0.0:
            raise ValueError("eps_lambda must be non-negative")
        if self.b_min <= 0.0 or self.b_min >= self.b_max:
            raise ValueError("require 0 < b_min < b_max")
        if self.b_homeostasis_rate < 0.0:
            raise ValueError("b_homeostasis_rate must be non-negative")
        if not 0.0 < self.ftle_ema <= 1.0:
            raise ValueError("ftle_ema must be in (0, 1]")
        if not 0.0 <= self.entropy_floor <= 1.0:
            raise ValueError("entropy_floor must be in [0, 1]")
        if self.g_max < 1.0:
            raise ValueError("g_max must be >= 1")
        if self.stillness_tau <= 0.0:
            raise ValueError("stillness_tau must be positive")
        if self.surprise_threshold < 0.0 or self.surprise_decay < 0.0:
            raise ValueError("surprise threshold/decay must be non-negative")
        if self.silence_decay < 0.0:
            raise ValueError("silence_decay must be non-negative")
        if self.w_plasticity < 0.0 or self.q_rate < 0.0:
            raise ValueError("plasticity and q_rate must be non-negative")
        if not 0.0 <= self.q_target <= 1.0:
            raise ValueError("q_target must be in [0, 1]")


@dataclass(frozen=True)
class HecdeState:
    """Validated HECDE state: torus phases, directed W, sphere z, Thomas a/tangent."""

    theta: tuple[float, ...]
    W: tuple[tuple[float, ...], ...]
    z: tuple[float, ...]
    a: tuple[float, float, float]
    tangent: tuple[float, float, float]
    q: float = 0.5
    b_param: float = 0.2
    surprise: float = 0.0
    ftle: float = 0.0
    gain: float = 1.0
    silence_s: float = 0.0

    def __post_init__(self) -> None:
        phases = tuple(_wrap_angle(_finite("theta", value)) for value in self.theta)
        if not phases:
            raise ValueError("theta must not be empty")
        n = len(phases)
        rows = tuple(tuple(_finite("W", value) for value in row) for row in self.W)
        if len(rows) != n or any(len(row) != n for row in rows):
            raise ValueError("W must be a square matrix matching theta")
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                if not 0.0 <= value <= 1.0:
                    raise ValueError("W entries must be in [0, 1]")
                if i == j and value != 0.0:
                    raise ValueError("W diagonal must be zero")
        manifold = tuple(_finite("z", value) for value in self.z)
        if not manifold:
            raise ValueError("z must not be empty")
        z_norm = math.sqrt(sum(value * value for value in manifold))
        if abs(z_norm - 1.0) > 1e-9:
            raise ValueError("z must lie on the unit sphere")
        attractor = _triple("a", self.a)
        tangent = _triple("tangent", self.tangent)
        tangent_norm = math.sqrt(sum(value * value for value in tangent))
        if abs(tangent_norm - 1.0) > 1e-9:
            raise ValueError("tangent must be a unit 3-vector")
        q = _finite("q", self.q)
        if not 0.0 <= q <= 1.0:
            raise ValueError("q must be in [0, 1]")
        b_param = _finite("b_param", self.b_param)
        if b_param <= 0.0:
            raise ValueError("b_param must be positive")
        surprise = _finite("surprise", self.surprise)
        if surprise < 0.0:
            raise ValueError("surprise must be non-negative")
        ftle = _finite("ftle", self.ftle)
        gain = _finite("gain", self.gain)
        if gain < 1.0:
            raise ValueError("gain must be >= 1")
        silence = _finite("silence_s", self.silence_s)
        if silence < 0.0:
            raise ValueError("silence_s must be non-negative")
        object.__setattr__(self, "theta", phases)
        object.__setattr__(self, "W", rows)
        object.__setattr__(self, "z", manifold)
        object.__setattr__(self, "a", attractor)
        object.__setattr__(self, "tangent", tangent)
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "b_param", b_param)
        object.__setattr__(self, "surprise", surprise)
        object.__setattr__(self, "ftle", ftle)
        object.__setattr__(self, "gain", gain)
        object.__setattr__(self, "silence_s", silence)

    @classmethod
    def initial_state(
        cls,
        params: HecdeParams | None = None,
        *,
        theta: Sequence[float] | None = None,
        W: Sequence[Sequence[float]] | None = None,
        z: Sequence[float] | None = None,
        a: Sequence[float] = (0.3, -0.2, 0.5),
        tangent: Sequence[float] = (0.0, 0.0, 1.0),
        q: float | None = None,
        b_param: float = 0.2,
        surprise: float = 0.0,
        silence_s: float = 0.0,
    ) -> HecdeState:
        """Build a valid deterministic default state for ``params``."""
        cfg = params or HecdeParams()
        phases = (
            tuple(0.0 for _ in range(cfg.n_agents))
            if theta is None
            else tuple(_finite("theta", value) for value in theta)
        )
        if not phases:
            raise ValueError("theta must not be empty")
        n = len(phases)
        if W is None:
            matrix = tuple(tuple(0.0 for _ in range(n)) for _ in range(n))
        else:
            matrix = tuple(tuple(float(value) for value in row) for row in W)
        manifold = (
            tuple(1.0 / math.sqrt(cfg.dim) for _ in range(cfg.dim))
            if z is None
            else tuple(_finite("z", value) for value in z)
        )
        return cls(
            theta=phases,
            W=matrix,
            z=manifold,
            a=_triple("a", a),
            tangent=_normalise("tangent", tangent),  # type: ignore[arg-type]
            q=cfg.q_target if q is None else q,
            b_param=b_param,
            surprise=surprise,
            silence_s=silence_s,
        )


def geodesic_sphere_step(
    z: Sequence[float],
    velocity: Sequence[float],
    dt: float,
    eps: float = 1e-12,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Exact midpoint Munthe-Kaas/Rodrigues step on ``S^(d-1)``.

    The ambient velocity is projected to the tangent plane at ``z``; exact
    rotation by ``||v_t|| * dt`` gives the next point and the half-angle
    rotation gives the midpoint.  Returned points are unit-normalised.
    Returns ``(z_mid, z_next)``.
    """
    z0 = _normalise("z", z, eps)
    dt_value = _finite("dt", dt)
    if dt_value <= 0.0:
        raise ValueError(f"dt must be positive, got {dt_value!r}")
    floor = _finite("eps", eps)
    if floor <= 0.0:
        raise ValueError("eps must be positive")
    velocities = tuple(_finite("velocity", value) for value in velocity)
    if len(velocities) != len(z0):
        raise ValueError("velocity must match z dimension")
    radial = sum(v * point for v, point in zip(velocities, z0))
    tangent = [v - radial * point for v, point in zip(velocities, z0)]
    speed = math.sqrt(sum(value * value for value in tangent))
    if speed <= floor:
        return (z0, z0)
    angle = speed * dt_value
    if angle <= floor:
        return (z0, z0)
    direction = [value / speed for value in tangent]
    sin_half, cos_half = math.sin(0.5 * angle), math.cos(0.5 * angle)
    sin_full, cos_full = math.sin(angle), math.cos(angle)
    midpoint = tuple(
        cos_half * point + sin_half * step for point, step in zip(z0, direction)
    )
    next_point = tuple(
        cos_full * point + sin_full * step for point, step in zip(z0, direction)
    )
    return (_normalise("z_mid", midpoint), _normalise("z_next", next_point))


def coupling_entropy(W: Sequence[Sequence[float]]) -> float:
    """Mean normalised Shannon entropy of the directed coupling rows."""
    rows = [[_finite("W", value) for value in row] for row in W]
    n = len(rows)
    if n <= 2 or any(len(row) != n for row in rows):
        return 0.0
    scale = math.log(n - 1)
    totals: list[float] = []
    for i, row in enumerate(rows):
        mass = sum(row[j] for j in range(n) if j != i)
        if mass <= 1e-12:
            continue
        entropy = -sum(
            (row[j] / mass) * math.log(row[j] / mass)
            for j in range(n)
            if j != i and row[j] > 0.0
        )
        totals.append(max(0.0, min(1.0, entropy / scale)))
    return sum(totals) / len(totals) if totals else 0.0


def _project_W(
    rows: Sequence[Sequence[float]], entropy_floor: float
) -> tuple[tuple[float, ...], ...]:
    n = len(rows)
    cleaned = [
        [0.0 if i == j else _clamp(rows[i][j], 0.0, 1.0) for j in range(n)]
        for i in range(n)
    ]
    floor = _clamp(entropy_floor, 0.0, 1.0)
    if n > 2 and floor > 0.0:
        uniform = 1.0 / (n - 1)
        for i in range(n):
            mass = sum(cleaned[i][j] for j in range(n) if j != i)
            if mass <= 1e-12:
                continue
            probs = [cleaned[i][j] / mass if j != i else 0.0 for j in range(n)]
            scale = math.log(n - 1)
            entropy = -sum(p * math.log(p) for p in probs if p > 0.0) / scale
            if entropy < floor:
                low, high = 0.0, 1.0
                for _ in range(48):
                    mid = 0.5 * (low + high)
                    mixed = [
                        (1.0 - mid) * probs[j] + mid * uniform if j != i else 0.0
                        for j in range(n)
                    ]
                    value = -sum(p * math.log(p) for p in mixed if p > 0.0) / scale
                    if value >= floor:
                        high = mid
                    else:
                        low = mid
                blend = high
                for j in range(n):
                    if j != i:
                        cleaned[i][j] = (
                            (1.0 - blend) * probs[j] + blend * uniform
                        ) * mass
    return tuple(tuple(row) for row in cleaned)


def _gain_from_silence(silence_s: float, params: HecdeParams) -> float:
    ramp = 1.0 - math.exp(-max(0.0, silence_s) / params.stillness_tau)
    return _clamp(1.0 + (params.g_max - 1.0) * ramp, 1.0, params.g_max)


def _homeostatic_b(
    b_param: float, ftle: float, params: HecdeParams, dt: float
) -> float:
    if ftle > params.eps_lambda:
        excess = ftle - params.eps_lambda
    elif ftle < -params.eps_lambda:
        excess = ftle + params.eps_lambda
    else:
        excess = 0.0
    updated = b_param + params.b_homeostasis_rate * excess * dt
    return _clamp(updated, params.b_min, params.b_max)


def _z_velocity(
    a: Sequence[float], q: float, dim: int, params: HecdeParams
) -> tuple[float, ...]:
    triple = _triple("a", a)
    return tuple(
        params.z_drive_scale * (triple[index % 3] + q - 0.5)
        for index in range(dim)
    )


def _drive_values(drive: Sequence[float] | None, size: int) -> list[float]:
    if drive is None:
        return [0.0] * size
    values = [_finite(f"drive[{i}]", value) for i, value in enumerate(drive)]
    if len(values) != size:
        raise ValueError("drive must have the same length as theta")
    return values


def _rk4_core(
    state: HecdeState,
    dt: float,
    params: HecdeParams,
    drive: Sequence[float] | None,
    xi: Sequence[float],
) -> tuple[HecdeState, tuple[tuple[float, float, float], ...]]:
    dt_value = _finite("dt", dt)
    if dt_value <= 0.0:
        raise ValueError(f"dt must be positive, got {dt_value!r}")
    velocities = _drive_values(drive, len(state.theta))
    forcing = _triple("xi", xi)
    n = len(state.theta)
    b_const = state.b_param

    def derivative(
        theta: list[float],
        W: list[list[float]],
        a: tuple[float, float, float],
        q: float,
        surprise: float,
    ) -> tuple[list[float], list[list[float]], tuple[float, float, float], float, float, float]:
        dtheta: list[float] = []
        for i in range(n):
            coupling_term = 0.0
            for j in range(n):
                if j != i:
                    coupling_term += W[i][j] * math.sin(
                        theta[j] - theta[i] - params.theta_lag
                    )
            dtheta.append(velocities[i] + params.theta_coupling * coupling_term)
        dW = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i != j:
                    target = 0.5 * (1.0 + math.cos(theta[i] - theta[j]))
                    dW[i][j] = params.w_plasticity * (target - W[i][j])
        da = thomas_rhs(a, b_const, forcing)
        dq = params.q_rate * (params.q_target - q)
        dsurprise = -params.surprise_decay * surprise + params.surprise_drive
        dsilence = (
            1.0 if surprise <= params.surprise_threshold else -params.silence_decay
        )
        return dtheta, dW, da, dq, dsurprise, dsilence

    theta1 = list(state.theta)
    W1 = [list(row) for row in state.W]
    a1 = state.a
    q1 = state.q
    s1 = state.surprise
    sil1 = state.silence_s
    k1_t, k1_w, k1_a, k1_q, k1_s, k1_sil = derivative(theta1, W1, a1, q1, s1)

    theta2 = [theta1[i] + 0.5 * dt_value * k1_t[i] for i in range(n)]
    W2 = [[W1[i][j] + 0.5 * dt_value * k1_w[i][j] for j in range(n)] for i in range(n)]
    a2 = (
        a1[0] + 0.5 * dt_value * k1_a[0],
        a1[1] + 0.5 * dt_value * k1_a[1],
        a1[2] + 0.5 * dt_value * k1_a[2],
    )
    q2 = q1 + 0.5 * dt_value * k1_q
    s2 = s1 + 0.5 * dt_value * k1_s
    k2_t, k2_w, k2_a, k2_q, k2_s, k2_sil = derivative(theta2, W2, a2, q2, s2)

    theta3 = [theta1[i] + 0.5 * dt_value * k2_t[i] for i in range(n)]
    W3 = [[W1[i][j] + 0.5 * dt_value * k2_w[i][j] for j in range(n)] for i in range(n)]
    a3 = (
        a1[0] + 0.5 * dt_value * k2_a[0],
        a1[1] + 0.5 * dt_value * k2_a[1],
        a1[2] + 0.5 * dt_value * k2_a[2],
    )
    q3 = q1 + 0.5 * dt_value * k2_q
    s3 = s1 + 0.5 * dt_value * k2_s
    k3_t, k3_w, k3_a, k3_q, k3_s, k3_sil = derivative(theta3, W3, a3, q3, s3)

    theta4 = [theta1[i] + dt_value * k3_t[i] for i in range(n)]
    W4 = [[W1[i][j] + dt_value * k3_w[i][j] for j in range(n)] for i in range(n)]
    a4 = (
        a1[0] + dt_value * k3_a[0],
        a1[1] + dt_value * k3_a[1],
        a1[2] + dt_value * k3_a[2],
    )
    q4 = q1 + dt_value * k3_q
    s4 = s1 + dt_value * k3_s
    k4_t, k4_w, k4_a, k4_q, k4_s, k4_sil = derivative(theta4, W4, a4, q4, s4)

    theta_new = tuple(
        theta1[i] + dt_value / 6.0 * (k1_t[i] + 2.0 * k2_t[i] + 2.0 * k3_t[i] + k4_t[i])
        for i in range(n)
    )
    W_raw = [
        [
            W1[i][j]
            + dt_value / 6.0 * (k1_w[i][j] + 2.0 * k2_w[i][j] + 2.0 * k3_w[i][j] + k4_w[i][j])
            for j in range(n)
        ]
        for i in range(n)
    ]
    W_new = _project_W(W_raw, params.entropy_floor)
    a_new = (
        a1[0] + dt_value / 6.0 * (k1_a[0] + 2.0 * k2_a[0] + 2.0 * k3_a[0] + k4_a[0]),
        a1[1] + dt_value / 6.0 * (k1_a[1] + 2.0 * k2_a[1] + 2.0 * k3_a[1] + k4_a[1]),
        a1[2] + dt_value / 6.0 * (k1_a[2] + 2.0 * k2_a[2] + 2.0 * k3_a[2] + k4_a[2]),
    )
    q_new = _clamp(q1 + dt_value / 6.0 * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q), 0.0, 1.0)
    surprise_new = max(
        0.0, s1 + dt_value / 6.0 * (k1_s + 2.0 * k2_s + 2.0 * k3_s + k4_s)
    )
    silence_new = max(
        0.0, sil1 + dt_value / 6.0 * (k1_sil + 2.0 * k2_sil + 2.0 * k3_sil + k4_sil)
    )
    gain_new = _gain_from_silence(silence_new, params)
    z_velocity = _z_velocity(a_new, q_new, len(state.z), params)
    _z_mid, z_new = geodesic_sphere_step(state.z, z_velocity, dt_value)
    next_state = HecdeState(
        theta=theta_new,
        W=W_new,
        z=z_new,
        a=a_new,
        tangent=state.tangent,
        q=q_new,
        b_param=state.b_param,
        surprise=surprise_new,
        ftle=state.ftle,
        gain=gain_new,
        silence_s=silence_new,
    )
    stages = (a1, a2, a3, a4)
    return next_state, stages


def rk4_euclidean_step(
    state: HecdeState,
    dt: float,
    params: HecdeParams,
    *,
    drive: Sequence[float] | None = None,
    xi: Sequence[float] = DEFAULT_XI,
) -> tuple[HecdeState, tuple[tuple[float, float, float], ...]]:
    """One projected RK4 step over Euclidean states plus the four ``a`` stages.

    Returns ``(next_state, a_stages)`` where ``a_stages`` is the tuple of the
    four intermediate Thomas state vectors ``(a1, a2, a3, a4)``.  Passing those
    stages to the tangent integrator keeps Benettin FTLE lockstep with the
    exact RK4 trajectory.  ``b_param`` receives one homeostatic update from the
    state's current ``ftle``; ``z`` is transported by :func:`geodesic_sphere_step`.
    """
    dt_value = _finite("dt", dt)
    if dt_value <= 0.0:
        raise ValueError(f"dt must be positive, got {dt_value!r}")
    core, stages = _rk4_core(state, dt_value, params, drive, xi)
    b_new = _homeostatic_b(core.b_param, state.ftle, params, dt_value)
    return (replace(core, b_param=b_new), stages)


def benettin_tangent_rk4(
    state: HecdeState,
    dt: float,
    params: HecdeParams,
    *,
    drive: Sequence[float] | None = None,
    xi: Sequence[float] = DEFAULT_XI,
) -> HecdeState:
    """Advance state and unit tangent together; update online FTLE and ``b_param``.

    The tangent uses the same four Thomas stage vectors that advanced ``a``,
    so the Jacobian products are sampled along the exact RK4 trajectory.  The
    tangent is renormalised every step (Benettin) and the running FTLE is an
    exponential moving average of ``log(stretch) / dt``.  Homeostatic
    ``b_param`` feedback then steers FTLE toward ``[-eps_lambda, +eps_lambda]``.
    """
    dt_value = _finite("dt", dt)
    if dt_value <= 0.0:
        raise ValueError(f"dt must be positive, got {dt_value!r}")
    core, stages = _rk4_core(state, dt_value, params, drive, xi)
    tangent0 = state.tangent
    b_const = state.b_param

    def jv(
        stage: tuple[float, float, float], vector: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        jac = thomas_jacobian(stage, b_const)
        return (
            jac[0][0] * vector[0] + jac[0][1] * vector[1] + jac[0][2] * vector[2],
            jac[1][0] * vector[0] + jac[1][1] * vector[1] + jac[1][2] * vector[2],
            jac[2][0] * vector[0] + jac[2][1] * vector[1] + jac[2][2] * vector[2],
        )

    k1 = jv(stages[0], tangent0)
    v2 = (
        tangent0[0] + 0.5 * dt_value * k1[0],
        tangent0[1] + 0.5 * dt_value * k1[1],
        tangent0[2] + 0.5 * dt_value * k1[2],
    )
    k2 = jv(stages[1], v2)
    v3 = (
        tangent0[0] + 0.5 * dt_value * k2[0],
        tangent0[1] + 0.5 * dt_value * k2[1],
        tangent0[2] + 0.5 * dt_value * k2[2],
    )
    k3 = jv(stages[2], v3)
    v4 = (
        tangent0[0] + dt_value * k3[0],
        tangent0[1] + dt_value * k3[1],
        tangent0[2] + dt_value * k3[2],
    )
    k4 = jv(stages[3], v4)
    raw = (
        tangent0[0] + dt_value / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
        tangent0[1] + dt_value / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
        tangent0[2] + dt_value / 6.0 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]),
    )
    stretch = math.sqrt(raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2])
    if stretch <= 1e-300:
        unit = (0.0, 0.0, 1.0)
        stretch = 1e-300
    else:
        unit = (raw[0] / stretch, raw[1] / stretch, raw[2] / stretch)
    local_ftle = math.log(stretch) / dt_value
    ftle_new = (1.0 - params.ftle_ema) * state.ftle + params.ftle_ema * local_ftle
    b_new = _homeostatic_b(core.b_param, ftle_new, params, dt_value)
    return replace(core, tangent=unit, ftle=ftle_new, b_param=b_new)


__all__ = [
    "DEFAULT_XI",
    "TWO_PI",
    "HecdeParams",
    "HecdeState",
    "benettin_tangent_rk4",
    "coupling_entropy",
    "geodesic_sphere_step",
    "rk4_euclidean_step",
    "thomas_jacobian",
    "thomas_rhs",
]




