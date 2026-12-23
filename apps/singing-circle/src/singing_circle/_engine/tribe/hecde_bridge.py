"""Tier 2 HECDE bridge: honesty/capacity barriers and Phase-1 integration order.

Execution order per step is strictly::

    project_dt_cbf -> geodesic_sphere_step -> rk4_euclidean_step -> benettin_tangent_rk4

A violated or infeasible barrier fails closed to ``u_safe``,
``honest_gate_passed=False`` and ``cbf_intervened=True``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from singing_circle.daykeeper.contracts import BiomeSnapshot
from singing_circle.daykeeper.protocol import GlyphUtterance, IntentGlyph, validate_utterance
from singing_circle._engine.scicyber import (
    BarrierConstraint,
    HecdeParams,
    HecdeState,
    TruthContext,
    benettin_tangent_rk4,
    geodesic_sphere_step,
    project_dt_cbf,
    rk4_euclidean_step,
)

from .adapter import glyphlang_truth_validator
from .contracts import (
    HecdeTelemetry,
    PerceptualFrame,
    RitualPhase,
)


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


@dataclass(frozen=True)
class HecdeBridgeConfig:
    """Frozen defaults for the honesty/capacity barrier bridge."""

    gamma: float = 0.05
    tol: float = 1e-9
    max_iters: int = 32
    phase_cadence_control_max: float = 0.5
    phase_ember_control_max: float = 0.25

    def __post_init__(self) -> None:
        gamma = _finite("gamma", self.gamma)
        if gamma <= 0.0:
            raise ValueError("gamma must be positive")
        object.__setattr__(self, "gamma", gamma)
        tol = _finite("tol", self.tol)
        if tol < 0.0:
            raise ValueError("tol must be non-negative")
        object.__setattr__(self, "tol", tol)
        if not isinstance(self.max_iters, int) or isinstance(self.max_iters, bool) or self.max_iters < 1:
            raise ValueError("max_iters must be an integer >= 1")
        for name in ("phase_cadence_control_max", "phase_ember_control_max"):
            object.__setattr__(self, name, _finite(name, getattr(self, name)))


@dataclass(frozen=True)
class HecdeBridgeResult:
    """Result of one bridge step."""

    state: HecdeState
    telemetry: HecdeTelemetry
    honest_gate_passed: bool
    u_nominal: tuple[float, float]
    u_applied: tuple[float, float]
    a_stages: tuple[tuple[float, float, float], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.state, HecdeState):
            raise TypeError("state must be HecdeState")
        if not isinstance(self.telemetry, HecdeTelemetry):
            raise TypeError("telemetry must be HecdeTelemetry")
        if not isinstance(self.honest_gate_passed, bool):
            raise TypeError("honest_gate_passed must be a bool")
        for name in ("u_nominal", "u_applied"):
            pair = tuple(_finite(f"{name}[{i}]", value) for i, value in enumerate(getattr(self, name)))
            if len(pair) != 2:
                raise ValueError(f"{name} must have two components")
            object.__setattr__(self, name, (pair[0], pair[1]))
        stages = tuple(tuple(stage) for stage in self.a_stages)
        if stages and (len(stages) != 4 or any(len(stage) != 3 for stage in stages)):
            raise ValueError("a_stages must be four 3-vectors")
        object.__setattr__(self, "a_stages", stages)


def _honesty_gate(frame: PerceptualFrame) -> bool:
    """Run GL-HONEST-06 through both Tier-0 protocol and the Tier-2 adapter."""
    try:
        intent = IntentGlyph(frame.glyph_intent)
    except ValueError:
        return False
    snapshot = BiomeSnapshot(
        biome_name=frame.sender,
        day_index=frame.day_index,
        surplus_food=frame.surplus_food,
        is_wayeb=frame.wayeb,
        agent_names=(frame.sender, frame.target),
    )
    utterance = GlyphUtterance(
        sender_biome=frame.sender,
        target_biome=frame.target,
        day_index=frame.day_index,
        intent=intent,
        motif_tones=frame.glyph_tones,
        loom_seed=frame.loom_seed,
        novelty_n=frame.novelty_n,
        attached_tablet_hash=frame.attached_tablet_hash,
    )
    ok_protocol, _reason = validate_utterance(utterance, snapshot)
    if not ok_protocol:
        return False
    proposal = {
        "symbol": frame.glyph_intent,
        "tones": list(frame.glyph_tones),
        "fields": {
            "sender": frame.sender,
            "target": frame.target,
            "day": frame.day_index,
            "novelty": frame.novelty_n,
            "loom_seed": list(frame.loom_seed),
            "attached_tablet_hash": frame.attached_tablet_hash,
        },
    }
    verdict = glyphlang_truth_validator(
        proposal,
        TruthContext(
            resource_level=frame.surplus_food,
            special_window=frame.wayeb,
            sealed_artifact=frame.sealed_artifact,
        ),
    )
    return bool(verdict.ok)


class HecdeBridge:
    """Stateful bridge from PerceptualFrame into the Phase-1 HECDE kernels."""

    def __init__(
        self,
        *,
        params: HecdeParams | None = None,
        state: HecdeState | None = None,
        config: HecdeBridgeConfig | None = None,
    ) -> None:
        self.params = params or HecdeParams()
        self.config = config or HecdeBridgeConfig()
        self.state = state or HecdeState.initial_state(self.params)
        self.last_result: HecdeBridgeResult | None = None

    def _barriers(
        self, frame: PerceptualFrame, honest_ok: bool, phase: RitualPhase
    ) -> list[BarrierConstraint]:
        gamma = self.config.gamma
        honesty_drift = 1.0 if honest_ok else -1.0
        barriers = [
            BarrierConstraint(
                grad_u=(0.0, 0.0), drift_c=honesty_drift, h_val=0.0, gamma=gamma
            ),
            BarrierConstraint(
                grad_u=(-1.0, 0.0),
                drift_c=frame.carrying_capacity,
                h_val=0.0,
                gamma=gamma,
            ),
        ]
        if phase is RitualPhase.RETURN_CADENCE:
            barriers.append(
                BarrierConstraint(
                    grad_u=(-1.0, 0.0),
                    drift_c=self.config.phase_cadence_control_max,
                    h_val=0.0,
                    gamma=gamma,
                )
            )
        elif phase is RitualPhase.EMBER_STILLNESS:
            barriers.append(
                BarrierConstraint(
                    grad_u=(-1.0, 0.0),
                    drift_c=self.config.phase_ember_control_max,
                    h_val=0.0,
                    gamma=gamma,
                )
            )
        return barriers


    def step(
        self,
        frame: PerceptualFrame,
        dt: float,
        *,
        phase: RitualPhase = RitualPhase.EMERGENCE,
    ) -> HecdeBridgeResult:
        """Run honesty/DT-CBF projection then the Phase-1 kernel order."""
        if not isinstance(frame, PerceptualFrame):
            raise TypeError("frame must be a PerceptualFrame")
        if not isinstance(phase, RitualPhase):
            raise TypeError("phase must be a RitualPhase")
        step = _finite("dt", dt)
        if step <= 0.0:
            raise ValueError(f"dt must be positive, got {step!r}")
        honest_ok = _honesty_gate(frame)
        barriers = self._barriers(frame, honest_ok, phase)
        u_star, intervened, min_slack = project_dt_cbf(
            frame.control,
            barriers,
            step,
            frame.u_safe,
            max_iters=self.config.max_iters,
            tol=self.config.tol,
        )
        if intervened:
            u_applied: tuple[float, float] = (frame.u_safe[0], frame.u_safe[1])
            honest_gate_passed = False
        else:
            u_applied = (float(u_star[0]), float(u_star[1]))
            honest_gate_passed = honest_ok

        base = replace(self.state, silence_s=frame.silence_s)
        q_value = _clamp(base.q + 0.25 * u_applied[1], 0.0, 1.0)
        z_velocity = tuple(
            u_applied[0] * math.cos(0.1 * (index + 1))
            + u_applied[1] * math.sin(0.1 * (index + 1))
            for index in range(len(base.z))
        )
        _z_mid, z_next = geodesic_sphere_step(base.z, z_velocity, step)
        prepared = replace(base, z=z_next, q=q_value)
        drive = frame.drive if frame.drive else None
        if drive is not None and len(drive) != len(prepared.theta):
            raise ValueError("frame.drive length must match HECDE theta length")
        _, a_stages = rk4_euclidean_step(prepared, step, self.params, drive=drive)
        final_state = benettin_tangent_rk4(prepared, step, self.params, drive=drive)
        telemetry = HecdeTelemetry(
            ftle=final_state.ftle,
            b_param=final_state.b_param,
            cbf_min_slack=min_slack,
            cbf_intervened=intervened,
            susceptibility_gain=final_state.gain,
            attractor_xyz=final_state.a,
            tangent_xyz=final_state.tangent,
        )
        result = HecdeBridgeResult(
            state=final_state,
            telemetry=telemetry,
            honest_gate_passed=honest_gate_passed,
            u_nominal=frame.control,
            u_applied=u_applied,
            a_stages=a_stages,
        )
        self.state = final_state
        self.last_result = result
        return result


__all__ = [
    "HecdeBridge",
    "HecdeBridgeConfig",
    "HecdeBridgeResult",
]


