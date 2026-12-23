"""Tier 2 unmaking: passive mandala erosion vs intentional IR sweep distillation."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .contracts import PerceptualFrame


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
class UnmakingConfig:
    """Frozen defaults for erosion/distillation timing."""

    passive_erosion_rate: float = 0.02
    sweep_erosion_rate: float = 0.5
    distill_threshold: float = 0.4
    distill_hold_s: float = 0.25

    def __post_init__(self) -> None:
        for name in (
            "passive_erosion_rate", "sweep_erosion_rate", "distill_threshold",
            "distill_hold_s",
        ):
            object.__setattr__(self, name, _finite(name, getattr(self, name)))
        if self.passive_erosion_rate < 0.0 or self.sweep_erosion_rate < 0.0:
            raise ValueError("erosion rates must be non-negative")
        if not 0.0 <= self.distill_threshold <= 1.0:
            raise ValueError("distill_threshold must be in [0, 1]")
        if self.distill_hold_s < 0.0:
            raise ValueError("distill_hold_s must be non-negative")


@dataclass(frozen=True)
class UnmakingState:
    """Pure unmaking state carried between steps."""

    mandala_erosion: float = 0.0
    ir_sweep_s: float = 0.0
    sweep_latched: bool = False
    distill_count: int = 0

    def __post_init__(self) -> None:
        erosion = _finite("mandala_erosion", self.mandala_erosion)
        if not 0.0 <= erosion <= 1.0:
            raise ValueError("mandala_erosion must be in [0, 1]")
        sweep_s = _finite("ir_sweep_s", self.ir_sweep_s)
        if sweep_s < 0.0:
            raise ValueError("ir_sweep_s must be non-negative")
        object.__setattr__(self, "mandala_erosion", erosion)
        object.__setattr__(self, "ir_sweep_s", sweep_s)
        if not isinstance(self.sweep_latched, bool):
            raise TypeError("sweep_latched must be a bool")
        if (
            not isinstance(self.distill_count, int)
            or isinstance(self.distill_count, bool)
            or self.distill_count < 0
        ):
            raise ValueError("distill_count must be a non-negative integer")


@dataclass(frozen=True)
class UnmakingDecision:
    """Deterministic unmaking trigger exposed to glyph grammar."""

    unmaking_active: bool
    mandala_erosion: float
    distillation_triggered: bool
    distill_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.unmaking_active, bool):
            raise TypeError("unmaking_active must be a bool")
        if not isinstance(self.distillation_triggered, bool):
            raise TypeError("distillation_triggered must be a bool")
        erosion = _finite("mandala_erosion", self.mandala_erosion)
        if not 0.0 <= erosion <= 1.0:
            raise ValueError("mandala_erosion must be in [0, 1]")
        object.__setattr__(self, "mandala_erosion", erosion)
        if (
            not isinstance(self.distill_count, int)
            or isinstance(self.distill_count, bool)
            or self.distill_count < 0
        ):
            raise ValueError("distill_count must be a non-negative integer")


def advance_unmaking(
    frame: PerceptualFrame,
    state: UnmakingState,
    dt: float,
    config: UnmakingConfig | None = None,
) -> tuple[UnmakingState, UnmakingDecision]:
    """Advance passive erosion and intentional IR sweep by explicit ``dt``."""
    cfg = config or UnmakingConfig()
    step = _finite("dt", dt)
    if step <= 0.0:
        raise ValueError(f"dt must be positive, got {step!r}")
    erosion = state.mandala_erosion + cfg.passive_erosion_rate * step
    if frame.ir_sweep:
        erosion += cfg.sweep_erosion_rate * step
    erosion = _clamp(erosion, 0.0, 1.0)

    if frame.ir_sweep:
        sweep_s = state.ir_sweep_s + step
        latched = state.sweep_latched
        triggered = False
        count = state.distill_count
        if (
            not latched
            and sweep_s >= cfg.distill_hold_s
            and erosion >= cfg.distill_threshold
        ):
            triggered = True
            latched = True
            count += 1
        new_state = UnmakingState(
            mandala_erosion=erosion,
            ir_sweep_s=sweep_s,
            sweep_latched=latched,
            distill_count=count,
        )
        decision = UnmakingDecision(
            unmaking_active=True,
            mandala_erosion=erosion,
            distillation_triggered=triggered,
            distill_count=count,
        )
        return new_state, decision

    new_state = UnmakingState(
        mandala_erosion=erosion,
        ir_sweep_s=0.0,
        sweep_latched=False,
        distill_count=state.distill_count,
    )
    decision = UnmakingDecision(
        unmaking_active=False,
        mandala_erosion=erosion,
        distillation_triggered=False,
        distill_count=state.distill_count,
    )
    return new_state, decision


__all__ = [
    "UnmakingConfig",
    "UnmakingDecision",
    "UnmakingState",
    "advance_unmaking",
]
