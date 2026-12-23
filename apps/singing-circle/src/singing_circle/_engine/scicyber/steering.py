"""Tier 1 regime-aware steering gain and a domain-neutral backend seam."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from .topology import Regime, TopologyState


@dataclass(frozen=True)
class ControllerConfig:
    """Explicit Tier 1 steering constants.

    Tier 1 cannot read YAML, so the defaults live here and are recorded in the
    design document. Every value is a field rather than a literal in a function.
    """

    baseline_alpha: float = 1.00
    alpha_max: float = 1.20
    turbulence_scale: float = 0.50
    habit_scale: float = 0.72
    metastable_scale: float = 0.85
    optimal_scale: float = 1.00
    resonance_scale: float = 1.10
    habit_novelty_max: float = 0.35
    optimal_novelty_min: float = 0.55
    bloom_novelty_min: float = 0.75
    turbulence_strain_min: float = 0.65
    turbulence_coherence_max: float = 0.30
    habit_strain_max: float = 0.35
    optimal_coherence_min: float = 0.55

    def __post_init__(self) -> None:
        for name, value in (
            ("baseline_alpha", self.baseline_alpha),
            ("alpha_max", self.alpha_max),
            ("turbulence_scale", self.turbulence_scale),
            ("habit_scale", self.habit_scale),
            ("metastable_scale", self.metastable_scale),
            ("optimal_scale", self.optimal_scale),
            ("resonance_scale", self.resonance_scale),
        ):
            if not math.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not (
            0.0
            <= self.habit_novelty_max
            <= self.optimal_novelty_min
            <= self.bloom_novelty_min
            <= 1.0
        ):
            raise ValueError(
                "novelty thresholds must satisfy "
                "0 <= habit_novelty_max <= optimal_novelty_min <= "
                "bloom_novelty_min <= 1"
            )
        if not (
            0.0
            <= self.turbulence_coherence_max
            <= self.optimal_coherence_min
            <= 1.0
        ):
            raise ValueError(
                "coherence thresholds must satisfy "
                "0 <= turbulence_coherence_max <= optimal_coherence_min <= 1"
            )
        if not 0.0 <= self.habit_strain_max <= self.turbulence_strain_min <= 1.0:
            raise ValueError(
                "strain thresholds must satisfy "
                "0 <= habit_strain_max <= turbulence_strain_min <= 1"
            )


@dataclass(frozen=True)
class SteeringDecision:
    """The controller's answer for one topology state."""

    regime: Regime
    alpha: float
    technical_bypass: bool
    reason: str


@dataclass(frozen=True)
class HyperspaceAlphaController:
    """Classify a topology and compute a bounded, continuous steering gain."""

    config: ControllerConfig = ControllerConfig()

    def classify(self, state: TopologyState) -> Regime:
        """Return the regime that governs ``state``.

        Turbulence is a safety override; habit, optimal and the transitional
        metastable band follow the configured novelty and coherence thresholds.
        """
        cfg = self.config
        if (
            state.strain >= cfg.turbulence_strain_min
            or state.coherence <= cfg.turbulence_coherence_max
        ):
            return Regime.TURBULENCE
        if state.novelty <= cfg.habit_novelty_max and state.strain <= cfg.habit_strain_max:
            return Regime.HABIT
        if (
            state.novelty >= cfg.optimal_novelty_min
            and state.coherence >= cfg.optimal_coherence_min
        ):
            return Regime.OPTIMAL
        return Regime.METASTABLE

    def decide(
        self,
        state: TopologyState,
        *,
        is_technical_query: bool = False,
    ) -> SteeringDecision:
        """Return regime, gain and bypass metadata for ``state``.

        A technical query bypasses steering completely: ``alpha`` is exactly
        ``0.0`` before any gain or resonance term is evaluated.
        """
        regime = self.classify(state)
        if is_technical_query:
            return SteeringDecision(regime, 0.0, True, "technical_query")
        scale = self._scale(regime, state.novelty)
        if regime is Regime.OPTIMAL and state.resonance_window:
            scale *= self.config.resonance_scale
        alpha = self.config.baseline_alpha * scale
        alpha = min(self.config.alpha_max, max(0.0, alpha))
        return SteeringDecision(regime, alpha, False, regime.value)

    def alpha(
        self,
        state: TopologyState,
        *,
        is_technical_query: bool = False,
    ) -> float:
        """Convenience wrapper returning only the gain."""
        return self.decide(state, is_technical_query=is_technical_query).alpha

    def _scale(self, regime: Regime, novelty: float) -> float:
        cfg = self.config
        if regime is Regime.TURBULENCE:
            return cfg.turbulence_scale
        if regime is Regime.HABIT:
            if cfg.habit_novelty_max <= 0.0:
                return cfg.metastable_scale
            position = min(1.0, max(0.0, novelty / cfg.habit_novelty_max))
            return cfg.habit_scale + (cfg.metastable_scale - cfg.habit_scale) * position
        if regime is Regime.METASTABLE:
            return cfg.metastable_scale
        width = cfg.bloom_novelty_min - cfg.optimal_novelty_min
        if width <= 0.0:
            return cfg.optimal_scale
        position = min(
            1.0, max(0.0, (novelty - cfg.optimal_novelty_min) / width)
        )
        return cfg.metastable_scale + (cfg.optimal_scale - cfg.metastable_scale) * position


@runtime_checkable
class SteerableModelBackend(Protocol):
    """The v2 seam: a model that accepts a steering gain and returns text."""

    def generate(self, prompt: str, *, alpha: float, attempt: int) -> str:
        """Return a symbolic proposal as a JSON object string."""


@dataclass(frozen=True)
class MockSteerableBackend:
    """A deterministic backend driven only by an injected generator."""

    responses: tuple[str, ...]
    rng: random.Random

    def __post_init__(self) -> None:
        if not self.responses:
            raise ValueError("responses must contain at least one entry")

    def generate(self, prompt: str, *, alpha: float, attempt: int) -> str:
        """Pick one fixed response with the injected generator."""
        return self.responses[self.rng.randrange(len(self.responses))]


def apply_steering(
    hidden: Sequence[float],
    direction: Sequence[float],
    alpha: float,
) -> tuple[float, ...]:
    """Apply norm-preserving residual-stream steering.

    The update is ``h' = ||h|| / ||h + alpha v|| * (h + alpha v)``. L2 norms use
    ``math.hypot`` so large components do not square-overflow.

    Args:
        hidden: the residual vector.
        direction: the steering direction, same length as ``hidden``.
        alpha: non-negative steering gain.

    Returns:
        The steered vector, or ``hidden`` unchanged for zero gain, zero hidden
        vector, zero direction, or a zero denominator.

    Raises:
        ValueError: on a dimension mismatch, a non-finite component, or a
            negative/non-finite ``alpha``.
    """
    h = tuple(float(value) for value in hidden)
    v = tuple(float(value) for value in direction)
    if len(h) != len(v):
        raise ValueError("hidden and direction must have the same dimension")
    if not all(math.isfinite(value) for value in h + v):
        raise ValueError("hidden and direction components must be finite")
    gain = float(alpha)
    if not math.isfinite(gain) or gain < 0.0:
        raise ValueError("alpha must be finite and non-negative")
    if gain == 0.0:
        return h
    if not h:
        return h
    if all(value == 0.0 for value in v):
        return h
    norm_hidden = math.hypot(*h)
    if norm_hidden == 0.0:
        return h
    steered = tuple(hi + gain * vi for hi, vi in zip(h, v))
    norm_steered = math.hypot(*steered)
    if norm_steered == 0.0:
        return h
    factor = norm_hidden / norm_steered
    return tuple(factor * value for value in steered)


__all__ = [
    "ControllerConfig",
    "HyperspaceAlphaController",
    "MockSteerableBackend",
    "SteerableModelBackend",
    "SteeringDecision",
    "apply_steering",
]

