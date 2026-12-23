"""Tier 2 interleaving: Dulugu Ganalan, hocketing and directed echo weights.

Composes the Phase-1 ``scicyber`` oscillators rather than reimplementing their
math.  All functions are pure and deterministic.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from singing_circle._engine.scicyber import (
    phase_complementarity,
    prosodic_echo_similarity,
    spectral_interleaving,
)

from .contracts import ENVIRONMENT_SEAT, SEAT_COUNT, SeatSignal

TWO_PI = 2.0 * math.pi
#: All non-environment agent seats (participants 1-5 plus Trickster at 6).
AGENT_SEATS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)


def _finite(name: str, value: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


@dataclass(frozen=True)
class InterleavingConfig:
    """Tuning for Phase 2 interleaving (frozen defaults)."""

    width: int = 16
    max_gap: int = 4
    echo_lag_steps: int = 1
    eps: float = 1e-12

    def __post_init__(self) -> None:
        if not isinstance(self.width, int) or isinstance(self.width, bool) or self.width < 2:
            raise ValueError("width must be an integer >= 2")
        if (
            not isinstance(self.max_gap, int)
            or isinstance(self.max_gap, bool)
            or self.max_gap < 1
        ):
            raise ValueError("max_gap must be an integer >= 1")
        if self.max_gap > self.width - 1:
            raise ValueError("max_gap must be smaller than width")
        if (
            not isinstance(self.echo_lag_steps, int)
            or isinstance(self.echo_lag_steps, bool)
            or self.echo_lag_steps < 0
        ):
            raise ValueError("echo_lag_steps must be a non-negative integer")
        eps = _finite("eps", self.eps)
        if eps <= 0.0:
            raise ValueError("eps must be positive")
        object.__setattr__(self, "eps", eps)


@dataclass(frozen=True)
class InterleavingResult:
    """Interleaving metrics folded from one seat set."""

    dulugu_ganalan: float
    hocketing: float
    echo_weights: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "dulugu_ganalan", _finite("dulugu_ganalan", self.dulugu_ganalan)
        )
        object.__setattr__(self, "hocketing", _finite("hocketing", self.hocketing))
        rows = tuple(
            tuple(_finite("echo_weight", value) for value in row)
            for row in self.echo_weights
        )
        if len(rows) != SEAT_COUNT or any(len(row) != SEAT_COUNT for row in rows):
            raise ValueError(f"echo_weights must be {SEAT_COUNT}x{SEAT_COUNT}")
        object.__setattr__(self, "echo_weights", rows)


def _by_seat(seats: Sequence[SeatSignal]) -> dict[int, SeatSignal]:
    mapping: dict[int, SeatSignal] = {}
    for signal in seats:
        if not isinstance(signal, SeatSignal):
            raise TypeError("seats must contain SeatSignal values")
        if signal.seat in mapping:
            raise ValueError(f"duplicate seat {signal.seat}")
        mapping[signal.seat] = signal
    return mapping


def seat_vector(signal: SeatSignal) -> tuple[float, float, float]:
    """A fixed-shape spectral vector describing one seat's activity/phase."""
    return (
        signal.energy * math.cos(signal.phase),
        signal.energy * math.sin(signal.phase),
        signal.initiations,
    )


def _phase_step(signal: SeatSignal, width: int) -> int:
    wrapped = signal.phase % TWO_PI
    return math.floor(wrapped / (TWO_PI / width)) % width


def dulugu_ganalan_interleaving(
    seats: Sequence[SeatSignal], config: InterleavingConfig | None = None
) -> float:
    """Mean spectral separation of active agents from Seat 0's bath vector."""
    cfg = config or InterleavingConfig()
    mapping = _by_seat(seats)
    bath = mapping.get(ENVIRONMENT_SEAT)
    if bath is None:
        return 0.0
    bath_vector = seat_vector(bath)
    values = [
        spectral_interleaving(seat_vector(mapping[seat]), bath_vector, cfg.eps)
        for seat in AGENT_SEATS
        if seat in mapping and mapping[seat].active
    ]
    if not values:
        return 0.0
    return sum(values) / len(values)


def hocketing_complementarity(
    seats: Sequence[SeatSignal], config: InterleavingConfig | None = None
) -> float:
    """Mean pairwise hocketing score across active non-environment seats."""
    cfg = config or InterleavingConfig()
    mapping = _by_seat(seats)
    active = [
        mapping[seat]
        for seat in AGENT_SEATS
        if seat in mapping and mapping[seat].active
    ]
    if len(active) < 2:
        return 0.0
    scores: list[float] = []
    for index, left in enumerate(active):
        for right in active[index + 1:]:
            scores.append(
                phase_complementarity(
                    [_phase_step(left, cfg.width)],
                    [_phase_step(right, cfg.width)],
                    width=cfg.width,
                    max_gap=cfg.max_gap,
                )
            )
    return sum(scores) / len(scores) if scores else 0.0


def directed_echo_weights(
    seats: Sequence[SeatSignal],
    config: InterleavingConfig | None = None,
    lag_steps: int | None = None,
) -> tuple[tuple[float, ...], ...]:
    """Directed prosodic echo matrix ``T_ij`` over seats ``0..6``."""
    cfg = config or InterleavingConfig()
    lag = cfg.echo_lag_steps if lag_steps is None else int(lag_steps)
    if lag < 0:
        raise ValueError("lag_steps must be non-negative")
    mapping = _by_seat(seats)
    matrix = [[0.0] * SEAT_COUNT for _ in range(SEAT_COUNT)]
    for i in range(SEAT_COUNT):
        left = mapping.get(i)
        if left is None or not left.active or not left.contour:
            continue
        for j in range(SEAT_COUNT):
            if i == j:
                continue
            right = mapping.get(j)
            if right is None or not right.active or not right.contour:
                continue
            similarity = prosodic_echo_similarity(
                left.contour, right.contour, lag_steps=lag, eps=cfg.eps
            )
            matrix[i][j] = max(0.0, min(1.0, similarity))
    return tuple(tuple(row) for row in matrix)


def evaluate_interleaving(
    seats: Sequence[SeatSignal], config: InterleavingConfig | None = None
) -> InterleavingResult:
    """Compute all interleaving metrics for one seat set."""
    cfg = config or InterleavingConfig()
    return InterleavingResult(
        dulugu_ganalan=dulugu_ganalan_interleaving(seats, cfg),
        hocketing=hocketing_complementarity(seats, cfg),
        echo_weights=directed_echo_weights(seats, cfg),
    )


__all__ = [
    "AGENT_SEATS",
    "InterleavingConfig",
    "InterleavingResult",
    "directed_echo_weights",
    "dulugu_ganalan_interleaving",
    "evaluate_interleaving",
    "hocketing_complementarity",
    "seat_vector",
]

