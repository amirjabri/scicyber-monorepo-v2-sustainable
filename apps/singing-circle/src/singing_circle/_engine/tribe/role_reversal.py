"""Tier 2 role reversal: participant Gini dominance and LIMINAL_SWAP gate.

Seat 0 (ENVIRONMENT) and Seat 6 (TRICKSTER) are strictly excluded from the
Gini calculation and can never be selected for a swap.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .contracts import PARTICIPANT_SEATS, PerceptualFrame, SeatSignal


def _finite(name: str, value: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _validate_pair(pair: tuple[int, int] | None) -> None:
    if pair is None:
        return
    if (
        len(pair) != 2
        or any(not isinstance(v, int) or isinstance(v, bool) for v in pair)
        or pair[0] == pair[1]
        or any(v not in PARTICIPANT_SEATS for v in pair)
    ):
        raise ValueError("swap_pair must be two distinct participant seats")


@dataclass(frozen=True)
class RoleReversalConfig:
    """Frozen defaults for participant-only dominance detection."""

    gini_threshold: float = 0.35
    dominance_hold_s: float = 0.5
    min_active_seats: int = 2

    def __post_init__(self) -> None:
        threshold = _finite("gini_threshold", self.gini_threshold)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("gini_threshold must be in [0, 1]")
        object.__setattr__(self, "gini_threshold", threshold)
        hold = _finite("dominance_hold_s", self.dominance_hold_s)
        if hold < 0.0:
            raise ValueError("dominance_hold_s must be non-negative")
        object.__setattr__(self, "dominance_hold_s", hold)
        if (
            not isinstance(self.min_active_seats, int)
            or isinstance(self.min_active_seats, bool)
            or self.min_active_seats < 2
        ):
            raise ValueError("min_active_seats must be an integer >= 2")


@dataclass(frozen=True)
class RoleReversalState:
    """Pure role-reversal state carried between steps."""

    dominance_s: float = 0.0
    swap_active: bool = False
    swap_pair: tuple[int, int] | None = None
    gini: float = 0.0

    def __post_init__(self) -> None:
        for name in ("dominance_s", "gini"):
            object.__setattr__(self, name, _finite(name, getattr(self, name)))
        if self.dominance_s < 0.0 or self.gini < 0.0:
            raise ValueError("dominance_s and gini must be non-negative")
        if not isinstance(self.swap_active, bool):
            raise TypeError("swap_active must be a bool")
        _validate_pair(self.swap_pair)
        if self.swap_active and self.swap_pair is None:
            raise ValueError("swap_active requires swap_pair")
        if not self.swap_active and self.swap_pair is not None:
            raise ValueError("swap_pair requires swap_active")


@dataclass(frozen=True)
class RoleReversalDecision:
    """Output of one role-reversal step."""

    liminal_swap: bool
    unblocked: bool
    swap_pair: tuple[int, int] | None
    gini: float
    dominant_seat: int | None = None
    quiet_seat: int | None = None

    def __post_init__(self) -> None:
        for name in ("liminal_swap", "unblocked"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")
        _validate_pair(self.swap_pair)
        object.__setattr__(self, "gini", _finite("gini", self.gini))


def gini_coefficient(values: Sequence[float]) -> float:
    """Gini coefficient of non-negative initiator weights in [0, 1]."""
    numbers = sorted(_finite("value", value) for value in values)
    if any(value < 0.0 for value in numbers):
        raise ValueError("values must be non-negative")
    count = len(numbers)
    if count < 2:
        return 0.0
    mean = sum(numbers) / count
    if mean <= 1e-12:
        return 0.0
    weighted = sum(
        (2 * index - count + 1) * value
        for index, value in enumerate(numbers)
    )
    gini = weighted / (count * count * mean)
    return max(0.0, min(1.0, gini))


def _participants(frame: PerceptualFrame) -> list[SeatSignal]:
    return sorted(
        (
            signal
            for signal in frame.seats
            if signal.seat in PARTICIPANT_SEATS and signal.active
        ),
        key=lambda signal: signal.seat,
    )


def advance_role_reversal(
    frame: PerceptualFrame,
    state: RoleReversalState,
    dt: float,
    config: RoleReversalConfig | None = None,
) -> tuple[RoleReversalState, RoleReversalDecision]:
    """Advance participant dominance detection and swap handoff by ``dt``."""
    cfg = config or RoleReversalConfig()
    step = _finite("dt", dt)
    if step <= 0.0:
        raise ValueError(f"dt must be positive, got {step!r}")
    participants = _participants(frame)
    weights = [signal.initiations for signal in participants]
    gini = gini_coefficient(weights)

    if state.swap_active:
        pair = state.swap_pair
        assert pair is not None
        if frame.swap_confirmed:
            new_state = RoleReversalState(
                dominance_s=0.0, swap_active=False, swap_pair=None, gini=gini
            )
            decision = RoleReversalDecision(
                liminal_swap=False,
                unblocked=True,
                swap_pair=None,
                gini=gini,
                dominant_seat=None,
                quiet_seat=None,
            )
            return new_state, decision
        new_state = RoleReversalState(
            dominance_s=state.dominance_s,
            swap_active=True,
            swap_pair=pair,
            gini=gini,
        )
        decision = RoleReversalDecision(
            liminal_swap=True,
            unblocked=False,
            swap_pair=pair,
            gini=gini,
            dominant_seat=pair[0],
            quiet_seat=pair[1],
        )
        return new_state, decision

    dominant: SeatSignal | None = None
    quiet: SeatSignal | None = None
    sustained = False
    if len(participants) >= cfg.min_active_seats:
        dominant = max(participants, key=lambda s: (s.initiations, -s.seat))
        quiet = min(participants, key=lambda s: (s.initiations, s.seat))
        sustained = (
            gini >= cfg.gini_threshold
            and dominant.seat != quiet.seat
            and dominant.initiations > quiet.initiations
        )

    dominance_s = state.dominance_s + step if sustained else 0.0
    if sustained and dominance_s >= cfg.dominance_hold_s and dominant is not None and quiet is not None:
        pair = (dominant.seat, quiet.seat)
        new_state = RoleReversalState(
            dominance_s=dominance_s,
            swap_active=True,
            swap_pair=pair,
            gini=gini,
        )
        decision = RoleReversalDecision(
            liminal_swap=True,
            unblocked=False,
            swap_pair=pair,
            gini=gini,
            dominant_seat=dominant.seat,
            quiet_seat=quiet.seat,
        )
        return new_state, decision

    new_state = RoleReversalState(
        dominance_s=dominance_s, swap_active=False, swap_pair=None, gini=gini
    )
    decision = RoleReversalDecision(
        liminal_swap=False,
        unblocked=True,
        swap_pair=None,
        gini=gini,
        dominant_seat=None if dominant is None else dominant.seat,
        quiet_seat=None if quiet is None else quiet.seat,
    )
    return new_state, decision


__all__ = [
    "RoleReversalConfig",
    "RoleReversalDecision",
    "RoleReversalState",
    "advance_role_reversal",
    "gini_coefficient",
]

