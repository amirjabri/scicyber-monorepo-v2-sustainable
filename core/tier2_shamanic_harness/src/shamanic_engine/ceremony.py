"""Tier 2 ceremony contracts: ritual phases, seat signals, perceptual frames and the arc FSM.

Pure standard library only (frozen V1 ceremony layer lifted from the Daykeeper
singing-circle contracts).  Every dynamical step takes an explicit positive
``dt``; no wall-clock or random calls appear here.

Seat-0 convention (two conventions coexist by design -- do not "align" them)
-----------------------------------------------------------------------------
* **Ceremony contracts (this module).**  ``ENVIRONMENT_SEAT = 0``,
  ``PARTICIPANT_SEATS = (1, 2, 3, 4, 5)``, ``TRICKSTER_SEAT = 6``.  This matches
  ``shamanic_engine.circle7_preset()`` (``seat_0`` = non-player ``SUBSTRATE``) and
  is what ``PerceptualFrame`` / ``SeatSignal`` and the synthetic ceremony
  scenarios use.
* **apps/singing-circle world room.**  ``world/rooms.py`` uses ``SEAT_LAYOUT``
  with ``seat_0 = ("river_clay", "valley")``: ``seat_0`` is a *playable valley
  human seat* (seat 6 is the playable/auto trickster) and the room allocator
  must NOT feed ``circle7_preset()`` into its seat mapping.  The live room never
  builds ``PerceptualFrame`` objects, so the two conventions never meet at
  runtime.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

SEAT_COUNT = 7
ENVIRONMENT_SEAT = 0
TRICKSTER_SEAT = 6
PARTICIPANT_SEATS: tuple[int, ...] = (1, 2, 3, 4, 5)


class RitualPhase(StrEnum):
    """Ritual phase FSM values, ordered by strict priority (highest first)."""

    RETURN_CADENCE = "return_cadence"
    EMBER_STILLNESS = "ember_stillness"
    UNMAKING = "unmaking"
    LIMINAL_SWAP = "liminal_swap"
    DRIVING = "driving"
    EMERGENCE = "emergence"


#: Strict phase priority: earlier entries dominate later ones.
PHASE_PRIORITY: tuple[RitualPhase, ...] = (
    RitualPhase.RETURN_CADENCE,
    RitualPhase.EMBER_STILLNESS,
    RitualPhase.UNMAKING,
    RitualPhase.LIMINAL_SWAP,
    RitualPhase.DRIVING,
    RitualPhase.EMERGENCE,
)


class SeatRole(StrEnum):
    """Fixed seven-seat ceremony topology roles."""

    ENVIRONMENT = "environment"
    PARTICIPANT = "participant"
    TRICKSTER = "trickster"


def seat_role(seat: int) -> SeatRole:
    """Return the ceremony-contract role for ``seat`` in ``0..6``."""
    if seat == ENVIRONMENT_SEAT:
        return SeatRole.ENVIRONMENT
    if seat == TRICKSTER_SEAT:
        return SeatRole.TRICKSTER
    if 1 <= seat <= 5:
        return SeatRole.PARTICIPANT
    raise ValueError(f"seat must be in 0..6, got {seat!r}")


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


def _pair(name: str, values: Sequence[float]) -> tuple[float, float]:
    items = tuple(_finite(f"{name}[{i}]", value) for i, value in enumerate(values))
    if len(items) != 2:
        raise ValueError(f"{name} must have exactly two components")
    return (items[0], items[1])


def _triple(name: str, values: Sequence[float]) -> tuple[float, float, float]:
    items = tuple(_finite(f"{name}[{i}]", value) for i, value in enumerate(values))
    if len(items) != 3:
        raise ValueError(f"{name} must have exactly three components")
    return (items[0], items[1], items[2])


@dataclass(frozen=True)
class SeatSignal:
    """One seat's contribution to a perceptual frame."""

    seat: int
    phase: float = 0.0
    frequency_hz: float = 1.0
    energy: float = 0.0
    initiations: float = 0.0
    contour: tuple[float, ...] = ()
    active: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.seat, int) or isinstance(self.seat, bool):
            raise TypeError("seat must be an integer")
        seat_role(self.seat)
        object.__setattr__(self, "phase", _finite("phase", self.phase))
        frequency = _finite("frequency_hz", self.frequency_hz)
        if frequency <= 0.0:
            raise ValueError("frequency_hz must be positive")
        object.__setattr__(self, "frequency_hz", frequency)
        energy = _finite("energy", self.energy)
        if energy < 0.0:
            raise ValueError("energy must be non-negative")
        object.__setattr__(self, "energy", energy)
        initiations = _finite("initiations", self.initiations)
        if initiations < 0.0:
            raise ValueError("initiations must be non-negative")
        object.__setattr__(self, "initiations", initiations)
        contour = tuple(
            _finite(f"contour[{i}]", value) for i, value in enumerate(self.contour)
        )
        object.__setattr__(self, "contour", contour)
        if not isinstance(self.active, bool):
            raise TypeError("active must be a bool")


@dataclass(frozen=True)
class HecdeTelemetry:
    """Observable summary of one Phase-1 HECDE bridge step."""

    ftle: float = 0.0
    b_param: float = 0.2
    cbf_min_slack: float = 0.0
    cbf_intervened: bool = False
    susceptibility_gain: float = 1.0
    attractor_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tangent_xyz: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def __post_init__(self) -> None:
        for name in ("ftle", "b_param", "cbf_min_slack", "susceptibility_gain"):
            object.__setattr__(self, name, _finite(name, getattr(self, name)))
        if not isinstance(self.cbf_intervened, bool):
            raise TypeError("cbf_intervened must be a bool")
        object.__setattr__(self, "attractor_xyz", _triple("attractor_xyz", self.attractor_xyz))
        object.__setattr__(self, "tangent_xyz", _triple("tangent_xyz", self.tangent_xyz))


@dataclass(frozen=True)
class PerceptualFrame:
    """One deterministic input frame for the ceremony engine."""

    seats: tuple[SeatSignal, ...] = ()
    silence_s: float = 0.0
    swap_confirmed: bool = False
    ir_sweep: bool = False
    carrying_capacity: float = 1.0
    surplus_food: float = 1.0
    wayeb: bool = False
    sealed_artifact: bool = False
    day_index: int = 0
    sender: str = "circle"
    target: str = "commons"
    glyph_intent: str = "warn_drought"
    glyph_tones: tuple[int, ...] = (0, 1, 2, 3)
    loom_seed: tuple[int, int, int] = (0, 0, 0)
    novelty_n: float = 0.0
    attached_tablet_hash: str | None = None
    control: tuple[float, float] = (0.0, 0.0)
    u_safe: tuple[float, float] = (0.0, 0.0)
    drive: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        signals = tuple(self.seats)
        if any(not isinstance(signal, SeatSignal) for signal in signals):
            raise TypeError("seats must contain SeatSignal values")
        seats = [signal.seat for signal in signals]
        if len(set(seats)) != len(seats):
            raise ValueError("seats must have unique seat indices")
        object.__setattr__(self, "seats", signals)
        silence = _finite("silence_s", self.silence_s)
        if silence < 0.0:
            raise ValueError("silence_s must be non-negative")
        object.__setattr__(self, "silence_s", silence)
        for name in ("swap_confirmed", "ir_sweep", "wayeb", "sealed_artifact"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")
        capacity = _finite("carrying_capacity", self.carrying_capacity)
        if capacity < 0.0:
            raise ValueError("carrying_capacity must be non-negative")
        object.__setattr__(self, "carrying_capacity", capacity)
        object.__setattr__(self, "surplus_food", _finite("surplus_food", self.surplus_food))
        if (
            not isinstance(self.day_index, int)
            or isinstance(self.day_index, bool)
            or self.day_index < 0
        ):
            raise ValueError("day_index must be a non-negative integer")
        if not isinstance(self.sender, str) or not self.sender:
            raise ValueError("sender must be a non-empty string")
        if not isinstance(self.target, str) or not self.target:
            raise ValueError("target must be a non-empty string")
        if not isinstance(self.glyph_intent, str) or not self.glyph_intent:
            raise ValueError("glyph_intent must be a non-empty string")
        tones = tuple(self.glyph_tones)
        if any(not isinstance(tone, int) or isinstance(tone, bool) for tone in tones):
            raise TypeError("glyph_tones must be integers")
        object.__setattr__(self, "glyph_tones", tones)
        seed = tuple(self.loom_seed)
        if len(seed) != 3 or any(
            not isinstance(value, int) or isinstance(value, bool) for value in seed
        ):
            raise ValueError("loom_seed must be three integers")
        object.__setattr__(self, "loom_seed", (seed[0], seed[1], seed[2]))
        object.__setattr__(self, "novelty_n", _finite("novelty_n", self.novelty_n))
        if self.attached_tablet_hash is not None and not isinstance(
            self.attached_tablet_hash, str
        ):
            raise TypeError("attached_tablet_hash must be a string or None")
        object.__setattr__(self, "control", _pair("control", self.control))
        object.__setattr__(self, "u_safe", _pair("u_safe", self.u_safe))
        drive = tuple(
            _finite(f"drive[{i}]", value) for i, value in enumerate(self.drive)
        )
        object.__setattr__(self, "drive", drive)


# -- ceremony arc FSM (V1 ``ritual_arc``; renamed so the type names do not clash
#    with the existing ``shamanic_engine.engine.RitualArcState`` loop state) ----


@dataclass(frozen=True)
class CeremonyArcConfig:
    """Frozen defaults for the ceremony cadence and stillness arc."""

    driving_min_hz: float = 3.5
    driving_max_hz: float = 7.0
    driving_hold_s: float = 0.5
    return_after_s: float = 2.0
    resting_hz: float = 1.0
    return_tau: float = 0.5
    settle_tol: float = 0.05
    stillness_threshold_s: float = 3.0
    ember_dim_target: float = 0.35
    ember_perceptual_gain_target: float = 1.25
    ember_ramp_tau: float = 0.5

    def __post_init__(self) -> None:
        names = (
            "driving_min_hz", "driving_max_hz", "driving_hold_s", "return_after_s",
            "resting_hz", "return_tau", "settle_tol", "stillness_threshold_s",
            "ember_dim_target", "ember_perceptual_gain_target", "ember_ramp_tau",
        )
        for name in names:
            object.__setattr__(self, name, _finite(name, getattr(self, name)))
        if self.driving_min_hz <= 0.0 or self.driving_min_hz >= self.driving_max_hz:
            raise ValueError("require 0 < driving_min_hz < driving_max_hz")
        if self.driving_hold_s < 0.0 or self.return_after_s < self.driving_hold_s:
            raise ValueError("require 0 <= driving_hold_s <= return_after_s")
        if self.resting_hz <= 0.0 or self.return_tau <= 0.0:
            raise ValueError("resting_hz and return_tau must be positive")
        if self.settle_tol < 0.0 or self.stillness_threshold_s < 0.0:
            raise ValueError("settle_tol and stillness_threshold_s must be non-negative")
        if not 0.0 <= self.ember_dim_target <= 1.0:
            raise ValueError("ember_dim_target must be in [0, 1]")
        if self.ember_perceptual_gain_target <= 0.0 or self.ember_ramp_tau <= 0.0:
            raise ValueError("ember gain target and ramp tau must be positive")


@dataclass(frozen=True)
class CeremonyArcState:
    """Pure state carried between ceremony arc steps."""

    driving_s: float = 0.0
    return_active: bool = False
    cadence_hz: float = 1.0
    ember_dim_factor: float = 1.0
    perceptual_gain: float = 1.0
    silence_s: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "driving_s", "cadence_hz", "ember_dim_factor",
            "perceptual_gain", "silence_s",
        ):
            object.__setattr__(self, name, _finite(name, getattr(self, name)))
        if not isinstance(self.return_active, bool):
            raise TypeError("return_active must be a bool")
        if self.driving_s < 0.0 or self.cadence_hz <= 0.0 or self.silence_s < 0.0:
            raise ValueError("driving_s/silence_s must be non-negative; cadence_hz positive")
        if not 0.0 <= self.ember_dim_factor <= 1.0:
            raise ValueError("ember_dim_factor must be in [0, 1]")
        if self.perceptual_gain < 0.0:
            raise ValueError("perceptual_gain must be non-negative")


@dataclass(frozen=True)
class CeremonyArcDecision:
    """Triggers and effective factors emitted for the current ceremony step."""

    driving: bool
    return_cadence: bool
    ember_stillness: bool
    cadence_hz: float
    ember_dim_factor: float
    perceptual_gain: float
    override_trickster: bool

    def __post_init__(self) -> None:
        for name in ("driving", "return_cadence", "ember_stillness", "override_trickster"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")
        object.__setattr__(self, "cadence_hz", _finite("cadence_hz", self.cadence_hz))
        object.__setattr__(
            self, "ember_dim_factor", _finite("ember_dim_factor", self.ember_dim_factor)
        )
        object.__setattr__(
            self, "perceptual_gain", _finite("perceptual_gain", self.perceptual_gain)
        )


def _observed_frequency(frame: PerceptualFrame) -> float:
    frequencies = [
        signal.frequency_hz
        for signal in frame.seats
        if signal.seat != ENVIRONMENT_SEAT and signal.active
    ]
    if not frequencies:
        return 0.0
    return sum(frequencies) / len(frequencies)


def advance_ceremony_arc(
    frame: PerceptualFrame,
    state: CeremonyArcState,
    dt: float,
    config: CeremonyArcConfig | None = None,
) -> tuple[CeremonyArcState, CeremonyArcDecision]:
    """Advance the ceremony clock by an explicit positive ``dt`` (pure)."""
    cfg = config or CeremonyArcConfig()
    step = _finite("dt", dt)
    if step <= 0.0:
        raise ValueError(f"dt must be positive, got {step!r}")
    observed = _observed_frequency(frame)
    driving_detected = cfg.driving_min_hz <= observed <= cfg.driving_max_hz

    driving_s = state.driving_s
    return_active = state.return_active
    cadence = state.cadence_hz
    return_cadence = False
    driving_trigger = False
    if return_active:
        cadence = cfg.resting_hz + (cadence - cfg.resting_hz) * math.exp(
            -step / cfg.return_tau
        )
        driving_s = 0.0
        return_cadence = True
        if abs(cadence - cfg.resting_hz) <= cfg.settle_tol:
            cadence = cfg.resting_hz
            return_active = False
    else:
        driving_s = state.driving_s + step if driving_detected else 0.0
        if driving_s >= cfg.return_after_s:
            return_active = True
            cadence = observed if observed > 0.0 else cfg.resting_hz
            return_cadence = True
            driving_s = 0.0
        else:
            driving_trigger = driving_s >= cfg.driving_hold_s

    ember_active = frame.silence_s >= cfg.stillness_threshold_s
    alpha = 1.0 - math.exp(-step / cfg.ember_ramp_tau)
    dim_target = cfg.ember_dim_target if ember_active else 1.0
    gain_target = cfg.ember_perceptual_gain_target if ember_active else 1.0
    ember_dim = _clamp(
        state.ember_dim_factor + (dim_target - state.ember_dim_factor) * alpha,
        0.0,
        1.0,
    )
    gain_ceiling = max(1.0, cfg.ember_perceptual_gain_target)
    perceptual_gain = _clamp(
        state.perceptual_gain + (gain_target - state.perceptual_gain) * alpha,
        0.0,
        gain_ceiling,
    )
    override_trickster = return_cadence or ember_active
    new_state = CeremonyArcState(
        driving_s=driving_s,
        return_active=return_active,
        cadence_hz=cadence,
        ember_dim_factor=ember_dim,
        perceptual_gain=perceptual_gain,
        silence_s=frame.silence_s,
    )
    decision = CeremonyArcDecision(
        driving=driving_trigger,
        return_cadence=return_cadence,
        ember_stillness=ember_active,
        cadence_hz=cadence,
        ember_dim_factor=ember_dim,
        perceptual_gain=perceptual_gain,
        override_trickster=override_trickster,
    )
    return new_state, decision


def participation_ratio(vec4: Sequence[float]) -> float:
    """Return the four-dimensional participation ratio of ``vec4``.

    The ratio is ``(sum(v_i^2)^2) / sum(v_i^4)``, which lies in ``[1, 4]``.
    An all-zero vector returns ``1.0`` because it participates in no direction;
    the computation normalises by the largest magnitude first so very large or
    very small inputs do not overflow or underflow.
    """
    if len(vec4) != 4:
        raise ValueError("participation_ratio requires exactly four components")
    values = [float(value) for value in vec4]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("participation_ratio requires finite components")
    scale = max(abs(value) for value in values)
    if scale == 0.0:
        return 1.0
    scaled = [value / scale for value in values]
    squares = [value * value for value in scaled]
    total = math.fsum(squares)
    if total <= 0.0:
        return 1.0
    fourth = math.fsum(square * square for square in squares)
    if fourth <= 0.0:
        return 1.0
    ratio = (total * total) / fourth
    return min(4.0, max(1.0, ratio))


__all__ = [
    "ENVIRONMENT_SEAT",
    "PARTICIPANT_SEATS",
    "PHASE_PRIORITY",
    "SEAT_COUNT",
    "TRICKSTER_SEAT",
    "CeremonyArcConfig",
    "CeremonyArcDecision",
    "CeremonyArcState",
    "HecdeTelemetry",
    "PerceptualFrame",
    "RitualPhase",
    "SeatRole",
    "SeatSignal",
    "advance_ceremony_arc",
    "participation_ratio",
    "seat_role",
]
