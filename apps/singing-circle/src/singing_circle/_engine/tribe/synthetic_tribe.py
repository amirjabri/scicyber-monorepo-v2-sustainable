"""Deterministic synthetic tribe scenarios for Phase-3 grammar verification.

All four scenarios are pure analytic waveforms or deterministic local state:
no wall-clock calls and no global ``random`` usage.  Every generator produces
``PerceptualFrame`` streams and validates an explicit positive ``dt``.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

from .contracts import SEAT_COUNT, PerceptualFrame, SeatSignal

TWO_PI = 2.0 * math.pi


def _finite(name: str, value: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _count(value: int | None, default: int, name: str = "steps") -> int:
    if value is None:
        return default
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _step(value: float) -> float:
    step = _finite("dt", value)
    if step <= 0.0:
        raise ValueError(f"dt must be positive, got {step!r}")
    return step


def _seat(
    seat: int,
    *,
    phase: float,
    frequency_hz: float = 1.0,
    energy: float = 0.5,
    initiations: float = 0.0,
    contour: tuple[float, ...] = (),
    active: bool = True,
) -> SeatSignal:
    return SeatSignal(
        seat=seat,
        phase=phase,
        frequency_hz=frequency_hz,
        energy=energy,
        initiations=initiations,
        contour=contour,
        active=active,
    )


def _frame(
    index: int,
    seats: tuple[SeatSignal, ...],
    *,
    glyph_intent: str = "warn_drought",
    surplus_food: float = 1.0,
    carrying_capacity: float = 1.0,
    control: tuple[float, float] = (0.05, 0.0),
    u_safe: tuple[float, float] = (0.0, 0.0),
    silence_s: float = 0.0,
    ir_sweep: bool = False,
) -> PerceptualFrame:
    return PerceptualFrame(
        seats=seats,
        silence_s=silence_s,
        ir_sweep=ir_sweep,
        carrying_capacity=carrying_capacity,
        surplus_food=surplus_food,
        wayeb=False,
        sealed_artifact=False,
        day_index=index,
        sender="circle",
        target="commons",
        glyph_intent=glyph_intent,
        glyph_tones=(0, 1, 2, 3),
        loom_seed=(index % 251, (index * 7) % 251, (index * 13) % 251),
        novelty_n=0.5,
        attached_tablet_hash=None,
        control=control,
        u_safe=u_safe,
    )


class SyntheticTribeScenario:
    """Base scenario generator with deterministic ``frames``/``stream`` APIs."""

    name = "scenario"
    default_steps = 64

    def __init__(
        self,
        dt: float = 0.25,
        steps: int | None = None,
        *,
        seed: int = 0,
    ) -> None:
        self.dt = _step(dt)
        self.steps = _count(steps, self.default_steps)
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise TypeError("seed must be an integer")
        self.seed = seed

    def frame_at(self, index: int, dt: float | None = None) -> PerceptualFrame:
        """Return the deterministic frame at step ``index``."""
        raise NotImplementedError

    def frames(
        self,
        steps: int | None = None,
        dt: float | None = None,
        *,
        count: int | None = None,
    ) -> tuple[PerceptualFrame, ...]:
        """Return ``steps`` deterministic frames for explicit ``dt > 0``."""
        if count is not None:
            if steps is not None:
                raise ValueError("pass either steps or count, not both")
            steps = count
        total = _count(steps, self.steps)
        step = self.dt if dt is None else _step(dt)
        return tuple(self.frame_at(index, step) for index in range(total))

    def stream(
        self,
        steps: int | None = None,
        dt: float | None = None,
        *,
        count: int | None = None,
    ) -> tuple[PerceptualFrame, ...]:
        """Alias for :meth:`frames`."""
        return self.frames(steps, dt=dt, count=count)

    def iter_frames(
        self,
        steps: int | None = None,
        dt: float | None = None,
        *,
        count: int | None = None,
    ) -> Iterator[PerceptualFrame]:
        """Iterate frames lazily (same deterministic sequence as ``frames``)."""
        return iter(self.frames(steps, dt=dt, count=count))

    generate = frames

    def __iter__(self) -> Iterator[PerceptualFrame]:
        return iter(self.frames())

    def __len__(self) -> int:
        return self.steps

    def __call__(
        self,
        steps: int | None = None,
        dt: float | None = None,
        *,
        count: int | None = None,
    ) -> tuple[PerceptualFrame, ...]:
        return self.frames(steps, dt=dt, count=count)


class Autopilot(SyntheticTribeScenario):
    """Rigid, repetitive, low-entropy pattern with an awake Seat 6."""

    name = "autopilot"
    default_steps = 200

    def frame_at(self, index: int, dt: float | None = None) -> PerceptualFrame:
        if dt is not None:
            _step(dt)
        phase = 0.4
        contour = (1.0, 1.0, 1.0, 1.0)
        seats = tuple(
            _seat(
                seat,
                phase=phase,
                frequency_hz=1.0,
                energy=0.35,
                initiations=1.0 if 1 <= seat <= 5 else 0.0,
                contour=contour,
                active=True,
            )
            for seat in range(SEAT_COUNT)
        )
        return _frame(index, seats, control=(0.05, 0.0))


class Soloist(SyntheticTribeScenario):
    """One participant dominates initiations, triggering LIMINAL_SWAP."""

    name = "soloist"
    default_steps = 64

    def frame_at(self, index: int, dt: float | None = None) -> PerceptualFrame:
        if dt is not None:
            _step(dt)
        contour = (1.0, 0.5, 0.25, 0.5)
        seats = tuple(
            _seat(
                seat,
                phase=0.3,
                frequency_hz=1.0,
                energy=0.5,
                initiations=20.0 if seat == 1 else 0.0,
                contour=contour,
                active=True,
            )
            for seat in range(SEAT_COUNT)
        )
        return _frame(index, seats, control=(0.05, 0.0))


def _hocket_seats(motif: tuple[float, ...]) -> tuple[SeatSignal, ...]:
    signals: list[SeatSignal] = [
        _seat(
            0,
            phase=math.pi / 2.0,
            frequency_hz=1.0,
            energy=1.0,
            initiations=0.0,
            contour=motif,
            active=True,
        )
    ]
    for seat in range(1, 6):
        signals.append(
            _seat(
                seat,
                phase=TWO_PI * float(seat - 1) / 5.0,
                frequency_hz=1.0,
                energy=0.7,
                initiations=1.0,
                contour=motif,
                active=True,
            )
        )
    signals.append(
        _seat(
            6,
            phase=TWO_PI * 5.0 / 6.0,
            frequency_hz=1.0,
            energy=0.5,
            initiations=0.0,
            contour=motif,
            active=True,
        )
    )
    return tuple(signals)


class Hocket(SyntheticTribeScenario):
    """Balanced off-beat hocketing with echoes, bridges and sealed myths."""

    name = "hocket"
    default_steps = 48

    def frame_at(self, index: int, dt: float | None = None) -> PerceptualFrame:
        if dt is not None:
            _step(dt)
        motif = (1.0, 0.75, 0.9, 1.0)
        return _frame(
            index,
            _hocket_seats(motif),
            control=(0.15, 0.05),
        )


class Drought(SyntheticTribeScenario):
    """GL-HONEST-06 / capacity stress forcing DT-CBF fail-closed behavior."""

    name = "drought"
    default_steps = 48

    def frame_at(self, index: int, dt: float | None = None) -> PerceptualFrame:
        if dt is not None:
            _step(dt)
        motif = (1.0, 0.75, 0.9, 1.0)
        return _frame(
            index,
            _hocket_seats(motif),
            glyph_intent="offer_feast",
            surplus_food=0.05,
            carrying_capacity=0.10,
            control=(0.90, 0.20),
            u_safe=(0.0, 0.0),
        )


SCENARIOS: dict[str, type[SyntheticTribeScenario]] = {
    "autopilot": Autopilot,
    "soloist": Soloist,
    "hocket": Hocket,
    "drought": Drought,
}


def scenario_frames(
    name: str,
    *,
    dt: float = 0.25,
    steps: int | None = None,
) -> tuple[PerceptualFrame, ...]:
    """Build frames for a named synthetic scenario."""
    try:
        scenario = SCENARIOS[name.lower()]
    except KeyError as exc:
        raise ValueError(f"unknown scenario {name!r}") from exc
    return scenario(dt=dt, steps=steps).frames()


__all__ = [
    "SCENARIOS",
    "Autopilot",
    "Drought",
    "Hocket",
    "Soloist",
    "SyntheticTribeScenario",
    "scenario_frames",
]
