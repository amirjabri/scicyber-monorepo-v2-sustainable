"""The Singing Circle behavioral analyzer: pure, deterministic window math.

One 16-beat window produces the four live pillars (phase coherence, turn-taking
balance, motif entropy, non-dominance), the fracture/dominance guards, and the
acoustic damping hint. Nothing here reads a clock or a random source: the server
stamps beats and closes windows, so a test can replay a window instantaneously.

Locked wording (matches GDD §8 and the tests): ``phase_coherence`` credits the
**answers** only -- a note's interlock weight divided by the number of notes.
A chain of six notes answered five times therefore scores ``5/6 = 0.833``, not
1.0. Input events are sorted by ``(beat_phase, seat, arrival)`` before analysis,
so arrival order cannot change a metric.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from singing_circle._engine.tribe.config import Circle


@dataclass(frozen=True)
class NoteEvent:
    """One discrete musical event, already stamped by the server beat clock."""

    seat: int
    stone: int
    beat_phase: int


@dataclass(frozen=True)
class Interlock:
    """A call answered by a different seat inside the latency-forgiving window."""

    from_seat: int
    to_seat: int
    gap: int
    complementary: bool
    weight: float


@dataclass(frozen=True)
class DampingHint:
    """Acoustic/trust hint for a seat that spams without leaving space."""

    seat: int
    gain: float
    excess: float


@dataclass(frozen=True)
class WindowMetrics:
    """Everything one window has to say about the circle."""

    notes: int
    active_seats: int
    per_seat: tuple[tuple[int, int], ...]
    stone_counts: tuple[int, int, int, int, int]
    dominance: float
    dominant_seat: int | None
    normalized_dominance: float
    turn_taking_balance: float
    motif_entropy: float
    phase_coherence: float
    rhythmic_lock: float
    interlocks: tuple[Interlock, ...]
    interlock_count: int
    collisions: int
    beat_density: float
    fracture: bool
    habit: bool
    damping: DampingHint | None


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return low if value < low else min(value, high)


def _entropy(counts: list[int]) -> float:
    """Natural Shannon entropy of integer counts."""
    total = sum(counts)
    if total <= 0:
        return 0.0
    total_f = float(total)
    return -math.fsum(
        (count / total_f) * math.log(count / total_f) for count in counts if count > 0
    )


def _normalized_entropy(counts: list[int], categories: int) -> float:
    """Entropy divided by ``ln(categories)``, clamped to ``[0, 1]``."""
    if categories <= 1:
        return 0.0
    return _clamp(_entropy(counts) / math.log(categories))


def _circular_distance(a: int, b: int, window: int) -> int:
    """Smallest cyclic distance between two beat phases."""
    raw = abs(int(a) - int(b)) % window
    return min(raw, window - raw)


class BehavioralAnalyzer:
    """Accumulates note events and scores one 16-beat window.

    Args:
        config: the frozen ``circle`` balance section.
        window_beats: optional override; defaults to ``config.window_beats``.
    """

    def __init__(self, config: Circle, window_beats: int | None = None) -> None:
        self.config = config
        self.window_beats = int(
            window_beats if window_beats is not None else config.window_beats
        )
        if self.window_beats <= 0:
            raise ValueError("window_beats must be positive")
        self._events: list[tuple[NoteEvent, int]] = []
        self._seq = 0

    # -- ingestion ------------------------------------------------------
    def ingest(self, event: NoteEvent) -> None:
        """Append one note. Raises ``ValueError`` for an out-of-range event."""
        if not 0 <= int(event.seat) <= 6:
            raise ValueError("seat must be in 0..6")
        if not 0 <= int(event.stone) <= 4:
            raise ValueError("stone must be in 0..4")
        if not 0 <= int(event.beat_phase) < self.window_beats:
            raise ValueError(f"beat_phase must be in 0..{self.window_beats - 1}")
        self._events.append((event, self._seq))
        self._seq += 1

    def reset(self) -> None:
        """Drop every event; the window is over."""
        self._events.clear()

    def __len__(self) -> int:
        return len(self._events)

    def phase_profile(self) -> dict[int, tuple[int, ...]]:
        """Read-only occupancy of the open window: ``phase -> sorted stones``.

        The autonomous Trickster uses this to place counter-steps in open gaps.
        Both staged-loop commits and legacy notes are already ingested here, so
        one profile sees every voice in the current bar.
        """
        profile: dict[int, list[int]] = {}
        for event, _seq in self._events:
            profile.setdefault(event.beat_phase, []).append(event.stone)
        return {phase: tuple(sorted(stones)) for phase, stones in profile.items()}

    # -- pure scoring ---------------------------------------------------
    def metrics(self) -> WindowMetrics:
        """Score the current window without clearing it."""
        ordered = sorted(
            self._events, key=lambda item: (item[0].beat_phase, item[0].seat, item[1])
        )
        notes = len(ordered)
        cfg = self.config

        per_seat_counts: dict[int, int] = {}
        stone_counts = [0, 0, 0, 0, 0]
        phase_seats: dict[int, set[int]] = {}
        phase_cos: dict[int, float] = {}
        phase_sin: dict[int, float] = {}
        for event, _seq in ordered:
            per_seat_counts[event.seat] = per_seat_counts.get(event.seat, 0) + 1
            stone_counts[event.stone] += 1
            phase_seats.setdefault(event.beat_phase, set()).add(event.seat)
            angle = 2.0 * math.pi * event.beat_phase / self.window_beats
            phase_cos[event.seat] = phase_cos.get(event.seat, 0.0) + math.cos(angle)
            phase_sin[event.seat] = phase_sin.get(event.seat, 0.0) + math.sin(angle)

        active_seats = len(per_seat_counts)
        per_seat = tuple(sorted(per_seat_counts.items()))
        dominance = (
            max(per_seat_counts.values()) / notes if notes and active_seats else 0.0
        )
        dominant_seat: int | None = None
        if notes and active_seats:
            dominant_seat = min(
                per_seat_counts,
                key=lambda seat: (-per_seat_counts[seat], seat),
            )

        if active_seats >= 2:
            share = dominance
            normalized_dominance = _clamp(
                (share - 1.0 / active_seats) / (1.0 - 1.0 / active_seats)
            )
        else:
            normalized_dominance = 0.0

        seat_counts = [count for _seat, count in per_seat]
        turn_taking_balance = (
            _normalized_entropy(seat_counts, active_seats) if active_seats >= 2 else 0.0
        )
        motif_entropy = _normalized_entropy(stone_counts, 5)

        # -- interlocks: each answer credits once ----------------------
        interlocks: list[Interlock] = []
        credited: list[float] = []
        grace_limit = cfg.interlock_gap_max + cfg.interlock_grace_beats
        for note_i, _seq_i in ordered:
            best: tuple[tuple[int, int, int], NoteEvent, int, float] | None = None
            for note_j, seq_j in ordered:
                if note_j is note_i or note_j.seat == note_i.seat:
                    continue
                gap = (note_i.beat_phase - note_j.beat_phase) % self.window_beats
                if gap < cfg.interlock_gap_min or gap > grace_limit:
                    continue
                weight = (
                    1.0
                    if gap <= cfg.interlock_gap_max
                    else cfg.interlock_grace_weight
                )
                key = (gap, note_j.seat, seq_j)
                if best is None or key < best[0]:
                    best = (key, note_j, gap, weight)
            if best is not None:
                _key, note_j, gap, weight = best
                complementary = (
                    (note_i.stone - note_j.stone) % 5 in cfg.complementary_steps
                )
                interlocks.append(
                    Interlock(
                        from_seat=note_j.seat,
                        to_seat=note_i.seat,
                        gap=gap,
                        complementary=complementary,
                        weight=weight,
                    )
                )
                credited.append(weight)
        phase_coherence = _clamp(sum(credited) / notes) if notes else 0.0

        collisions = sum(max(0, len(seats) - 1) for seats in phase_seats.values())
        beat_density = len(phase_seats) / self.window_beats if notes else 0.0
        fracture = beat_density > cfg.fracture_density or collisions > 0

        damping: DampingHint | None = None
        if (
            active_seats >= 2
            and dominance >= cfg.dominance_threshold
            and turn_taking_balance <= cfg.damping_balance_max
        ):
            span = max(1e-9, 1.0 - cfg.dominance_threshold)
            excess = _clamp((dominance - cfg.dominance_threshold) / span)
            gain = max(cfg.damping_min_gain, 1.0 - cfg.damping_depth * excess)
            assert dominant_seat is not None
            damping = DampingHint(seat=dominant_seat, gain=gain, excess=excess)

        rhythmic_lock = 0.0
        if active_seats == 1:
            rhythmic_lock = 1.0
        elif active_seats > 1:
            sum_cos = 0.0
            sum_sin = 0.0
            for seat, count in per_seat_counts.items():
                mean_cos = phase_cos[seat] / count
                mean_sin = phase_sin[seat] / count
                strength = math.hypot(mean_cos, mean_sin)
                if strength > 0.0:
                    sum_cos += mean_cos / strength
                    sum_sin += mean_sin / strength
            rhythmic_lock = _clamp(math.hypot(sum_cos, sum_sin) / active_seats)

        return WindowMetrics(
            notes=notes,
            active_seats=active_seats,
            per_seat=per_seat,
            stone_counts=(
                stone_counts[0],
                stone_counts[1],
                stone_counts[2],
                stone_counts[3],
                stone_counts[4],
            ),
            dominance=dominance,
            dominant_seat=dominant_seat,
            normalized_dominance=normalized_dominance,
            turn_taking_balance=turn_taking_balance,
            motif_entropy=motif_entropy,
            phase_coherence=phase_coherence,
            rhythmic_lock=rhythmic_lock,
            interlocks=tuple(interlocks),
            interlock_count=len(interlocks),
            collisions=collisions,
            beat_density=beat_density,
            fracture=fracture,
            habit=motif_entropy <= cfg.habit_entropy_max,
            damping=damping,
        )

    def close(self) -> WindowMetrics:
        """Score the window and reset it for the next day."""
        metrics = self.metrics()
        self.reset()
        return metrics


__all__ = [
    "BehavioralAnalyzer",
    "DampingHint",
    "Interlock",
    "NoteEvent",
    "WindowMetrics",
]

