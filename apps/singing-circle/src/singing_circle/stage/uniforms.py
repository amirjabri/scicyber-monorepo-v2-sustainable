"""Stage uniform, score, trust, seat and ancestor packing (pure stdlib).

``StageUniforms`` is exactly seven ``vec4<f32>`` members (112 bytes, 16-byte
aligned std140), shared by all four WGSL passes.
"""

from __future__ import annotations

import math
import struct
import time
from collections.abc import Sequence
from dataclasses import dataclass

from .net import RoomView

STAGE_UNIFORM_BYTES = 112
SCORE_ROWS = 56
TRUST_SIZE = 49
SEAT_ROWS = 8
SEAT_COUNT = 7
ANCESTOR_SIZE = 16
FOLD_THRESHOLDS = (0.40, 0.70, 0.85)
REGIMES = {"habit": 0.0, "metastable": 1.0, "optimal": 2.0, "turbulence": 3.0}
SEAT_BIOMES = (
    "river_clay",
    "brine_flats",
    "oak_ridge",
    "river_clay",
    "brine_flats",
    "oak_ridge",
    "oak_ridge",
)
VALLEY_ID = {"river_clay": 0.0, "brine_flats": 1.0, "oak_ridge": 2.0}


def fold_for(bloom: float) -> float:
    """Map bloom to the GDD looms: 2 / 4 / 8 / 12."""
    value = float(bloom)
    if value < FOLD_THRESHOLDS[0]:
        return 2.0
    if value < FOLD_THRESHOLDS[1]:
        return 4.0
    if value < FOLD_THRESHOLDS[2]:
        return 8.0
    return 12.0


def regime_id(name: str) -> float:
    return REGIMES.get(str(name), 1.0)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _fft4(values: Sequence[float]) -> tuple[float, float, float, float]:
    levels = [
        max(0.0, min(1.0, float(value))) if math.isfinite(float(value)) else 0.0
        for value in values
    ][:4]
    levels += [0.0] * (4 - len(levels))
    return (levels[0], levels[1], levels[2], levels[3])


def _vec4(values: Sequence[float]) -> bytes:
    return struct.pack("<4f", *(float(value) for value in values))


@dataclass(frozen=True)
class StageUniforms:
    """Seven vec4 rows, in declaration order ``u0..u6``."""

    u0: tuple[float, float, float, float]
    u1: tuple[float, float, float, float]
    u2: tuple[float, float, float, float]
    u3: tuple[float, float, float, float]
    u4: tuple[float, float, float, float]
    u5: tuple[float, float, float, float]
    u6: tuple[float, float, float, float]

    def flatten(self) -> tuple[float, ...]:
        return self.u0 + self.u1 + self.u2 + self.u3 + self.u4 + self.u5 + self.u6

    def pack(self) -> bytes:
        data = struct.pack("<28f", *self.flatten())
        assert len(data) == STAGE_UNIFORM_BYTES
        return data


@dataclass(frozen=True)
class PackedStage:
    """GPU-ready bytes for one frame."""

    uniforms: bytes
    score_steps: bytes
    trust_mat: bytes
    seats_buf: bytes
    ancestor_tex: bytes
    has_ancestor: bool


class StagePacker:
    """Fold one ``RoomView`` plus the FFT bands into GPU-ready bytes."""

    def pack(
        self,
        view: RoomView,
        fft: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
        *,
        time_s: float,
        dt: float,
        width: float,
        height: float,
        render_scale: float = 0.67,
        zoom_phase: float = 0.0,
        beat_phase: float | None = None,
        now: float | None = None,
    ) -> PackedStage:
        current = time.monotonic() if now is None else now
        health = {name: eco for name, eco, _surplus in view.biomes}
        beat = float(view.beat % 16) if beat_phase is None else float(beat_phase)
        ancestor = view.ancestor
        has_ancestor = bool(ancestor) and len(ancestor or ()) == ANCESTOR_SIZE
        if has_ancestor and ancestor is not None:
            has_ancestor = all(len(row) == ANCESTOR_SIZE for row in ancestor)
        uniforms = StageUniforms(
            (float(time_s), float(dt), float(width), float(height)),
            (
                _clamp01(view.alpha),
                max(1.0, min(4.0, float(view.d_eff))),
                fold_for(view.bloom),
                regime_id(view.regime),
            ),
            (
                _clamp01(view.clash),
                _clamp01(view.harmony),
                float(view.covenants),
                1.0 if view.wayeb else 0.0,
            ),
            (
                beat,
                float(zoom_phase),
                max(-1.0, min(1.0, float(view.velocity))),
                1.0 if has_ancestor else 0.0,
            ),
            _fft4(fft),
            (
                _clamp01(health.get("river_clay", 0.0)),
                _clamp01(health.get("brine_flats", 0.0)),
                _clamp01(health.get("oak_ridge", 0.0)),
                view.connected_seats() / SEAT_COUNT,
            ),
            (
                view.trickster_pulse(current),
                view.covenant_bloom(current),
                1.0 if view.fracture else 0.0,
                max(0.25, min(1.0, float(render_scale))),
            ),
        )
        return PackedStage(
            uniforms=uniforms.pack(),
            score_steps=self._score(view),
            trust_mat=self._trust(view),
            seats_buf=self._seats(view),
            ancestor_tex=self._ancestor(ancestor),
            has_ancestor=has_ancestor,
        )

    def _score(self, view: RoomView) -> bytes:
        rows: list[tuple[float, float, float, float]] = [(0.0, 0.0, 0.0, 0.0)] * SCORE_ROWS
        for index, (seat, phase, stone) in enumerate(view.score[:SCORE_ROWS]):
            rows[index] = (float(seat), float(phase), float(stone), 1.0)
        return b"".join(_vec4(row) for row in rows)

    def _trust(self, view: RoomView) -> bytes:
        matrix = [
            [0.0 if row == col else 0.5 for col in range(SEAT_COUNT)]
            for row in range(SEAT_COUNT)
        ]
        for left, right, weight in view.edges:
            if 0 <= left < SEAT_COUNT and 0 <= right < SEAT_COUNT:
                matrix[left][right] = _clamp01(weight)
                matrix[right][left] = _clamp01(weight)
        return struct.pack(
            f"<{TRUST_SIZE}f", *(value for row in matrix for value in row)
        )

    def _seats(self, view: RoomView) -> bytes:
        by_seat = {seat: (connected, notes) for seat, connected, notes in view.seats}
        auto = view.auto_trickster()
        rows: list[tuple[float, float, float, float]] = []
        for seat in range(SEAT_COUNT):
            connected, notes = by_seat.get(seat, (False, 0))
            rows.append(
                (
                    1.0 if connected else 0.0,
                    VALLEY_ID[SEAT_BIOMES[seat]],
                    float(notes),
                    1.0 if seat == 6 and auto else 0.0,
                )
            )
        left, right, weight = view.weakest_cut
        rows.append(
            (
                float(-1 if left is None else left),
                float(-1 if right is None else right),
                _clamp01(weight),
                1.0,
            )
        )
        return b"".join(_vec4(row) for row in rows)

    def _ancestor(self, grid: tuple[tuple[int, ...], ...] | None) -> bytes:
        if not grid or len(grid) != ANCESTOR_SIZE:
            return bytes(ANCESTOR_SIZE * ANCESTOR_SIZE)
        values: list[int] = []
        for row in grid:
            if len(row) != ANCESTOR_SIZE:
                return bytes(ANCESTOR_SIZE * ANCESTOR_SIZE)
            values.extend(max(0, min(255, int(value))) for value in row)
        return bytes(values)

__all__ = [
    "ANCESTOR_SIZE",
    "FOLD_THRESHOLDS",
    "SCORE_ROWS",
    "SEAT_ROWS",
    "STAGE_UNIFORM_BYTES",
    "TRUST_SIZE",
    "PackedStage",
    "StagePacker",
    "StageUniforms",
    "fold_for",
    "regime_id",
]
