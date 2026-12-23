"""The server beat clock: pure counters, injected sleeping.

``BeatClock`` contains no time at all. It counts beats and reports which
16-beat ritual window the room is in, so every test can advance it manually
with zero ``time.sleep`` / ``asyncio.sleep``. The only real sleep lives in
:func:`default_sleep`, which production code injects as ``ServerConfig.sleep_fn``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass


async def default_sleep(delay: float) -> None:
    """Default production sleeper. Tests always inject a fake or use manual ticks."""
    await asyncio.sleep(delay)


@dataclass
class BeatClock:
    """A monotone beat counter partitioned into fixed-size ritual windows.

    Attributes:
        beats_per_window: notes per day-window (the GDD's 16-beat circle).
        beat: beats elapsed since the room was created.
    """

    beats_per_window: int = 16
    beat: int = 0

    def __post_init__(self) -> None:
        if self.beats_per_window <= 0:
            raise ValueError("beats_per_window must be positive")
        if self.beat < 0:
            raise ValueError("beat must be non-negative")

    @property
    def phase(self) -> int:
        """The beat phase inside the current window (``0..beats_per_window-1``)."""
        return self.beat % self.beats_per_window

    @property
    def window(self) -> int:
        """The number of the current ritual window (0-based)."""
        return self.beat // self.beats_per_window

    def advance(self, beats: int = 1) -> int:
        """Advance the clock and return how many windows were closed.

        Args:
            beats: non-negative number of beats to advance.

        Returns:
            The number of window boundaries crossed, so the caller knows how
            many day-snapshots to emit.

        Raises:
            ValueError: if ``beats`` is negative.
        """
        if beats < 0:
            raise ValueError("beats must be non-negative")
        before = self.beat // self.beats_per_window
        self.beat += int(beats)
        after = self.beat // self.beats_per_window
        return after - before


__all__ = ["BeatClock", "default_sleep"]
