"""V1 ceremony contract glue: ceremony types come from Tier 2 ``shamanic_engine``.

The domain-neutral ceremony contracts (``RitualPhase`` / ``PHASE_PRIORITY``, the
seat-role constants, ``SeatSignal``, ``HecdeTelemetry`` and ``PerceptualFrame``)
now live in the Tier 2 ``shamanic_engine.ceremony`` module and are re-exported
here so the vendored V1 engine keeps its historical import surface.  Only the
V1 ``DownwardCue`` -- the daykeeper-specific WebGPU UBO cue payload -- remains
defined in this module.  ``RitualPhase`` is the *same* enum object as
``shamanic_engine.RitualPhase`` so identity checks (``cue.phase is
RitualPhase.X``) keep working.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from shamanic_engine import (
    ENVIRONMENT_SEAT,
    PARTICIPANT_SEATS,
    PHASE_PRIORITY,
    SEAT_COUNT,
    TRICKSTER_SEAT,
    HecdeTelemetry,
    PerceptualFrame,
    RitualPhase,
    SeatRole,
    SeatSignal,
    seat_role,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .glyph_grammar import GlyphGrammarFrame


def _finite(name: str, value: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


@dataclass(frozen=True)
class DownwardCue:
    """Engine output: ritual phase, safety gate and telemetry for the next tier."""

    phase: RitualPhase = RitualPhase.EMERGENCE
    unblocked: bool = True
    trickster_active: bool = False
    ember_dim_factor: float = 1.0
    perceptual_gain: float = 1.0
    mandala_erosion: float = 0.0
    swap_pair: tuple[int, int] | None = None
    honest_gate_passed: bool = True
    lineage_bloom_active: bool = False
    hecde: HecdeTelemetry | None = None
    glyph_grammar: GlyphGrammarFrame | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.phase, RitualPhase):
            raise TypeError("phase must be a RitualPhase")
        for name in (
            "unblocked",
            "trickster_active",
            "honest_gate_passed",
            "lineage_bloom_active",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")
        dim = _finite("ember_dim_factor", self.ember_dim_factor)
        if not 0.0 <= dim <= 1.0:
            raise ValueError("ember_dim_factor must be in [0, 1]")
        gain = _finite("perceptual_gain", self.perceptual_gain)
        if gain < 0.0:
            raise ValueError("perceptual_gain must be non-negative")
        erosion = _finite("mandala_erosion", self.mandala_erosion)
        if not 0.0 <= erosion <= 1.0:
            raise ValueError("mandala_erosion must be in [0, 1]")
        object.__setattr__(self, "ember_dim_factor", dim)
        object.__setattr__(self, "perceptual_gain", gain)
        object.__setattr__(self, "mandala_erosion", erosion)
        if self.swap_pair is not None:
            pair = tuple(self.swap_pair)
            if (
                len(pair) != 2
                or any(not isinstance(v, int) or isinstance(v, bool) for v in pair)
                or pair[0] == pair[1]
                or any(not 0 <= v < SEAT_COUNT for v in pair)
                or any(v == ENVIRONMENT_SEAT for v in pair)
            ):
                raise ValueError("swap_pair must be two distinct non-environment seats")
            object.__setattr__(self, "swap_pair", (pair[0], pair[1]))
        if self.hecde is not None and not isinstance(self.hecde, HecdeTelemetry):
            raise TypeError("hecde must be HecdeTelemetry or None")
        if self.glyph_grammar is not None:
            from .glyph_grammar import GlyphGrammarFrame

            if not isinstance(self.glyph_grammar, GlyphGrammarFrame):
                raise TypeError("glyph_grammar must be GlyphGrammarFrame or None")


__all__ = [
    "ENVIRONMENT_SEAT",
    "PARTICIPANT_SEATS",
    "PHASE_PRIORITY",
    "SEAT_COUNT",
    "TRICKSTER_SEAT",
    "DownwardCue",
    "HecdeTelemetry",
    "PerceptualFrame",
    "RitualPhase",
    "SeatRole",
    "SeatSignal",
    "seat_role",
]
