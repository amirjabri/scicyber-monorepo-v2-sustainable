"""Minimal Maya day-count labels for the live hub.

The full Tzolk'in/Haab' state is a Tier 2 concern (and is still being built);
the hub only needs deterministic labels for day snapshots and clay tablets.
Day indices here are **0-based days since the epoch**, so index 0 is ``1 Imix``
and index 13 is ``1 Ix`` (the Tzolk'in cycles every 13 tones and every 20 signs).
"""

from __future__ import annotations

TRECENA_DAYS = 13

#: The twenty day-signs of the Tzolk'in, in canonical order.
TZOLKIN_SIGNS: tuple[str, ...] = (
    "Imix",
    "Ik",
    "Akbal",
    "Kan",
    "Chicchan",
    "Cimi",
    "Manik",
    "Lamat",
    "Muluc",
    "Oc",
    "Chuen",
    "Eb",
    "Ben",
    "Ix",
    "Men",
    "Cib",
    "Caban",
    "Etznab",
    "Cauac",
    "Ahau",
)


def tzolkin_label(day_index: int) -> str:
    """Return the Tzolk'in label for a 0-based day index (e.g. ``1 Imix``)."""
    index = int(day_index)
    if index < 0:
        raise ValueError("day_index must be non-negative")
    tone = index % TRECENA_DAYS + 1
    sign = TZOLKIN_SIGNS[index % len(TZOLKIN_SIGNS)]
    return f"{tone} {sign}"


def trecena_start_index(day_index: int) -> int:
    """Return the 0-based index of the first day of the enclosing Trecena."""
    index = int(day_index)
    if index < 0:
        raise ValueError("day_index must be non-negative")
    return index - (index % TRECENA_DAYS)


def trecena_label(day_index: int) -> str:
    """Return the Trecena label for the window containing ``day_index``."""
    start = trecena_start_index(day_index)
    return f"{TZOLKIN_SIGNS[start % len(TZOLKIN_SIGNS)]} Trecena"


__all__ = [
    "TRECENA_DAYS",
    "TZOLKIN_SIGNS",
    "trecena_label",
    "trecena_start_index",
    "tzolkin_label",
]
