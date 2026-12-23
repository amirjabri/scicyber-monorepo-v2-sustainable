"""Tier 1 domain-neutral topology state and participation-ratio math.

The values here describe a spectral substrate without naming any domain entity:
connectivity, effective dimensionality, coherence, novelty and strain.
"""

from __future__ import annotations

from shamanic_engine import participation_ratio

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum


class Regime(StrEnum):
    """The four steering regimes named by the design document."""

    HABIT = "habit"
    METASTABLE = "metastable"
    OPTIMAL = "optimal"
    TURBULENCE = "turbulence"


def _finite(name: str, value: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


@dataclass(frozen=True)
class TopologyState:
    """A frozen view of the substrate the controller reads.

    Attributes:
        lambda_2: Normalised-Laplacian connectivity in ``[0, 2]``. It is carried
            as spectral telemetry; M3 regime classification reads novelty,
            coherence and strain.
        d_eff: Four-dimensional participation ratio in ``[1, 4]``.
        coherence: Alignment in ``[0, 1]``.
        novelty: Departure from repetition in ``[0, 1]``.
        strain: Stress in ``[0, 1]``.
        resonance_window: A domain-neutral high-synergy window flag.
    """

    lambda_2: float = 0.0
    d_eff: float = 1.0
    coherence: float = 1.0
    novelty: float = 0.0
    strain: float = 0.0
    resonance_window: bool = False

    def __post_init__(self) -> None:
        for name, low, high in (
            ("lambda_2", 0.0, 2.0),
            ("d_eff", 1.0, 4.0),
            ("coherence", 0.0, 1.0),
            ("novelty", 0.0, 1.0),
            ("strain", 0.0, 1.0),
        ):
            number = _finite(name, getattr(self, name))
            if not low <= number <= high:
                raise ValueError(
                    f"{name} must be in [{low}, {high}], got {number!r}"
                )
        if not isinstance(self.resonance_window, bool):
            raise TypeError("resonance_window must be a bool")



# participation_ratio lives in Tier 2 shamanic_engine.ceremony and is re-exported above.


__all__ = ["Regime", "TopologyState", "participation_ratio"]
