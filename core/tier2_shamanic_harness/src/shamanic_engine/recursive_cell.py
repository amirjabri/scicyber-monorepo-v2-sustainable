"""Phase 2: Tier 2 recursive multi-scale reasoning cell (pure stdlib).

A ``SwarmCell`` is a frozen deterministic state machine alternating between two
explicit modes:

* ``DIVERGENT`` - evaluators are muted; candidate analogies accumulate freely
  for at least ``r_dwell`` rounds and the cell only measures the marginal
  variable-map diversity of its pool.  It collapses into ``CONVERGENT`` once
  that diversity saturates below ``tau_sat`` or the divergent budget is spent.
* ``CONVERGENT`` - strict local mapping audit: every candidate must re-validate
  through the Tier 0 ``validate_analogical_glyph`` contract; rejected mappings
  raise the concern accumulator.

Recursion is hard-capped at ``MAX_CELL_DEPTH == 2`` (parent -> child ->
grandchild); constructing a deeper cell or spawning past the cap raises.
Parent/child cells exchange ONLY ``CellBoundaryRecord`` (compressed
``AnalogicalGlyph`` tuples, ``ClayTablet`` tuples and a ``ConcernLevel``);
the record has no free-form payload field, so raw transcripts cannot cross a
cell boundary.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import Enum

from glyphlang import (
    AnalogicalGlyph,
    AnalogicalGlyphError,
    ClayTablet,
    validate_analogical_glyph,
)

from shamanic_engine.latent_geometry import normalized_surprise

MAX_CELL_DEPTH = 2
MAX_CELL_GLYPHS = 16
MAX_CELL_TABLETS = 8


class RecursionDepthError(RuntimeError):
    """Raised when a cell attempts to recurse beyond ``MAX_CELL_DEPTH``."""


class ConcernLevel(str, Enum):
    """Categorical concern state driven by the leaky integrator."""

    NOMINAL = "nominal"
    CONCERN = "concern"
    BREACH = "breach"


class CellMode(str, Enum):
    """Explicit two-mode reasoning switch."""

    DIVERGENT = "divergent"
    CONVERGENT = "convergent"


def _clamp01(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return max(0.0, min(1.0, number))


@dataclass(frozen=True, slots=True)
class ConcernAccumulator:
    """Leaky integrator ``c(t+1) = (1 - lam) * c(t) + lam * e(t)``.

    ``e(t)`` fuses the ``GL-HONEST-06`` failure rate, structural centrality
    spikes (broker monopoly pressure) and the optional JEPA surprise score into
    one bounded error signal.
    """

    lam: float = 0.25
    concern_threshold: float = 0.35
    breach_threshold: float = 0.60
    value: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.lam) or not (0.0 < self.lam <= 1.0):
            raise ValueError("lam must be in (0, 1]")
        if not math.isfinite(self.concern_threshold) or not math.isfinite(
            self.breach_threshold
        ):
            raise ValueError("thresholds must be finite")
        if not (0.0 < self.concern_threshold <= self.breach_threshold <= 1.0):
            raise ValueError("thresholds must satisfy 0 < concern <= breach <= 1")
        if not math.isfinite(self.value) or not (0.0 <= self.value <= 1.0):
            raise ValueError("value must be finite in [0, 1]")

    @property
    def level(self) -> ConcernLevel:
        if self.value >= self.breach_threshold:
            return ConcernLevel.BREACH
        if self.value >= self.concern_threshold:
            return ConcernLevel.CONCERN
        return ConcernLevel.NOMINAL

    def _level_floor(self, level: ConcernLevel) -> float:
        if level is ConcernLevel.BREACH:
            return self.breach_threshold
        if level is ConcernLevel.CONCERN:
            return self.concern_threshold
        return 0.0

    def observe(
        self,
        *,
        honest_failures: int = 0,
        honest_total: int = 0,
        centrality_spike: float = 0.0,
        surprise_score: float = 0.0,
    ) -> ConcernAccumulator:
        total = max(0, int(honest_total))
        failures = max(0, int(honest_failures))
        failure_rate = (failures / float(total)) if total > 0 else 0.0
        error = _clamp01(
            0.5 * _clamp01(failure_rate)
            + 0.3 * _clamp01(centrality_spike)
            + 0.2 * normalized_surprise(surprise_score)
        )
        next_value = _clamp01((1.0 - self.lam) * self.value + self.lam * error)
        return ConcernAccumulator(
            lam=self.lam,
            concern_threshold=self.concern_threshold,
            breach_threshold=self.breach_threshold,
            value=round(next_value, 9),
        )

    def raise_to(self, level: ConcernLevel) -> ConcernAccumulator:
        """Fuse a peer cell's categorical concern conservatively (max wins)."""
        if not isinstance(level, ConcernLevel):
            raise TypeError("level must be a ConcernLevel")
        floor = self._level_floor(level)
        if floor <= self.value:
            return self
        return replace(self, value=floor)


@dataclass(frozen=True, slots=True)
class CellObservation:
    """One round of local observations fed into a cell."""

    candidate_glyphs: tuple[AnalogicalGlyph, ...] = ()
    tablets: tuple[ClayTablet, ...] = ()
    honest_failures: int = 0
    honest_total: int = 0
    centrality_spike: float = 0.0
    surprise_score: float = 0.0


@dataclass(frozen=True, slots=True)
class CellBoundaryRecord:
    """The ONLY payload allowed to cross a parent/child cell boundary.

    Carries compressed ``AnalogicalGlyph`` records, ``ClayTablet`` epochs and a
    categorical ``ConcernLevel``; raw transcripts have nowhere to live here.
    """

    glyphs: tuple[AnalogicalGlyph, ...] = ()
    tablets: tuple[ClayTablet, ...] = ()
    concern: ConcernLevel = ConcernLevel.NOMINAL

    def __post_init__(self) -> None:
        if not isinstance(self.concern, ConcernLevel):
            raise TypeError("concern must be a ConcernLevel")
        for index, glyph in enumerate(self.glyphs):
            if not isinstance(glyph, AnalogicalGlyph):
                raise TypeError(f"glyphs[{index}] must be an AnalogicalGlyph")
        for index, tablet in enumerate(self.tablets):
            if not isinstance(tablet, ClayTablet):
                raise TypeError(f"tablets[{index}] must be a ClayTablet")
        if len(self.glyphs) > MAX_CELL_GLYPHS:
            raise ValueError(f"at most {MAX_CELL_GLYPHS} glyphs may cross a boundary")
        if len(self.tablets) > MAX_CELL_TABLETS:
            raise ValueError(f"at most {MAX_CELL_TABLETS} tablets may cross a boundary")


def marginal_variable_map_diversity(glyphs: Sequence[AnalogicalGlyph]) -> float:
    """Fraction of distinct ``(source_var, target_var)`` pairs in a glyph pool."""
    pairs: list[tuple[str, str]] = []
    for glyph in glyphs:
        pairs.extend((str(src), str(dst)) for src, dst in glyph.variable_map)
    if not pairs:
        return 0.0
    distinct = len(set(pairs))
    return round(distinct / float(len(pairs)), 9)


def audit_analogy(glyph: AnalogicalGlyph) -> bool:
    """Strict local mapping audit: re-validate through the Tier 0 contract."""
    if not isinstance(glyph, AnalogicalGlyph):
        return False
    try:
        validate_analogical_glyph(glyph.to_canonical_dict())
    except (AnalogicalGlyphError, TypeError, ValueError):
        return False
    return True


@dataclass(frozen=True, slots=True)
class SwarmCell:
    """One recursive cell of the partnership swarm (hard depth cap 2)."""

    depth: int = 0
    mode: CellMode = CellMode.DIVERGENT
    round_index: int = 0
    divergent_rounds: int = 0
    convergent_rounds: int = 0
    r_dwell: int = 2
    tau_sat: float = 0.15
    max_divergent_rounds: int = 4
    c_dwell: int = 1
    concern: ConcernAccumulator = ConcernAccumulator()
    glyphs: tuple[AnalogicalGlyph, ...] = ()
    tablets: tuple[ClayTablet, ...] = ()
    rejected_mappings: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.depth, bool) or not isinstance(self.depth, int):
            raise TypeError("depth must be an int")
        if not (0 <= self.depth <= MAX_CELL_DEPTH):
            raise ValueError(
                f"depth must be within 0..{MAX_CELL_DEPTH}, got {self.depth}"
            )
        if not isinstance(self.mode, CellMode):
            raise TypeError("mode must be a CellMode")
        if self.r_dwell < 1:
            raise ValueError("r_dwell must be >= 1")
        if self.max_divergent_rounds < self.r_dwell:
            raise ValueError("max_divergent_rounds must be >= r_dwell")
        if not math.isfinite(self.tau_sat) or not (0.0 < self.tau_sat <= 1.0):
            raise ValueError("tau_sat must be in (0, 1]")
        if self.c_dwell < 1:
            raise ValueError("c_dwell must be >= 1")

    @property
    def evaluators_muted(self) -> bool:
        """True while in DIVERGENT mode (local evaluators are muted)."""
        return self.mode is CellMode.DIVERGENT

    @property
    def can_spawn_child(self) -> bool:
        return self.depth < MAX_CELL_DEPTH

    def diversity(self) -> float:
        return marginal_variable_map_diversity(self.glyphs)

    def _merge_glyphs(
        self, incoming: Sequence[AnalogicalGlyph]
    ) -> tuple[AnalogicalGlyph, ...]:
        by_digest: dict[str, AnalogicalGlyph] = {g.digest(): g for g in self.glyphs}
        for glyph in incoming:
            by_digest[glyph.digest()] = glyph
        return tuple(by_digest[d] for d in sorted(by_digest.keys()))[:MAX_CELL_GLYPHS]

    def _merge_tablets(self, incoming: Sequence[ClayTablet]) -> tuple[ClayTablet, ...]:
        by_digest: dict[str, ClayTablet] = {t.digest(): t for t in self.tablets}
        for tablet in incoming:
            by_digest[tablet.digest()] = tablet
        return tuple(by_digest[d] for d in sorted(by_digest.keys()))[-MAX_CELL_TABLETS:]

    def step(self, observation: CellObservation) -> SwarmCell:
        if not isinstance(observation, CellObservation):
            raise TypeError("observation must be a CellObservation")
        candidates = tuple(observation.candidate_glyphs)
        accepted = candidates
        rejected = 0
        if self.mode is CellMode.CONVERGENT:
            accepted = tuple(g for g in candidates if audit_analogy(g))
            rejected = len(candidates) - len(accepted)
        pool = self._merge_glyphs(accepted)
        tablets = self._merge_tablets(observation.tablets)
        concern = self.concern.observe(
            honest_failures=observation.honest_failures + rejected,
            honest_total=observation.honest_total + rejected,
            centrality_spike=observation.centrality_spike,
            surprise_score=observation.surprise_score,
        )
        round_index = self.round_index + 1
        if self.mode is CellMode.DIVERGENT:
            divergent_rounds = self.divergent_rounds + 1
            diversity = marginal_variable_map_diversity(pool)
            saturated = diversity < self.tau_sat
            switched = divergent_rounds >= self.r_dwell and (
                saturated or divergent_rounds >= self.max_divergent_rounds
            )
            return replace(
                self,
                mode=CellMode.CONVERGENT if switched else CellMode.DIVERGENT,
                round_index=round_index,
                divergent_rounds=0 if switched else divergent_rounds,
                convergent_rounds=0,
                concern=concern,
                glyphs=pool,
                tablets=tablets,
                rejected_mappings=self.rejected_mappings + rejected,
            )
        convergent_rounds = self.convergent_rounds + 1
        back_to_divergent = convergent_rounds >= self.c_dwell
        return replace(
            self,
            mode=CellMode.DIVERGENT if back_to_divergent else CellMode.CONVERGENT,
            round_index=round_index,
            divergent_rounds=0,
            convergent_rounds=0 if back_to_divergent else convergent_rounds,
            concern=concern,
            glyphs=pool,
            tablets=tablets,
            rejected_mappings=self.rejected_mappings + rejected,
        )

    def emit(self) -> CellBoundaryRecord:
        """Compress this cell's state for a parent/child boundary crossing."""
        return CellBoundaryRecord(
            glyphs=self.glyphs, tablets=self.tablets, concern=self.concern.level
        )

    def ingest(self, record: CellBoundaryRecord) -> SwarmCell:
        """Absorb a compressed boundary record (never raw transcripts)."""
        if not isinstance(record, CellBoundaryRecord):
            raise TypeError("cells may only ingest CellBoundaryRecord")
        return replace(
            self,
            glyphs=self._merge_glyphs(record.glyphs),
            tablets=self._merge_tablets(record.tablets),
            concern=self.concern.raise_to(record.concern),
        )

    def spawn_child(self) -> SwarmCell:
        """Create the next-scale child cell, hard-guarded by MAX_CELL_DEPTH."""
        if self.depth >= MAX_CELL_DEPTH:
            raise RecursionDepthError(
                f"cell at depth {self.depth} cannot recurse past "
                f"MAX_CELL_DEPTH={MAX_CELL_DEPTH}"
            )
        child = SwarmCell(
            depth=self.depth + 1,
            r_dwell=self.r_dwell,
            tau_sat=self.tau_sat,
            max_divergent_rounds=self.max_divergent_rounds,
            c_dwell=self.c_dwell,
        )
        return child.ingest(self.emit())


__all__ = [
    "MAX_CELL_DEPTH",
    "MAX_CELL_GLYPHS",
    "MAX_CELL_TABLETS",
    "CellBoundaryRecord",
    "CellMode",
    "CellObservation",
    "ConcernAccumulator",
    "ConcernLevel",
    "RecursionDepthError",
    "SwarmCell",
    "audit_analogy",
    "marginal_variable_map_diversity",
]
