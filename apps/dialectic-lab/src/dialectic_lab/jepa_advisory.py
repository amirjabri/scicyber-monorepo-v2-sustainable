"""Tier 3 advisory wiring for the StateJEPA `LatentGeometryPort`.

Feeds `LatentGeometryAssessment.surprise_score` into the Tier 2
`ConcernAccumulator` and `project_analogical_lexicon(latent_assessment=...)`,
and uses `score_candidates` / `pre_screen_candidates` to rank candidate
interventions BEFORE invoking Ouro-1.4B-Thinking or `SandboxGatePort`.

Strictly advisory: pre-screening only orders candidates; every chosen proposal
still passes the fast deterministic `GL-HONEST-06` + `DT-CBF` checks inside
`DualRateWorker`, so nothing here can bypass them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from glyphlang import AnalogicalGlyph
from shamanic_engine import (
    ConcernAccumulator,
    ConcernLevel,
    LatentGeometryAssessment,
    LexiconProjection,
    project_analogical_lexicon,
)


@dataclass(frozen=True, slots=True)
class CandidateScreen:
    """Advisory ranking of candidate actions for one state."""

    ranked: tuple[tuple[int, float], ...]
    best_index: int | None
    best_assessment: LatentGeometryAssessment | None
    concern: ConcernAccumulator
    concern_level: ConcernLevel


class AdvisoryStateJEPAScreen:
    """Thin advisory wrapper over any Tier 2 ``LatentGeometryPort``."""

    def __init__(self, port: Any, *, top_k: int = 3) -> None:
        if not hasattr(port, "encode_and_score") or not hasattr(port, "score_candidates"):
            raise TypeError("port must satisfy the LatentGeometryPort contract")
        self.port = port
        self.top_k = max(1, int(top_k))

    def score_candidates(
        self,
        state_vec: tuple[float, ...],
        candidate_actions: Sequence[tuple[float, ...]],
    ) -> tuple[LatentGeometryAssessment, ...]:
        return tuple(self.port.score_candidates(state_vec, tuple(candidate_actions)))

    def screen_candidates(
        self,
        state_vec: tuple[float, ...],
        candidate_actions: Sequence[tuple[float, ...]],
        concern: ConcernAccumulator,
        *,
        honest_failures: int = 0,
        honest_total: int = 0,
    ) -> CandidateScreen:
        """Rank candidates by ``directed_goal_cost`` and update concern feedback."""
        assessments = self.score_candidates(state_vec, candidate_actions)
        ranked = sorted(
            ((idx, float(a.directed_goal_cost)) for idx, a in enumerate(assessments)),
            key=lambda item: (item[1], item[0]),
        )[: self.top_k]
        best_index = ranked[0][0] if ranked else None
        best = assessments[best_index] if best_index is not None else None
        next_concern = concern
        if best is not None:
            next_concern = concern.observe(
                honest_failures=honest_failures,
                honest_total=honest_total,
                surprise_score=best.surprise_score,
            )
        return CandidateScreen(
            ranked=tuple(ranked),
            best_index=best_index,
            best_assessment=best,
            concern=next_concern,
            concern_level=next_concern.level,
        )

    def assess_transition(
        self,
        state_vec: tuple[float, ...],
        action_vec: tuple[float, ...],
        next_state_vec: tuple[float, ...] | None,
        concern: ConcernAccumulator,
        *,
        honest_failures: int = 0,
        honest_total: int = 0,
    ) -> tuple[LatentGeometryAssessment, ConcernAccumulator]:
        """Score one transition and fold its surprise into the concern integrator."""
        assessment = self.port.encode_and_score(state_vec, action_vec, next_state_vec)
        # A transition past the calibrated surprise threshold counts as an
        # anomalous (failed) observation, so surprise can lift concern alone.
        anomaly = 1 if assessment.is_anomalous else 0
        next_concern = concern.observe(
            honest_failures=honest_failures + anomaly,
            honest_total=honest_total + 1,
            surprise_score=assessment.surprise_score,
        )
        return assessment, next_concern

    def project(
        self,
        analogies: Sequence[AnalogicalGlyph],
        *,
        assessment: LatentGeometryAssessment | None,
        **projection_kwargs: Any,
    ) -> LexiconProjection:
        """Channel-B lexicon projection carrying the advisory manifold drift."""
        return project_analogical_lexicon(
            tuple(analogies),
            latent_assessment=assessment,
            **projection_kwargs,
        )
