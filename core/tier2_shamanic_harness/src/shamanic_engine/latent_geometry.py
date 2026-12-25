"""Phase 2: Tier 2 JEPA latent-geometry port seam (pure stdlib).

Neural models propose; deterministic mathematics admits.  Any external
world-model (StateJEPA, dream rollout, Ouro steering) crosses this seam as a
pure-stdlib ``LatentGeometryPort`` returning the frozen
``LatentGeometryAssessment`` record; nothing here mutates actuators, ledgers,
DT-CBF floors or evaluators.

The only shipped implementation is ``NullLatentGeometryPort`` (zero surprise,
neutral cost, origin manifold, never anomalous), so Tier 2 stays runnable with
zero ML dependencies and bit-identical behaviour across hash seeds.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from glyphlang import canonical_sha256

NULL_MODEL_DIGEST = canonical_sha256(
    {"kind": "null_latent_geometry_port", "version": 1}
)


def _finite(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def normalized_surprise(surprise_score: float) -> float:
    """Smoothly saturate a non-negative surprise score into ``[0, 1)``.

    ``s / (1 + s)`` is monotone, finite for every finite input, maps ``0 -> 0``
    and never reaches 1.0, which keeps visual heat elevation bounded.
    """
    value = max(0.0, _finite(surprise_score, 0.0))
    return value / (1.0 + value)


def _clean_vector(values: Sequence[float], name: str) -> tuple[float, ...]:
    if not isinstance(values, (tuple, list)):
        raise TypeError(f"{name} must be a tuple or list of floats")
    cleaned: list[float] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name}[{index}] must be a real number")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name}[{index}] must be finite")
        cleaned.append(number)
    return tuple(cleaned)


@dataclass(frozen=True, slots=True)
class LatentGeometryAssessment:
    """Frozen latent-geometry read-out (advisory only; never actuator authority)."""

    surprise_score: float
    directed_goal_cost: float
    manifold_x: float
    manifold_y: float
    is_anomalous: bool
    model_digest: str
    #: Phase 6: optional per-node surprise attribution ``(node_id, surprise)``.
    node_surprises: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        for field_name in (
            "surprise_score",
            "directed_goal_cost",
            "manifold_x",
            "manifold_y",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{field_name} must be a real number")
            if not math.isfinite(float(value)):
                raise ValueError(f"{field_name} must be finite")
        if not isinstance(self.is_anomalous, bool):
            raise TypeError("is_anomalous must be a bool")
        if not isinstance(self.model_digest, str):
            raise TypeError("model_digest must be a string")
        node_surprises = self.node_surprises
        if not isinstance(node_surprises, tuple):
            raise TypeError("node_surprises must be a tuple of (node_id, surprise)")
        for index, entry in enumerate(node_surprises):
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise TypeError(
                    f"node_surprises[{index}] must be a (node_id, surprise) tuple"
                )
            node_id, surprise = entry
            if not isinstance(node_id, str) or not node_id.strip():
                raise ValueError(f"node_surprises[{index}][0] must be a non-empty str")
            if isinstance(surprise, bool) or not isinstance(surprise, (int, float)):
                raise TypeError(f"node_surprises[{index}][1] must be a real number")
            if not math.isfinite(float(surprise)):
                raise ValueError(f"node_surprises[{index}][1] must be finite")
            if float(surprise) < 0.0:
                raise ValueError(f"node_surprises[{index}][1] must be non-negative")


@runtime_checkable
class LatentGeometryPort(Protocol):
    """Tier-2 seam for any advisory latent-world-model scorer."""

    def encode_and_score(
        self,
        state_vec: tuple[float, ...],
        action_vec: tuple[float, ...],
        next_state_vec: tuple[float, ...] | None = None,
    ) -> LatentGeometryAssessment:
        """Score one (state, action[, next_state]) transition."""

    def score_candidates(
        self,
        state_vec: tuple[float, ...],
        candidate_actions: tuple[tuple[float, ...], ...],
    ) -> tuple[LatentGeometryAssessment, ...]:
        """Score every candidate action from the same state."""


@dataclass(frozen=True, slots=True)
class NullLatentGeometryPort:
    """Deterministic no-op port: zero surprise, neutral cost, origin manifold."""

    model_digest: str = NULL_MODEL_DIGEST

    def encode_and_score(
        self,
        state_vec: tuple[float, ...],
        action_vec: tuple[float, ...],
        next_state_vec: tuple[float, ...] | None = None,
    ) -> LatentGeometryAssessment:
        _clean_vector(state_vec, "state_vec")
        _clean_vector(action_vec, "action_vec")
        if next_state_vec is not None:
            _clean_vector(next_state_vec, "next_state_vec")
        return LatentGeometryAssessment(
            surprise_score=0.0,
            directed_goal_cost=0.0,
            manifold_x=0.0,
            manifold_y=0.0,
            is_anomalous=False,
            model_digest=self.model_digest,
        )

    def score_candidates(
        self,
        state_vec: tuple[float, ...],
        candidate_actions: tuple[tuple[float, ...], ...],
    ) -> tuple[LatentGeometryAssessment, ...]:
        state = _clean_vector(state_vec, "state_vec")
        return tuple(
            self.encode_and_score(state, tuple(action)) for action in candidate_actions
        )


__all__ = [
    "NULL_MODEL_DIGEST",
    "LatentGeometryAssessment",
    "LatentGeometryPort",
    "NullLatentGeometryPort",
    "normalized_surprise",
]
