"""Phase 6: universal dimensionless graph schema (pure stdlib, permutation-invariant).

Any Tier 3 domain simulator (sustainability bench, confederacy-sim, singing-circle)
lifts its telemetry into a ``CyberneticGraphSnapshot`` of frozen, finite-float
tokens so the general graph-JEPA can be trained and queried through the same
Tier 2 seam.  Everything here is dimensionless (ratios in ``[0, 1]`` or finite
signed magnitudes) and canonical serialization is invariant under permutation of
actors / commons / edges.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from glyphlang import canonical_sha256

SCHEMA_VERSION = 1
MIN_ACTORS = 3
MAX_ACTORS = 16
MIN_COMMONS = 1
MAX_COMMONS = 6

ACTOR_FEATURE_DIM = 7
EDGE_FEATURE_DIM = 5
COMMONS_FEATURE_DIM = 5
GLOBAL_FEATURE_DIM = 6
ACTION_FEATURE_DIM = 2


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _nonempty_str(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


@dataclass(frozen=True, slots=True)
class ActorToken:
    """One dimensionless actor node."""

    actor_id: str
    reserve_ratio: float
    extraction_demand: float
    compliance_score: float
    local_centrality: float
    stress_heat: float
    cooldown_norm: float
    hoarding_ratio: float

    def __post_init__(self) -> None:
        _nonempty_str(self.actor_id, "actor_id")
        for field_name in (
            "reserve_ratio",
            "extraction_demand",
            "compliance_score",
            "local_centrality",
            "stress_heat",
            "cooldown_norm",
            "hoarding_ratio",
        ):
            _finite(getattr(self, field_name), f"ActorToken.{field_name}")

    def features(self) -> tuple[float, ...]:
        return (
            float(self.reserve_ratio),
            float(self.extraction_demand),
            float(self.compliance_score),
            float(self.local_centrality),
            float(self.stress_heat),
            float(self.cooldown_norm),
            float(self.hoarding_ratio),
        )


@dataclass(frozen=True, slots=True)
class FlowEdgeToken:
    """One directed flow edge between actor indices."""

    src_idx: int
    dst_idx: int
    weight: float
    asymmetry: float
    kula_participation: float
    solidity: float
    rupture_flag: float

    def __post_init__(self) -> None:
        for label in ("src_idx", "dst_idx"):
            value = getattr(self, label)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"FlowEdgeToken.{label} must be an int")
            if value < 0:
                raise ValueError(f"FlowEdgeToken.{label} must be >= 0")
        for label in (
            "weight",
            "asymmetry",
            "kula_participation",
            "solidity",
            "rupture_flag",
        ):
            _finite(getattr(self, label), f"FlowEdgeToken.{label}")

    def features(self) -> tuple[float, ...]:
        return (
            float(self.weight),
            float(self.asymmetry),
            float(self.kula_participation),
            float(self.solidity),
            float(self.rupture_flag),
        )


@dataclass(frozen=True, slots=True)
class CommonsToken:
    """One commons / substrate node."""

    commons_id: str
    stock_ratio: float
    cbf_margin: float
    fallow_locked: float
    regen_rate: float
    shock_intensity: float

    def __post_init__(self) -> None:
        _nonempty_str(self.commons_id, "commons_id")
        for label in (
            "stock_ratio",
            "cbf_margin",
            "fallow_locked",
            "regen_rate",
            "shock_intensity",
        ):
            _finite(getattr(self, label), f"CommonsToken.{label}")

    def features(self) -> tuple[float, ...]:
        return (
            float(self.stock_ratio),
            float(self.cbf_margin),
            float(self.fallow_locked),
            float(self.regen_rate),
            float(self.shock_intensity),
        )


@dataclass(frozen=True, slots=True)
class GlobalContextToken:
    """Dimensionless global telemetry shared by the whole graph."""

    kuramoto_r: float
    kula_ratio: float
    wealth_gini: float
    max_centrality: float
    unmaking_phase: float
    concern_level: float

    def __post_init__(self) -> None:
        for label in (
            "kuramoto_r",
            "kula_ratio",
            "wealth_gini",
            "max_centrality",
            "unmaking_phase",
            "concern_level",
        ):
            _finite(getattr(self, label), f"GlobalContextToken.{label}")

    def features(self) -> tuple[float, ...]:
        return (
            float(self.kuramoto_r),
            float(self.kula_ratio),
            float(self.wealth_gini),
            float(self.max_centrality),
            float(self.unmaking_phase),
            float(self.concern_level),
        )


@dataclass(frozen=True, slots=True)
class OperatorActionToken:
    """Dimensionless operator/action applied to the graph."""

    operator_kind: str
    target_actor_idx: int
    target_commons_idx: int
    magnitude: float
    symmetry_flag: float

    def __post_init__(self) -> None:
        _nonempty_str(self.operator_kind, "operator_kind")
        for label in ("target_actor_idx", "target_commons_idx"):
            value = getattr(self, label)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"OperatorActionToken.{label} must be an int")
            if value < 0:
                raise ValueError(f"OperatorActionToken.{label} must be >= 0")
        _finite(self.magnitude, "OperatorActionToken.magnitude")
        _finite(self.symmetry_flag, "OperatorActionToken.symmetry_flag")

    def features(self) -> tuple[float, ...]:
        return (
            float(self.magnitude),
            float(self.symmetry_flag),
        )


@dataclass(frozen=True, slots=True)
class CyberneticGraphSnapshot:
    """Variable-size, permutation-invariant cybernetic graph at one instant."""

    actors: tuple[ActorToken, ...]
    edges: tuple[FlowEdgeToken, ...]
    commons: tuple[CommonsToken, ...]
    global_ctx: GlobalContextToken
    action: OperatorActionToken | None = None
    domain_tag: str = "generic"
    epoch: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.actors, tuple) or not isinstance(self.edges, tuple):
            raise TypeError("actors and edges must be tuples")
        if not isinstance(self.commons, tuple):
            raise TypeError("commons must be a tuple")
        if not MIN_ACTORS <= len(self.actors) <= MAX_ACTORS:
            raise ValueError(
                f"actor count {len(self.actors)} outside [{MIN_ACTORS}, {MAX_ACTORS}]"
            )
        if not MIN_COMMONS <= len(self.commons) <= MAX_COMMONS:
            raise ValueError(
                f"commons count {len(self.commons)} outside [{MIN_COMMONS}, {MAX_COMMONS}]"
            )
        if not isinstance(self.global_ctx, GlobalContextToken):
            raise TypeError("global_ctx must be a GlobalContextToken")
        if self.action is not None and not isinstance(
            self.action, OperatorActionToken
        ):
            raise TypeError("action must be an OperatorActionToken or None")
        actor_ids = [actor.actor_id for actor in self.actors]
        if len(set(actor_ids)) != len(actor_ids):
            raise ValueError("actor_id values must be unique")
        commons_ids = [commons.commons_id for commons in self.commons]
        if len(set(commons_ids)) != len(commons_ids):
            raise ValueError("commons_id values must be unique")
        if not isinstance(self.domain_tag, str) or not self.domain_tag.strip():
            raise ValueError("domain_tag must be a non-empty string")
        if isinstance(self.epoch, bool) or not isinstance(self.epoch, int):
            raise TypeError("epoch must be an int")
        if self.epoch < 0:
            raise ValueError("epoch must be >= 0")
        for edge in self.edges:
            if edge.src_idx >= len(self.actors) or edge.dst_idx >= len(self.actors):
                raise ValueError("edge index out of range for actors")

    @property
    def actor_ids(self) -> tuple[str, ...]:
        return tuple(actor.actor_id for actor in self.actors)

    @property
    def commons_ids(self) -> tuple[str, ...]:
        return tuple(commons.commons_id for commons in self.commons)

    def to_canonical_dict(self) -> dict[str, Any]:
        """Order-independent canonical dict (sorted by stable ids)."""
        actor_order = sorted(
            range(len(self.actors)), key=lambda i: self.actors[i].actor_id
        )
        actor_rank = {old: new for new, old in enumerate(actor_order)}
        commons_order = sorted(
            range(len(self.commons)), key=lambda i: self.commons[i].commons_id
        )
        commons_rank = {old: new for new, old in enumerate(commons_order)}

        actors_payload = [
            {
                "actor_id": self.actors[i].actor_id,
                "features": list(self.actors[i].features()),
            }
            for i in actor_order
        ]
        commons_payload = [
            {
                "commons_id": self.commons[i].commons_id,
                "features": list(self.commons[i].features()),
            }
            for i in commons_order
        ]
        edges_payload = sorted(
            (
                {
                    "src_idx": actor_rank[edge.src_idx],
                    "dst_idx": actor_rank[edge.dst_idx],
                    "features": list(edge.features()),
                }
                for edge in self.edges
            ),
            key=lambda row: (row["src_idx"], row["dst_idx"], row["features"]),
        )
        action_payload: dict[str, Any] | None = None
        if self.action is not None:
            action_payload = {
                "operator_kind": self.action.operator_kind,
                "target_actor_idx": (
                    actor_rank[self.action.target_actor_idx]
                    if self.action.target_actor_idx < len(self.actors)
                    else -1
                ),
                "target_commons_idx": self.action.target_commons_idx,
                "magnitude": float(self.action.magnitude),
                "symmetry_flag": float(self.action.symmetry_flag),
            }
        return {
            "schema_version": SCHEMA_VERSION,
            "domain_tag": self.domain_tag,
            "epoch": int(self.epoch),
            "actors": actors_payload,
            "edges": edges_payload,
            "commons": commons_payload,
            "global_ctx": list(self.global_ctx.features()),
            "action": action_payload,
        }

    def canonical_digest(self) -> str:
        """Permutation-invariant SHA-256 over the canonical payload."""
        return canonical_sha256(self.to_canonical_dict())


__all__ = [
    "ACTOR_FEATURE_DIM",
    "ACTION_FEATURE_DIM",
    "COMMONS_FEATURE_DIM",
    "EDGE_FEATURE_DIM",
    "GLOBAL_FEATURE_DIM",
    "MAX_ACTORS",
    "MAX_COMMONS",
    "MIN_ACTORS",
    "MIN_COMMONS",
    "SCHEMA_VERSION",
    "ActorToken",
    "CommonsToken",
    "CyberneticGraphSnapshot",
    "FlowEdgeToken",
    "GlobalContextToken",
    "OperatorActionToken",
]
