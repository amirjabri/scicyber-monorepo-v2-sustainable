"""Tier 0 frozen contracts for looped LLM steering, reasoning profiles, and scalar telemetry."""

from __future__ import annotations

from dataclasses import dataclass

from glyphlang.causal import ActorId


@dataclass(frozen=True, slots=True)
class RecurrentSteeringSchedule:
    """Per-loop single-axis steering directive issued by Tier 1/2 to a looped LLM port."""

    axis_name: str
    loop_alphas: tuple[float, float, float, float]
    min_loops: int
    max_loops: int
    layer_start: int
    layer_end: int

    def __post_init__(self) -> None:
        if len(self.loop_alphas) != 4:
            raise ValueError("loop_alphas must have exactly 4 entries")
        if not (1 <= self.min_loops <= self.max_loops <= 4):
            raise ValueError("min_loops and max_loops must satisfy 1 <= min <= max <= 4")
        if self.layer_start < 0 or self.layer_end < self.layer_start:
            raise ValueError("invalid layer range")


@dataclass(frozen=True, slots=True)
class ActorReasoningProfile:
    """Declarative per-actor cognitive harness (vector mix, Kuramoto coupling, loop bounds)."""

    profile_id: str
    axis_weights: tuple[tuple[str, float], ...]
    coupling_k: float
    natural_freq: float
    base_alpha_l1: float
    base_alpha_l2: float
    min_loops: int
    max_loops: int
    layer_start: int
    layer_end: int

    def __post_init__(self) -> None:
        if not self.profile_id.strip():
            raise ValueError("profile_id must be non-empty")
        if not (1 <= self.min_loops <= self.max_loops <= 4):
            raise ValueError("min_loops and max_loops must satisfy 1 <= min <= max <= 4")
        if self.layer_start < 0 or self.layer_end < self.layer_start:
            raise ValueError("invalid layer range")


@dataclass(frozen=True, slots=True)
class MultiAxisSteeringSchedule:
    """Per-actor multi-axis steering schedule emitted by Tier 1 swarm steering."""

    actor_id: ActorId
    profile_id: str
    axis_weights: tuple[tuple[str, float], ...]
    loop_alphas: tuple[float, float, float, float]
    min_loops: int
    max_loops: int
    layer_start: int
    layer_end: int

    def __post_init__(self) -> None:
        if len(self.loop_alphas) != 4:
            raise ValueError("loop_alphas must have exactly 4 entries")
        if self.loop_alphas[2] != 0.0 or self.loop_alphas[3] != 0.0:
            raise ValueError("Loops 3 and 4 must stay strictly unsteered (0.0)")
        if not (1 <= self.min_loops <= self.max_loops <= 4):
            raise ValueError("min_loops and max_loops must satisfy 1 <= min <= max <= 4")


@dataclass(frozen=True, slots=True)
class LatentLoopTelemetry:
    """Scalar-only diagnostics returned from Tier 3 Ouro adapter (zero tensors)."""

    mean_loop_deltas: tuple[float, ...]
    mean_effective_depth: float
    kv_tokens_used: int
