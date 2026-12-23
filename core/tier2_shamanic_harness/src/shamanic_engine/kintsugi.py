"""Tier 2 cross-actor rupture-repair tracker (Kintsugi) generalized to ActorId."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Collection

from glyphlang.causal import ActorId


@dataclass(frozen=True, slots=True)
class KintsugiConfig:
    window_beats: float = 2.5
    trust_boost: float = 1.5


@dataclass(frozen=True, slots=True)
class KintsugiEvent:
    rupture_actor: ActorId
    mender_actor: ActorId
    elapsed_s: float
    trust_boost: float


@dataclass(frozen=True, slots=True)
class KintsugiRepairTracker:
    """Tracks open peer ruptures and rewards verified cross-actor repairs within beat windows."""

    config: KintsugiConfig = KintsugiConfig()
    open_rupture_actor: ActorId | None = None
    open_rupture_elapsed_s: float = 0.0

    def is_eligible(self, beat_period_s: float) -> bool:
        if self.open_rupture_actor is None:
            return False
        return self.open_rupture_elapsed_s <= (self.config.window_beats * beat_period_s)

    def advance(self, dt: float, beat_period_s: float) -> KintsugiRepairTracker:
        if self.open_rupture_actor is None:
            return self
        new_elapsed = self.open_rupture_elapsed_s + max(0.0, dt)
        if new_elapsed > (self.config.window_beats * beat_period_s):
            return KintsugiRepairTracker(config=self.config)
        return KintsugiRepairTracker(
            config=self.config,
            open_rupture_actor=self.open_rupture_actor,
            open_rupture_elapsed_s=round(new_elapsed, 9),
        )

    def register_rupture(
        self, actor_id: ActorId, valid_peers: Collection[ActorId]
    ) -> KintsugiRepairTracker:
        if actor_id not in valid_peers:
            return self
        return KintsugiRepairTracker(
            config=self.config,
            open_rupture_actor=actor_id,
            open_rupture_elapsed_s=0.0,
        )

    def attempt_mend(
        self,
        mender_actor: ActorId,
        beat_period_s: float,
        valid_peers: Collection[ActorId],
    ) -> tuple[KintsugiRepairTracker, KintsugiEvent | None]:
        if (
            self.open_rupture_actor is None
            or not self.is_eligible(beat_period_s)
            or mender_actor not in valid_peers
            or mender_actor == self.open_rupture_actor
        ):
            return self, None
        event = KintsugiEvent(
            rupture_actor=self.open_rupture_actor,
            mender_actor=mender_actor,
            elapsed_s=self.open_rupture_elapsed_s,
            trust_boost=self.config.trust_boost,
        )
        return KintsugiRepairTracker(config=self.config), event
