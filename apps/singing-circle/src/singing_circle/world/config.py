"""Tier 3 transport and room wiring.

These are not world tuning constants: capacity, clocks, reconnects and socket
limits belong to the server. Every analyzer/trust coefficient lives in
``configs/balance_v1.yaml`` and is read through ``shamanic_engine.config``.
"""

from __future__ import annotations

import os
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .clock import default_sleep


def utc_now_iso() -> str:
    """Default archive timestamp, seconds resolution, UTC."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ServerConfig:
    """Everything the hub needs to boot, injectable for deterministic tests.

    Attributes:
        seed: master world seed (each room derives its own deterministic seed).
        start_day: optional accelerated calendar start for demos/tests.
        manual_clock: disable the production beat pump; ``/tick`` is enabled.
        archive_path: SQLite file for the hub's oral archive.
        config_path: optional override for ``configs/balance_v1.yaml``.
        capacity: human seats hosted per room (1-7).
        beat_interval_s: production beat spacing.
        reconnect_grace_s: how long a disconnected seat is held for its token.
        phase_tolerance_beats: accepted distance between a client phase hint
            and the server's authoritative beat.
        max_message_bytes: largest accepted JSON frame.
        ambient_feasts: keep Tier 2's random feasts (rooms default to ritual-only).
        web_dir: optional override for the client's ``web`` directory.
        monotonic_fn: injected clock for reconnect grace (never ``time.sleep``).
        wall_clock_fn: injected archive timestamp source.
        token_factory: opaque seat-token source; tests inject a counter.
        sleep_fn: injected async sleeper for the production pump.
    """

    seed: int = 7
    start_day: int = 0
    manual_clock: bool = False
    archive_path: Path = Path("logs/oral_archive.sqlite")
    config_path: Path | None = None
    capacity: int = 7
    beat_interval_s: float = 0.5
    reconnect_grace_s: float = 45.0
    phase_tolerance_beats: int = 1
    max_message_bytes: int = 16384
    ambient_feasts: bool = False
    web_dir: Path | None = None
    monotonic_fn: Callable[[], float] = time.monotonic
    wall_clock_fn: Callable[[], str] = utc_now_iso
    token_factory: Callable[[], str] | None = None
    sleep_fn: Callable[[float], Awaitable[None]] = default_sleep
    max_rooms: int = 128

    def __post_init__(self) -> None:
        if not 1 <= int(self.capacity) <= 7:
            raise ValueError("capacity must be between 1 and 7")
        if self.start_day < 0:
            raise ValueError("start_day must be non-negative")
        if self.beat_interval_s <= 0.0:
            raise ValueError("beat_interval_s must be positive")
        if self.reconnect_grace_s < 0.0:
            raise ValueError("reconnect_grace_s must be non-negative")
        if self.phase_tolerance_beats < 0:
            raise ValueError("phase_tolerance_beats must be non-negative")
        if self.max_message_bytes < 64:
            raise ValueError("max_message_bytes must be at least 64")
        if self.max_rooms < 1:
            raise ValueError("max_rooms must be at least 1")

    @classmethod
    def from_env(cls) -> ServerConfig:
        """Build a config from ``DAYKEEPER_*`` environment variables."""
        return cls(
            seed=int(os.environ.get("DAYKEEPER_SEED", cls.seed)),
            start_day=int(os.environ.get("DAYKEEPER_START_DAY", cls.start_day)),
            manual_clock=_env_flag("DAYKEEPER_MANUAL_CLOCK", cls.manual_clock),
            archive_path=Path(
                os.environ.get("DAYKEEPER_ARCHIVE_PATH", str(cls.archive_path))
            ),
            capacity=int(os.environ.get("DAYKEEPER_CAPACITY", cls.capacity)),
            max_rooms=int(os.environ.get("DAYKEEPER_MAX_ROOMS", cls.max_rooms)),
            web_dir=(
                Path(os.environ["DAYKEEPER_WEB_DIR"])
                if os.environ.get("DAYKEEPER_WEB_DIR")
                else cls.web_dir
            ),
        )


__all__ = ["ServerConfig", "utc_now_iso"]
