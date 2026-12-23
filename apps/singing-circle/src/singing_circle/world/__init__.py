"""Tier 3 — multiplayer rooms, the Singing Circle analyzer and the live hub."""

from __future__ import annotations

from .analyzer import BehavioralAnalyzer, NoteEvent, WindowMetrics
from .archive_store import ArchiveStore, TabletRecord
from .calendar import trecena_label, tzolkin_label
from .clock import BeatClock
from .config import ServerConfig
from .rooms import JoinResult, Room, RoomRegistry, SeatView
from .session import DayOutcome, GlyphDecision, NoteResult, RoomSession
from .web_assets import WebAssets, default_web_dir, load_web_assets
from .wire import WIRE_VERSION, decode_client_message

__version__ = "0.2.0"

__all__ = [
    "WIRE_VERSION",
    "ArchiveStore",
    "BeatClock",
    "BehavioralAnalyzer",
    "DayOutcome",
    "GlyphDecision",
    "JoinResult",
    "NoteEvent",
    "NoteResult",
    "Room",
    "RoomRegistry",
    "RoomSession",
    "SeatView",
    "ServerConfig",
    "TabletRecord",
    "WebAssets",
    "WindowMetrics",
    "__version__",
    "decode_client_message",
    "default_web_dir",
    "load_web_assets",
    "trecena_label",
    "tzolkin_label",
]
