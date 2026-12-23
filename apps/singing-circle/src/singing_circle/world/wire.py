"""The JSON wire protocol shared by the hub and the M5 browser client.

Decoding is strict: every client frame becomes a frozen message object or a
:class:`WireError` carrying a stable code. The server never trusts client
fields it can derive itself (sender biome, day, loom seed, novelty).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

WIRE_VERSION = 1


class ErrorCode(StrEnum):
    """Stable wire error codes. ``honesty`` is GL-HONEST-06."""

    BAD_JOIN = "bad_join"
    ROOM_FULL = "room_full"
    NOT_JOINED = "not_joined"
    BAD_NOTE = "bad_note"
    NOTE_FLOOD = "note_flood"
    GLYPH_LIMIT = "glyph_limit"
    BAD_GLYPH = "bad_glyph"
    BAD_STAGE = "bad_stage"
    MALFORMED = "malformed"
    HONESTY = "honesty"
    SYMBOL = "symbol"
    MOTIF = "motif"
    UNAVAILABLE = "unavailable"
    TOO_LARGE = "too_large"
    UNKNOWN_TYPE = "unknown_type"
    RESET_DENIED = "reset_denied"
    OBSERVER_READONLY = "observer_readonly"
    INTERNAL = "internal"


class WireError(ValueError):
    """A client frame the server refuses to interpret."""

    def __init__(self, code: ErrorCode, reason: str) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason


@dataclass(frozen=True)
class Join:
    name: str
    seat_token: str | None = None
    observer: bool = False


@dataclass(frozen=True)
class Note:
    stone: int
    phase: int | None = None


@dataclass(frozen=True)
class Glyph:
    intent: str
    target: str | None
    tones: tuple[int, ...]
    attached_tablet_hash: str | None


@dataclass(frozen=True)
class Stage:
    """A full next-bar 16-step pattern plus an optional armed ritual."""

    steps: tuple[tuple[int, int], ...]
    glyph: str | None = None


@dataclass(frozen=True)
class Leave:
    pass


@dataclass(frozen=True)
class Ping:
    pass


@dataclass(frozen=True)
class Reset:
    pass


ClientMessage = Join | Note | Glyph | Stage | Leave | Ping | Reset

#: The M4 scope names ``SEAL_COVENANT``; Tier 0 calls the opcode
#: ``propose_covenant``. The wire accepts the alias and emits the canonical name.
_INTENT_ALIASES = {"seal_covenant": "propose_covenant"}


def canonical_intent(value: str) -> str:
    """Return the canonical Tier 0 intent string for a client alias."""
    return _INTENT_ALIASES.get(value, value)


def _fail(code: ErrorCode, reason: str) -> WireError:
    return WireError(code, reason)


def _require_str(value: object, name: str, *, limit: int) -> str:
    if not isinstance(value, str) or not value:
        raise _fail(ErrorCode.MALFORMED, f"{name} must be a non-empty string")
    if len(value) > limit:
        raise _fail(ErrorCode.MALFORMED, f"{name} exceeds {limit} characters")
    return value


def _optional_str(value: object, name: str, *, limit: int) -> str | None:
    if value is None:
        return None
    return _require_str(value, name, limit=limit)

def _require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _fail(ErrorCode.MALFORMED, f"{name} must be an integer")
    return int(value)




def decode_client_message(
    raw: str | bytes, *, max_bytes: int = 16384, max_stage_steps: int = 8
) -> ClientMessage:
    """Parse one client frame.

    Args:
        raw: the text (or UTF-8 bytes) frame received from the socket.
        max_bytes: hard upper bound on frame size.

    Returns:
        A frozen message object.

    Raises:
        WireError: with a stable code when the frame is not understood.
    """
    if isinstance(raw, bytes):
        if len(raw) > max_bytes:
            raise _fail(ErrorCode.TOO_LARGE, "frame exceeds the size limit")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _fail(ErrorCode.MALFORMED, "frame is not UTF-8") from exc
    else:
        text = raw
    if len(text.encode("utf-8")) > max_bytes:
        raise _fail(ErrorCode.TOO_LARGE, "frame exceeds the size limit")
    try:
        payload = json.loads(text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise _fail(ErrorCode.MALFORMED, "frame is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise _fail(ErrorCode.MALFORMED, "frame must be a JSON object")
    kind = payload.get("t")
    if not isinstance(kind, str) or not kind:
        raise _fail(ErrorCode.MALFORMED, "frame needs a string field 't'")
    version = payload.get("v")
    if version is not None and version != WIRE_VERSION:
        raise _fail(ErrorCode.BAD_JOIN, f"unsupported wire version {version!r}")

    if kind == "join":
        name = _require_str(payload.get("name"), "name", limit=64)
        token = _optional_str(payload.get("seat_token"), "seat_token", limit=256)
        observer = payload.get("observer", False)
        if not isinstance(observer, bool):
            raise _fail(ErrorCode.MALFORMED, "observer must be a boolean")
        return Join(name=name, seat_token=token, observer=observer)
    if kind == "note":
        stone = _require_int(payload.get("stone"), "stone")
        if not 0 <= stone <= 4:
            raise _fail(ErrorCode.BAD_NOTE, "stone must be in 0..4")
        raw_phase = payload.get("phase")
        phase = None if raw_phase is None else _require_int(raw_phase, "phase")
        if phase is not None and not 0 <= phase <= 15:
            raise _fail(ErrorCode.BAD_NOTE, "phase must be in 0..15")
        return Note(stone=stone, phase=phase)
    if kind == "glyph":
        intent = _require_str(payload.get("intent"), "intent", limit=64)
        target = _optional_str(payload.get("target"), "target", limit=32)
        attached = _optional_str(
            payload.get("attached_tablet_hash"), "attached_tablet_hash", limit=64
        )
        raw_tones = payload.get("tones")
        if not isinstance(raw_tones, list) or not raw_tones:
            raise _fail(ErrorCode.BAD_GLYPH, "tones must be a non-empty list")
        if not 4 <= len(raw_tones) <= 8:
            raise _fail(ErrorCode.BAD_GLYPH, "tones must contain 4 to 8 entries")
        tones: list[int] = []
        for tone in raw_tones:
            if isinstance(tone, bool) or not isinstance(tone, int):
                raise _fail(ErrorCode.BAD_GLYPH, "tones must be integers")
            if not 0 <= int(tone) <= 4:
                raise _fail(ErrorCode.BAD_GLYPH, "tones must be in 0..4")
            tones.append(int(tone))
        return Glyph(
            intent=canonical_intent(intent),
            target=target,
            tones=tuple(tones),
            attached_tablet_hash=attached,
        )
    if kind == "stage":
        raw_steps = payload.get("steps")
        if not isinstance(raw_steps, list):
            raise _fail(ErrorCode.BAD_STAGE, "steps must be a list")
        if len(raw_steps) > max_stage_steps:
            raise _fail(ErrorCode.BAD_STAGE, f"steps is limited to {max_stage_steps}")
        steps: list[tuple[int, int]] = []
        seen: set[int] = set()
        for item in raw_steps:
            if not isinstance(item, list) or len(item) != 2:
                raise _fail(ErrorCode.BAD_STAGE, "each step must be [phase, stone]")
            try:
                phase = _require_int(item[0], "phase")
                stone = _require_int(item[1], "stone")
            except WireError as exc:
                raise _fail(ErrorCode.BAD_STAGE, exc.reason) from exc
            if not 0 <= phase <= 15:
                raise _fail(ErrorCode.BAD_STAGE, "phase must be in 0..15")
            if not 0 <= stone <= 4:
                raise _fail(ErrorCode.BAD_STAGE, "stone must be in 0..4")
            if phase in seen:
                raise _fail(ErrorCode.BAD_STAGE, "a phase may appear at most once")
            seen.add(phase)
            steps.append((phase, stone))
        steps.sort()
        raw_glyph = payload.get("glyph")
        try:
            glyph = None if raw_glyph is None else _require_str(
                raw_glyph, "glyph", limit=64
            )
        except WireError as exc:
            raise _fail(ErrorCode.BAD_STAGE, exc.reason) from exc
        return Stage(tuple(steps), None if glyph is None else canonical_intent(glyph))
    if kind == "leave":
        return Leave()
    if kind == "ping":
        return Ping()
    if kind == "reset":
        return Reset()
    raise _fail(ErrorCode.UNKNOWN_TYPE, f"unknown frame type {kind!r}")


# -- outbound builders ------------------------------------------------------


def welcome(
    room_id: str,
    seat: int | None,
    seat_token: str | None,
    name: str,
    biome: str,
    role: str,
    reconnected: bool = False,
    *,
    observer: bool = False,
) -> dict[str, Any]:
    """The first frame a joining client receives."""
    return {
        "t": "welcome",
        "v": WIRE_VERSION,
        "room_id": room_id,
        "seat": seat,
        "seat_token": seat_token,
        "name": name,
        "biome": biome,
        "role": role,
        "reconnected": reconnected,
        "observer": observer,
    }


def note_event(
    seat: int, stone: int, beat_phase: int, window: int, snapped: bool
) -> dict[str, Any]:
    """The authoritative, server-stamped note fan-out."""
    return {
        "t": "note",
        "seat": seat,
        "stone": stone,
        "beat_phase": beat_phase,
        "window": window,
        "snapped": snapped,
    }


def glyph_event(
    seat: int,
    intent: str,
    target: str,
    tones: tuple[int, ...],
    effects: tuple[str, ...],
) -> dict[str, Any]:
    """An accepted ritual, broadcast to the circle."""
    return {
        "t": "glyph",
        "seat": seat,
        "intent": intent,
        "target": target,
        "tones": list(tones),
        "accepted": True,
        "effects": list(effects),
    }


def reject(code: str, reason: str, *, intent: str | None = None) -> dict[str, Any]:
    """Structured feedback for a refused note or ritual."""
    frame: dict[str, Any] = {"t": "reject", "code": code, "reason": reason}
    if intent is not None:
        frame["intent"] = intent
    return frame


def error(code: str, reason: str) -> dict[str, Any]:
    """A protocol or room-level error."""
    return {"t": "error", "code": code, "reason": reason}


def bye(reason: str) -> dict[str, Any]:
    """A close notice sent before the socket is shut."""
    return {"t": "bye", "reason": reason}


def pong() -> dict[str, Any]:
    return {"t": "pong"}


def draft_event(
    seat: int,
    window: int,
    visibility: str,
    steps: list[tuple[int, int | None]],
    glyph: str | None = None,
) -> dict[str, Any]:
    """A trust-filtered staged-pattern preview for one recipient."""
    return {
        "t": "draft",
        "seat": seat,
        "window": window,
        "visibility": visibility,
        "steps": [[phase, stone] for phase, stone in steps],
        "glyph": glyph,
    }


__all__ = [
    "WIRE_VERSION",
    "ClientMessage",
    "ErrorCode",
    "Glyph",
    "Join",
    "Leave",
    "Note",
    "Ping",
    "Reset",
    "Stage",
    "WireError",
    "bye",
    "canonical_intent",
    "decode_client_message",
    "draft_event",
    "error",
    "glyph_event",
    "note_event",
    "pong",
    "reject",
    "welcome",
]
