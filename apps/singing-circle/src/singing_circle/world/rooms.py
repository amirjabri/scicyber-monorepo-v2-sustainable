"""Room and seat lifecycle: deterministic scaling, tokens and grace reconnects.

Seat order is fixed (two per valley, then the playable Human Trickster last), so
rooms of one to seven players are deterministic. A join issues an opaque
``seat_token``; a browser that briefly backgrounds and reconnects with that token
reclaims the same seat instead of creating a ghost. Disconnected seats are held
for ``reconnect_grace_s`` and expire lazily on the next join/tick.
"""

from __future__ import annotations

import asyncio
import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass

from .config import ServerConfig
from .session import RoomSession

_ROOM_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")

#: (biome, role) per seat, in canonical join order.
SEAT_LAYOUT: tuple[tuple[str, str], ...] = (
    ("river_clay", "valley"),
    ("brine_flats", "valley"),
    ("oak_ridge", "valley"),
    ("river_clay", "valley"),
    ("brine_flats", "valley"),
    ("oak_ridge", "valley"),
    ("oak_ridge", "trickster"),
)
SEAT_COUNT = len(SEAT_LAYOUT)


def validate_room_id(room_id: str) -> str:
    """Return ``room_id`` if it is a safe key, else raise ``ValueError``."""
    value = str(room_id)
    if not _ROOM_ID.match(value):
        raise ValueError(
            "room_id must be 1-32 chars of lowercase letters, digits, '_' or '-'"
        )
    return value


def sanitize_name(raw: str, fallback: str) -> str:
    """Collapse whitespace, drop non-printables and cap the display name."""
    if not isinstance(raw, str):
        return fallback
    clean = " ".join(raw.split())
    clean = "".join(ch for ch in clean if ch.isprintable())[:32]
    return clean or fallback


@dataclass(frozen=True)
class SeatView:
    """The immutable seat projection a session may read."""

    index: int
    name: str
    biome: str
    role: str
    connected: bool


@dataclass
class SeatSlot:
    """Live allocation state for one seat."""

    index: int
    biome: str
    role: str
    name: str | None = None
    token: str | None = None
    connected: bool = False
    disconnected_at: float | None = None


@dataclass(frozen=True)
class JoinResult:
    """Outcome of one join attempt."""

    ok: bool
    seat: int | None = None
    seat_token: str | None = None
    reconnected: bool = False
    replaced: bool = False
    reason: str = "ok"


SessionFactory = Callable[[str, Callable[[], tuple[SeatView, ...]]], RoomSession]


class Room:
    """One room: seats, tokens, an optional live session, and a mutation lock."""

    def __init__(
        self,
        room_id: str,
        config: ServerConfig,
        *,
        session_factory: SessionFactory,
        token_factory: Callable[[], str] | None = None,
    ) -> None:
        self.room_id = validate_room_id(room_id)
        self.config = config
        self._session_factory = session_factory
        self._token_factory: Callable[[], str] = token_factory or (
            lambda: secrets.token_urlsafe(16)
        )
        self.seats: list[SeatSlot] = [
            SeatSlot(index=index, biome=biome, role=role)
            for index, (biome, role) in enumerate(SEAT_LAYOUT)
        ]
        self.tokens: dict[str, int] = {}
        self.session: RoomSession | None = None
        self.lock = asyncio.Lock()

    # -- allocation -----------------------------------------------------
    def _expire(self, now: float) -> None:
        """Release seats whose reconnect grace has elapsed."""
        grace = float(self.config.reconnect_grace_s)
        for slot in self.seats:
            if slot.connected or slot.name is None:
                continue
            moment = slot.disconnected_at
            if moment is None or now - moment < grace:
                continue
            if slot.token is not None:
                self.tokens.pop(slot.token, None)
            slot.name = None
            slot.token = None
            slot.disconnected_at = None
            slot.connected = False

    def _new_token(self) -> str:
        for _ in range(16):
            token = self._token_factory()
            if token and token not in self.tokens:
                return token
        raise RuntimeError("token factory exhausted its distinct values")

    def ensure_session(self) -> RoomSession:
        """Create the world/session on first join (or after a reset)."""
        if self.session is None:
            self.session = self._session_factory(self.room_id, self.seat_views)
        return self.session

    def join(self, name: str, seat_token: str | None, now: float) -> JoinResult:
        """Allocate, reclaim or replace a seat.

        Args:
            name: the client's display name (sanitised).
            seat_token: an opaque token from an earlier join, if the client has one.
            now: injected monotonic time, used only for grace expiry.
        """
        self._expire(now)
        clean = sanitize_name(name, "")

        if seat_token:
            index = self.tokens.get(seat_token)
            if index is not None:
                slot = self.seats[index]
                if slot.token == seat_token and slot.name is not None:
                    replaced = slot.connected
                    slot.connected = True
                    slot.disconnected_at = None
                    if clean:
                        slot.name = clean
                    self.ensure_session()
                    return JoinResult(
                        ok=True,
                        seat=index,
                        seat_token=seat_token,
                        reconnected=True,
                        replaced=replaced,
                    )

        limit = min(int(self.config.capacity), SEAT_COUNT)
        for slot in self.seats[:limit]:
            if slot.name is not None:
                continue
            token = self._new_token()
            slot.name = clean or f"Voice {slot.index + 1}"
            slot.token = token
            slot.connected = True
            slot.disconnected_at = None
            self.tokens[token] = slot.index
            self.ensure_session()
            return JoinResult(ok=True, seat=slot.index, seat_token=token)
        return JoinResult(ok=False, reason="room_full")

    def leave(self, seat: int) -> None:
        """Free a seat immediately and invalidate its token."""
        slot = self.seats[seat]
        if slot.token is not None:
            self.tokens.pop(slot.token, None)
        slot.name = None
        slot.token = None
        slot.connected = False
        slot.disconnected_at = None

    def disconnect(self, seat: int, now: float) -> None:
        """Hold a disconnected seat for the reconnect grace window."""
        slot = self.seats[seat]
        if slot.name is None:
            return
        slot.connected = False
        slot.disconnected_at = now

    def seat_for_token(self, token: str) -> int | None:
        return self.tokens.get(token)

    def host_seat(self) -> int | None:
        """The lowest connected seat, or ``None`` when the room is empty."""
        for slot in self.seats:
            if slot.connected:
                return slot.index
        return None

    def connected_count(self) -> int:
        return sum(1 for slot in self.seats if slot.connected)

    def seat_views(self) -> tuple[SeatView, ...]:
        """A frozen, deterministic projection of every seat."""
        return tuple(
            SeatView(
                index=slot.index,
                name=slot.name or "",
                biome=slot.biome,
                role=slot.role,
                connected=slot.connected,
            )
            for slot in self.seats
        )

    def reset(self) -> None:
        """Drop every seat, token and the live session (the archive persists)."""
        for slot in self.seats:
            slot.name = None
            slot.token = None
            slot.connected = False
            slot.disconnected_at = None
        self.tokens.clear()
        if self.session is not None and hasattr(self.session, "reset"):
            self.session.reset()
        self.session = None

    def health(self) -> dict[str, object]:
        session = self.session
        return {
            "room_id": self.room_id,
            "connected": self.connected_count(),
            "day": 0 if session is None else session.world.day_index,
            "wayeb": False if session is None else session.is_wayeb(),
            "tablets": 0 if session is None else session.archive.count(self.room_id),
        }


class RoomRegistry:
    """In-memory room lookup, creation and reset by ``room_id``."""

    def __init__(self, config: ServerConfig, session_factory: SessionFactory) -> None:
        self.config = config
        self._session_factory = session_factory
        self.rooms: dict[str, Room] = {}

    def _evict_idle(self) -> bool:
        """Drop one never-joined room so a pre-join spam cannot grow forever."""
        for key, candidate in list(self.rooms.items()):
            if candidate.connected_count() == 0 and candidate.session is None:
                del self.rooms[key]
                return True
        return False

    def get_or_create(self, room_id: str) -> Room:
        key = validate_room_id(room_id)
        room = self.rooms.get(key)
        if room is None:
            if len(self.rooms) >= self.config.max_rooms and not self._evict_idle():
                raise ValueError("room limit reached")
            room = Room(
                key,
                self.config,
                session_factory=self._session_factory,
                token_factory=self.config.token_factory,
            )
            self.rooms[key] = room
        return room

    def get(self, room_id: str) -> Room | None:
        try:
            key = validate_room_id(room_id)
        except ValueError:
            return None
        return self.rooms.get(key)

    def reset(self, room_id: str) -> Room:
        """Replace a room with a fresh session; old tokens stop working."""
        key = validate_room_id(room_id)
        room = Room(
            key,
            self.config,
            session_factory=self._session_factory,
            token_factory=self.config.token_factory,
        )
        self.rooms[key] = room
        return room

    def close(self, room_id: str) -> None:
        try:
            key = validate_room_id(room_id)
        except ValueError:
            return
        self.rooms.pop(key, None)

    def room_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self.rooms))

    def health(self) -> dict[str, object]:
        return {
            "status": "ok",
            "service": "daykeeper-world",
            "rooms": [self.rooms[key].health() for key in self.room_ids()],
        }


__all__ = [
    "SEAT_COUNT",
    "SEAT_LAYOUT",
    "JoinResult",
    "Room",
    "RoomRegistry",
    "SeatSlot",
    "SeatView",
    "SessionFactory",
    "sanitize_name",
    "validate_room_id",
]
