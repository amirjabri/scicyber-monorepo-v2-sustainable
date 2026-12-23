"""The M5.6 read-only observer client for the native Vulkan stage.

It speaks the M5.5 wire handshake verbatim (``observer: True``), sends **only**
``join`` and optional ``ping`` frames, and hard-drops every ``draft`` frame.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

WIRE_VERSION = 1
DEFAULT_NAME = "Hearth-Vulkan"
FLASH_SECONDS = 1.6


def hello_frame(name: str = DEFAULT_NAME) -> dict[str, Any]:
    """The observer handshake; never carries ``seat_token``."""
    return {"t": "join", "v": WIRE_VERSION, "name": name, "observer": True}


def _decay(timestamp: float, now: float | None = None) -> float:
    if timestamp <= 0.0:
        return 0.0
    current = time.monotonic() if now is None else now
    return max(0.0, min(1.0, 1.0 - (current - timestamp) / FLASH_SECONDS))


def _seat_index(name: object) -> int | None:
    if not isinstance(name, str) or not name.startswith("seat_"):
        return None
    try:
        value = int(name[5:])
    except ValueError:
        return None
    return value if 0 <= value <= 6 else None


def _dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _num(value: object, fallback: float = 0.0) -> float:
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return fallback
    return parsed if math.isfinite(parsed) else fallback


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _parse_grid(value: object) -> tuple[tuple[int, ...], ...] | None:
    if not isinstance(value, list) or len(value) != 16:
        return None
    rows: list[tuple[int, ...]] = []
    for row in value:
        if not isinstance(row, list) or len(row) != 16:
            return None
        rows.append(tuple(max(0, min(255, int(_num(cell)))) for cell in row))
    return tuple(rows)


@dataclass(frozen=True)
class RoomView:
    """An immutable, shader-ready snapshot of the room."""

    connected: bool = False
    room_id: str = ""
    day: int = 0
    beat: int = 0
    window: int = 0
    wayeb: bool = False
    regime: str = "metastable"
    alpha: float = 0.85
    d_eff: float = 1.0
    bloom: float = 0.0
    harmony: float = 0.0
    clash: float = 0.0
    covenants: int = 0
    velocity: float = 0.0
    fracture: bool = False
    phase_coherence: float = 0.0
    biomes: tuple[tuple[str, float, float], ...] = ()
    seats: tuple[tuple[int, bool, int], ...] = ()
    score: tuple[tuple[int, int, int], ...] = ()
    edges: tuple[tuple[int, int, float], ...] = ()
    weakest_cut: tuple[int | None, int | None, float] = (None, None, 0.0)
    ancestor: tuple[tuple[int, ...], ...] | None = None
    tablet_hash: str = ""
    covenant_at: float = 0.0
    trickster_at: float = 0.0

    def connected_seats(self) -> int:
        return sum(1 for _seat, connected, _notes in self.seats if connected)

    def covenant_bloom(self, now: float | None = None) -> float:
        return _decay(self.covenant_at, now)

    def trickster_pulse(self, now: float | None = None) -> float:
        return _decay(self.trickster_at, now)

    def auto_trickster(self) -> bool:
        return any(row[0] == 6 for row in self.score) and not any(
            seat == 6 and connected for seat, connected, _notes in self.seats
        )


class ObserverClient:
    """A background async websocket reader with a lock-protected snapshot."""

    def __init__(
        self,
        url: str,
        name: str = DEFAULT_NAME,
        *,
        on_state: Callable[[RoomView], None] | None = None,
        min_backoff: float = 0.5,
        max_backoff: float = 8.0,
    ) -> None:
        self.url = url
        self.name = name
        self.on_state = on_state
        self.min_backoff = min_backoff
        self.max_backoff = max_backoff
        self.frames = 0
        self.drafts_dropped = 0
        self._lock = threading.RLock()
        self._view = RoomView()
        self._covenants_seen = False
        self._auto_seen = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- pure ingest (unit-testable without a socket) -------------------
    def hello_frame(self) -> dict[str, Any]:
        return hello_frame(self.name)

    def ingest(self, frame: object) -> None:
        """Apply one server frame. ``draft`` is always discarded."""
        if not isinstance(frame, dict):
            return
        kind = frame.get("t")
        now = time.monotonic()
        with self._lock:
            self.frames += 1
            if kind == "draft":
                self.drafts_dropped += 1
                return
            if kind == "welcome":
                self._view = replace(
                    self._view,
                    connected=True,
                    room_id=str(frame.get("room_id") or self._view.room_id),
                )
                return
            if kind == "bye":
                self._view = replace(self._view, connected=False)
                return
            if kind == "tablet":
                tablet = _dict(frame.get("tablet"))
                grid = _parse_grid(frame.get("grid"))
                self._view = replace(
                    self._view,
                    tablet_hash=str(tablet.get("tablet_hash") or self._view.tablet_hash),
                    ancestor=grid if grid is not None else self._view.ancestor,
                )
                return
            if kind != "state":
                return
            self._view = self._parse_state(frame, now)
            callback = self.on_state
        if callback is not None:
            callback(self._view)

    def _parse_state(self, frame: dict[str, Any], now: float) -> RoomView:
        current = self._view
        memes = _dict(frame.get("memes"))
        circle = _dict(frame.get("circle"))
        alpha = _dict(frame.get("alpha"))
        trust = _dict(frame.get("trust"))
        circle_trust = _dict(trust.get("circle"))
        covenants = max(0, int(_num(memes.get("covenants"), current.covenants)))
        covenant_at = current.covenant_at
        if self._covenants_seen and covenants > current.covenants:
            covenant_at = now
        self._covenants_seen = True

        biomes: list[tuple[str, float, float]] = []
        for biome in frame.get("biomes") or []:
            if isinstance(biome, dict) and isinstance(biome.get("name"), str):
                biomes.append(
                    (
                        str(biome["name"]),
                        _clamp01(_num(biome.get("eco"))),
                        _clamp01(_num(biome.get("surplus"))),
                    )
                )
        seats: list[tuple[int, bool, int]] = []
        for index, seat in enumerate(frame.get("seats") or []):
            if not isinstance(seat, dict):
                continue
            seat_index = int(_num(seat.get("seat"), index))
            if 0 <= seat_index <= 6:
                seats.append(
                    (
                        seat_index,
                        bool(seat.get("connected")),
                        max(0, int(_num(seat.get("notes")))),
                    )
                )
        score: list[tuple[int, int, int]] = []
        for row in frame.get("score") or []:
            if not isinstance(row, list) or len(row) != 3:
                continue
            seat, phase, stone = (int(_num(cell, -1)) for cell in row)
            if 0 <= seat <= 6 and 0 <= phase <= 15 and 0 <= stone <= 4:
                score.append((seat, phase, stone))
        edges: list[tuple[int, int, float]] = []
        for edge in circle_trust.get("edges") or []:
            if not isinstance(edge, list) or len(edge) != 3:
                continue
            left, right = _seat_index(edge[0]), _seat_index(edge[1])
            if left is not None and right is not None and left != right:
                edges.append((left, right, _clamp01(_num(edge[2]))))
        weakest = circle_trust.get("weakest")
        weakest_cut: tuple[int | None, int | None, float] = (None, None, 0.0)
        if isinstance(weakest, list) and len(weakest) >= 3:
            weakest_cut = (
                _seat_index(weakest[0]),
                _seat_index(weakest[1]),
                _clamp01(_num(weakest[2])),
            )
        ancestor = None
        raw_ancestor = frame.get("ancestor")
        if isinstance(raw_ancestor, dict):
            ancestor = _parse_grid(raw_ancestor.get("grid"))
        auto_now = any(row[0] == 6 for row in score) and not any(
            seat == 6 and connected for seat, connected, _notes in seats
        )
        trickster_at = current.trickster_at
        if auto_now and not self._auto_seen:
            trickster_at = now
        self._auto_seen = auto_now

        return RoomView(
            connected=True,
            room_id=str(frame.get("room_id") or current.room_id),
            day=max(0, int(_num(frame.get("day")))),
            beat=max(0, int(_num(frame.get("beat")))),
            window=max(0, int(_num(frame.get("window")))),
            wayeb=bool(frame.get("wayeb")),
            regime=str(alpha.get("regime") or current.regime),
            alpha=_num(alpha.get("alpha"), current.alpha),
            d_eff=max(1.0, min(4.0, _num(circle.get("d_eff"), current.d_eff))),
            bloom=_clamp01(_num(circle.get("bloom"), current.bloom)),
            harmony=_clamp01(_num(memes.get("harmony"), current.harmony)),
            clash=_clamp01(_num(memes.get("clash"), current.clash)),
            covenants=covenants,
            velocity=max(-1.0, min(1.0, _num(circle.get("velocity"), current.velocity))),
            fracture=bool(circle.get("fracture")),
            phase_coherence=_clamp01(
                _num(circle.get("phase_coherence"), current.phase_coherence)
            ),
            biomes=tuple(biomes),
            seats=tuple(seats),
            score=tuple(score),
            edges=tuple(edges),
            weakest_cut=weakest_cut,
            ancestor=ancestor,
            tablet_hash=current.tablet_hash,
            covenant_at=covenant_at,
            trickster_at=trickster_at,
        )

    def snapshot(self) -> RoomView:
        with self._lock:
            return self._view

    # -- live socket ----------------------------------------------------
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="daykeeper-stage-net", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        try:
            asyncio.run(self._loop())
        except Exception:  # noqa: BLE001  # pragma: no cover - dead socket
            return

    async def _loop(self) -> None:
        try:
            import websockets
        except ImportError:  # pragma: no cover - declared dependency
            return
        backoff = self.min_backoff
        while not self._stop.is_set():
            try:
                async with websockets.connect(  # type: ignore[attr-defined]
                    self.url, open_timeout=5.0, ping_interval=20.0, max_size=1 << 20
                ) as socket:
                    await socket.send(json.dumps(self.hello_frame()))
                    backoff = self.min_backoff
                    async for raw in socket:
                        if self._stop.is_set():
                            break
                        try:
                            frame = json.loads(raw)
                        except (TypeError, ValueError):
                            continue
                        self.ingest(frame)
            except asyncio.CancelledError:  # pragma: no cover
                return
            except Exception:  # noqa: BLE001,S110
                pass
            if self._stop.wait(backoff):
                return
            backoff = min(self.max_backoff, backoff * 2.0)

    def close(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        if thread is None or not thread.is_alive():
            self._thread = None
        with self._lock:
            self._view = replace(self._view, connected=False)

__all__ = [
    "DEFAULT_NAME",
    "FLASH_SECONDS",
    "WIRE_VERSION",
    "ObserverClient",
    "RoomView",
    "hello_frame",
]
