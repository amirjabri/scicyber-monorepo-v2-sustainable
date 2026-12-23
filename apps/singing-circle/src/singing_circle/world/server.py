"""FastAPI hub: one JSON WebSocket per room, health and tablet-lineage HTTP.

The M5 browser client is deliberately absent: this milestone serves only the
transport, the state snapshots and the archive. Every route is ``async def`` so
it runs on the event loop that owns the sessions and the single SQLite
connection; a sync ``def`` route would be dispatched to a threadpool and race
both. The production beat pump sleeps only through the injected
``ServerConfig.sleep_fn``; tests use ``manual_clock`` and ``/tick``.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict
from typing import Any

from anyio import BrokenResourceError, ClosedResourceError
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response
from singing_circle._engine.tribe import load_balance_config

from . import __version__
from .archive_store import ArchiveStore, TabletRecord
from .config import ServerConfig
from .rooms import Room, RoomRegistry, sanitize_name
from .session import RoomSession
from .web_assets import WebAssets, default_web_dir, load_web_assets
from .wire import (
    ErrorCode,
    Glyph,
    Join,
    Leave,
    Note,
    Ping,
    Reset,
    Stage,
    WireError,
    bye,
    decode_client_message,
    error,
    glyph_event,
    note_event,
    pong,
    reject,
    welcome,
)

WIRE_VERSION = 1
_NO_STORE: dict[str, str] = {"Cache-Control": "no-store"}


def _missing_asset(name: str) -> JSONResponse:
    """A degraded-but-alive answer when the client files are not installed."""
    return JSONResponse(
        {
            "service": "daykeeper-world",
            "status": "degraded",
            "detail": f"web asset {name!r} is not installed",
        },
        status_code=503,
    )


class RoomHub:
    """The live sockets of every room: player seats plus zero-seat observers."""

    def __init__(self) -> None:
        self.connections: dict[str, dict[int, WebSocket]] = {}
        self.observers: dict[str, dict[int, WebSocket]] = {}

    def register(self, room_id: str, seat: int, socket: WebSocket) -> None:
        self.connections.setdefault(room_id, {})[seat] = socket

    def unregister(self, room_id: str, seat: int) -> None:
        room = self.connections.get(room_id)
        if room is None:
            return
        room.pop(seat, None)
        if not room:
            self.connections.pop(room_id, None)

    def register_observer(self, room_id: str, socket: WebSocket) -> None:
        self.observers.setdefault(room_id, {})[id(socket)] = socket

    def unregister_observer(self, room_id: str, socket: WebSocket) -> bool:
        room = self.observers.get(room_id)
        if room is None:
            return False
        removed = room.pop(id(socket), None) is not None
        if not room:
            self.observers.pop(room_id, None)
        return removed

    def stage_present(self, room_id: str) -> bool:
        return bool(self.observers.get(room_id))

    def observer_sockets(self, room_id: str) -> tuple[WebSocket, ...]:
        return tuple(self.observers.get(room_id, {}).values())

    def socket_for(self, room_id: str, seat: int) -> WebSocket | None:
        return self.connections.get(room_id, {}).get(seat)

    async def send(self, socket: WebSocket, payload: dict[str, Any]) -> bool:
        try:
            await socket.send_json(payload)
            return True
        except (RuntimeError, WebSocketDisconnect, BrokenResourceError, ClosedResourceError):
            return False

    async def broadcast(
        self, room_id: str, payload: dict[str, Any], *, observers: bool = True
    ) -> None:
        for seat, socket in sorted(dict(self.connections.get(room_id, {})).items()):
            if not await self.send(socket, payload):
                self.unregister(room_id, seat)
        if not observers:
            return
        # Do not unregister a failed observer here: its socket finalizer owns
        # ``_release_observer``, which fans out the ``stage_present`` false edge.
        for socket in tuple(self.observers.get(room_id, {}).values()):
            await self.send(socket, payload)

    async def broadcast_players(self, room_id: str, payload: dict[str, Any]) -> None:
        await self.broadcast(room_id, payload, observers=False)

    async def close_room(self, room_id: str, reason: str) -> None:
        for seat, socket in sorted(dict(self.connections.get(room_id, {})).items()):
            await self.send(socket, bye(reason))
            with suppress(RuntimeError, WebSocketDisconnect):
                await socket.close(code=1000)
            self.unregister(room_id, seat)
        for key, socket in sorted(dict(self.observers.get(room_id, {})).items()):
            await self.send(socket, bye(reason))
            with suppress(RuntimeError, WebSocketDisconnect):
                await socket.close(code=1000)
            self.unregister_observer(room_id, socket)


def _sync_stage(room: Room, room_id: str, hub: RoomHub) -> None:
    """Copy hearth presence into the session's transport snapshot."""
    if room.session is not None:
        room.session.stage_present = hub.stage_present(room_id)


async def _release_observer(
    room_id: str, room: Room, hub: RoomHub, socket: WebSocket
) -> bool:
    """Unregister one observer; fan out state only on a real presence edge."""
    before = hub.stage_present(room_id)
    if not hub.unregister_observer(room_id, socket):
        return False
    after = hub.stage_present(room_id)
    changed = before != after
    if changed and room.session is not None:
        room.session.stage_present = after
        await _broadcast_state_with_drafts(room_id, room, hub)
    return changed


async def _broadcast_state_with_drafts(
    room_id: str, room: Room, hub: RoomHub
) -> None:
    """Broadcast state and each recipient's trust-filtered staged previews."""
    session = room.session
    if session is None:
        return
    _sync_stage(room, room_id, hub)
    await hub.broadcast(room_id, session.state())
    views = room.seat_views()
    for recipient in views:
        if not recipient.connected:
            continue
        target = hub.socket_for(room_id, recipient.index)
        if target is None:
            continue
        for sender in views:
            if not sender.connected:
                continue
            draft = session.draft_for(sender.index, recipient.index)
            if draft is not None:
                await hub.send(target, draft)


async def _broadcast_outcome(room_id: str, room: Room, outcome: Any, hub: RoomHub) -> None:
    """State/drafts plus committed glyphs, rejects, and tablets for one bar."""
    await _broadcast_state_with_drafts(room_id, room, hub)
    for event in outcome.glyph_events:
        await hub.broadcast(room_id, event)
    for seat, frame in outcome.stage_rejects:
        target = hub.socket_for(room_id, seat)
        if target is not None:
            await hub.send(target, frame)
    if outcome.tablet_event is not None:
        await hub.broadcast(room_id, outcome.tablet_event)


async def _pump(
    config: ServerConfig,
    registry: RoomRegistry,
    hub: RoomHub,
) -> None:
    """Production beat pump; never started under ``manual_clock``."""
    while True:
        await config.sleep_fn(config.beat_interval_s)
        for room_id in registry.room_ids():
            room = registry.rooms[room_id]
            session = room.session
            if session is None or room.connected_count() == 0:
                continue
            async with room.lock:
                _sync_stage(room, room_id, hub)
                for outcome in session.advance_beats(1):
                    await _broadcast_outcome(room_id, room, outcome, hub)


def create_app(config: ServerConfig | None = None) -> FastAPI:
    """Build the hub app. No filesystem or loop work happens until startup."""
    settings = config or ServerConfig.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        balance = load_balance_config(settings.config_path)
        archive = ArchiveStore(settings.archive_path, clock_fn=settings.wall_clock_fn)
        app.state.web_assets = load_web_assets(settings.web_dir or default_web_dir())

        def session_factory(room_id: str, seat_views: Any) -> RoomSession:
            return RoomSession(
                room_id,
                seat_views,
                config=settings,
                balance=balance,
                archive=archive,
            )

        registry = RoomRegistry(settings, session_factory)
        hub = RoomHub()
        app.state.config = settings
        app.state.registry = registry
        app.state.hub = hub
        app.state.archive = archive
        pump = None
        if not settings.manual_clock:
            pump = asyncio.create_task(_pump(settings, registry, hub))
        try:
            yield
        finally:
            if pump is not None:
                pump.cancel()
                with suppress(asyncio.CancelledError):
                    await pump
            archive.close()

    app = FastAPI(title="daykeeper-world", version=__version__, lifespan=lifespan)

    @app.get("/")
    async def root(room: str | None = None) -> Response:
        """Serve the zero-install client.

        ``room`` is accepted so a shared ``?room=`` URL never produces a 422;
        the document is room-agnostic and the client validates/defaults the id.
        """
        del room
        assets: WebAssets = app.state.web_assets
        index = assets.index
        if index is None:
            return _missing_asset("index.html")
        return HTMLResponse(index, headers=_NO_STORE)

    @app.get("/manifest.json")
    async def manifest() -> Response:
        assets: WebAssets = app.state.web_assets
        text = assets.manifest
        if text is None:
            return _missing_asset("manifest.json")
        return Response(
            text,
            media_type="application/manifest+json",
            headers=_NO_STORE,
        )

    @app.get("/icon.svg")
    async def icon() -> Response:
        assets: WebAssets = app.state.web_assets
        text = assets.icon
        if text is None:
            return _missing_asset("icon.svg")
        return Response(text, media_type="image/svg+xml", headers=_NO_STORE)

    @app.get("/health")
    async def health() -> dict[str, object]:
        registry: RoomRegistry = app.state.registry
        payload = registry.health()
        payload["version"] = __version__
        payload["protocol"] = WIRE_VERSION
        return payload


    @app.get("/api/tablets")
    async def tablets(
        room_id: str | None = None, hash: str | None = None
    ) -> JSONResponse:
        store: ArchiveStore = app.state.archive
        records: list[TabletRecord]
        try:
            records = store.lineage(hash) if hash is not None else store.records(room_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return JSONResponse(
            {"count": len(records), "tablets": [asdict(record) for record in records]}
        )

    @app.post("/api/rooms/{room_id}/tick")
    async def tick(room_id: str, beats: int = 1) -> JSONResponse:
        settings: ServerConfig = app.state.config
        registry: RoomRegistry = app.state.registry
        hub: RoomHub = app.state.hub
        if not settings.manual_clock:
            raise HTTPException(
                status_code=409, detail="manual ticks are disabled on this server"
            )
        room = registry.get(room_id)
        if room is None:
            raise HTTPException(status_code=404, detail="unknown room")
        session = room.session
        if session is None:
            raise HTTPException(status_code=409, detail="the room has no session yet")
        if not 1 <= int(beats) <= 128:
            raise HTTPException(status_code=400, detail="beats must be in 1..128")
        async with room.lock:
            _sync_stage(room, room_id, hub)
            outcomes = session.advance_beats(int(beats))
            for outcome in outcomes:
                await _broadcast_outcome(room_id, room, outcome, hub)
        return JSONResponse(
            {
                "beats": int(beats),
                "days": [outcome.state for outcome in outcomes],
                "tablets": [
                    outcome.tablet_event
                    for outcome in outcomes
                    if outcome.tablet_event is not None
                ],
            }
        )


    @app.websocket("/ws/room/{room_id}")
    async def room_socket(socket: WebSocket, room_id: str) -> None:
        settings: ServerConfig = app.state.config
        registry: RoomRegistry = app.state.registry
        hub: RoomHub = app.state.hub
        await socket.accept()
        try:
            room = registry.get_or_create(room_id)
        except ValueError as exc:
            await hub.send(socket, error(ErrorCode.BAD_JOIN.value, str(exc)))
            await socket.close(code=1008)
            return

        try:
            raw = await socket.receive_text()
            message = decode_client_message(raw, max_bytes=settings.max_message_bytes)
        except WebSocketDisconnect:
            return
        except WireError as exc:
            await hub.send(socket, error(exc.code.value, exc.reason))
            await socket.close(code=1008)
            return
        if not isinstance(message, Join):
            await hub.send(
                socket, error(ErrorCode.BAD_JOIN.value, "the first frame must be join")
            )
            await socket.close(code=1008)
            return

        if message.observer:
            async with room.lock:
                before = hub.stage_present(room_id)
                session = room.ensure_session()
                hub.register_observer(room_id, socket)
                session.stage_present = True
                await hub.send(
                    socket,
                    welcome(
                        room_id,
                        None,
                        None,
                        sanitize_name(message.name, "Hearth"),
                        "",
                        "observer",
                        observer=True,
                    ),
                )
                await hub.send(socket, session.state())
                if not before:
                    await hub.broadcast_players(room_id, session.state())
            try:
                while True:
                    try:
                        raw = await socket.receive_text()
                    except (WebSocketDisconnect, RuntimeError):
                        break
                    try:
                        message = decode_client_message(
                            raw, max_bytes=settings.max_message_bytes
                        )
                    except WireError as exc:
                        await hub.send(socket, error(exc.code.value, exc.reason))
                        if exc.code is ErrorCode.TOO_LARGE:
                            with suppress(RuntimeError, WebSocketDisconnect):
                                await socket.close(code=1009)
                            break
                        continue
                    if isinstance(message, Ping):
                        await hub.send(socket, pong())
                        continue
                    if isinstance(message, Leave):
                        await hub.send(socket, bye("left"))
                        with suppress(RuntimeError, WebSocketDisconnect):
                            await socket.close(code=1000)
                        break
                    await hub.send(
                        socket,
                        reject(
                            ErrorCode.OBSERVER_READONLY.value,
                            "observers are read-only",
                        ),
                    )
            except (WebSocketDisconnect, RuntimeError):
                pass
            except Exception as exc:  # noqa: BLE001  # pragma: no cover
                await hub.send(socket, error(ErrorCode.INTERNAL.value, str(exc)))
                with suppress(RuntimeError, WebSocketDisconnect):
                    await socket.close(code=1011)
            finally:
                async with room.lock:
                    await _release_observer(room_id, room, hub, socket)
            return

        async with room.lock:
            result = room.join(message.name, message.seat_token, settings.monotonic_fn())
            if not result.ok or result.seat is None or result.seat_token is None:
                await hub.send(socket, error(ErrorCode.ROOM_FULL.value, result.reason))
                await socket.close(code=1008)
                return
            seat = result.seat
            old = hub.socket_for(room_id, seat) if result.replaced else None
            # Register the new owner before closing the old socket. Any
            # in-flight old finalizer then sees the new owner and cannot
            # unregister/disconnect the reconnected peer.
            hub.register(room_id, seat, socket)
            if old is not None and old is not socket:
                await hub.send(old, bye("replaced"))
                with suppress(RuntimeError, WebSocketDisconnect):
                    await old.close(code=1000)
            session = room.ensure_session()
            _sync_stage(room, room_id, hub)
            view = room.seat_views()[seat]
            await hub.send(
                socket,
                welcome(
                    room_id,
                    seat,
                    result.seat_token,
                    view.name,
                    view.biome,
                    view.role,
                    result.reconnected,
                ),
            )
            await _broadcast_state_with_drafts(room_id, room, hub)


        try:
            while True:
                try:
                    raw = await socket.receive_text()
                except (WebSocketDisconnect, RuntimeError):
                    break
                try:
                    message = decode_client_message(
                        raw,
                        max_bytes=settings.max_message_bytes,
                        max_stage_steps=(
                            session.balance.circle.max_notes_per_seat_per_window
                            if session is not None
                            else 8
                        ),
                    )
                except WireError as exc:
                    await hub.send(socket, error(exc.code.value, exc.reason))
                    if exc.code is ErrorCode.TOO_LARGE:
                        with suppress(RuntimeError, WebSocketDisconnect):
                            await socket.close(code=1009)
                        break
                    continue

                if isinstance(message, Stage):
                    async with room.lock:
                        stage_result = session.stage(
                            seat, message.steps, message.glyph
                        )
                        if not stage_result.ok:
                            await hub.send(
                                socket,
                                reject(
                                    stage_result.code or ErrorCode.BAD_STAGE.value,
                                    stage_result.reason,
                                ),
                            )
                            continue
                        for view in room.seat_views():
                            if not view.connected:
                                continue
                            target = hub.socket_for(room_id, view.index)
                            if target is None:
                                continue
                            draft = session.draft_for(seat, view.index)
                            if draft is not None:
                                await hub.send(target, draft)
                elif isinstance(message, Note):
                    async with room.lock:
                        note = session.ingest_note(seat, message.stone, message.phase)
                        if note.ok:
                            await hub.broadcast(
                                room_id,
                                note_event(
                                    seat,
                                    message.stone,
                                    note.beat_phase,
                                    session.window,
                                    note.snapped,
                                ),
                            )
                        else:
                            await hub.send(
                                socket, reject(note.code or "bad_note", note.reason)
                            )
                elif isinstance(message, Glyph):
                    async with room.lock:
                        decision = session.submit_glyph(
                            seat,
                            message.intent,
                            message.target,
                            message.tones,
                            message.attached_tablet_hash,
                        )
                        if decision.accepted:
                            await hub.broadcast(
                                room_id,
                                glyph_event(
                                    seat,
                                    decision.intent,
                                    message.target or session.most_distressed(),
                                    message.tones,
                                    decision.effects,
                                ),
                            )
                        else:
                            await hub.send(
                                socket,
                                reject(
                                    decision.code or "bad_glyph",
                                    decision.reason,
                                    intent=decision.intent,
                                ),
                            )
                elif isinstance(message, Leave):
                    async with room.lock:
                        room.leave(seat)
                        hub.unregister(room_id, seat)
                        await hub.send(socket, bye("left"))
                        await _broadcast_state_with_drafts(room_id, room, hub)
                    with suppress(RuntimeError, WebSocketDisconnect):
                        await socket.close(code=1000)
                    break
                elif isinstance(message, Reset):
                    if room.host_seat() != seat:
                        await hub.send(
                            socket,
                            error(
                                ErrorCode.RESET_DENIED.value,
                                "only the host may reset the room",
                            ),
                        )
                        continue
                    await hub.close_room(room_id, "reset")
                    registry.reset(room_id)
                    break
                elif isinstance(message, Ping):
                    await hub.send(socket, pong())
        except (WebSocketDisconnect, RuntimeError):
            pass
        except Exception as exc:  # noqa: BLE001  # pragma: no cover - last-resort socket guard
            await hub.send(socket, error(ErrorCode.INTERNAL.value, str(exc)))
            with suppress(RuntimeError, WebSocketDisconnect):
                await socket.close(code=1011)
        finally:
            # A replaced/reconnected socket may still finish its receive loop
            # after the new socket is registered. Serialize the ownership
            # check with join/leave so an old finally can never unregister or
            # disconnect the new peer; only the current owner releases a seat.
            async with room.lock:
                if hub.socket_for(room_id, seat) is socket:
                    hub.unregister(room_id, seat)
                    if room.seats[seat].connected:
                        room.disconnect(seat, settings.monotonic_fn())
                        if room.session is not None:
                            with suppress(RuntimeError, WebSocketDisconnect):
                                await _broadcast_state_with_drafts(room_id, room, hub)

    return app


app = create_app()


__all__ = ["RoomHub", "app", "create_app"]

