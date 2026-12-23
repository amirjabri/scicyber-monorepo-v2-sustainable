"""M5.5: zero-seat hearth observers, draft privacy and read-only stage mode."""

from __future__ import annotations

import unittest
import shutil
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import asyncio
import contextlib
from pathlib import Path
from types import SimpleNamespace
from singing_circle.world.config import ServerConfig
from singing_circle.world.server import RoomHub, _release_observer, create_app

try:  # optional [server]/[stage] extra
    from fastapi.testclient import TestClient
    _HAS_EXTRAS = True
except Exception:  # pragma: no cover - extra not installed
    TestClient = None
    _HAS_EXTRAS = False

PHASES = (0, 2, 4, 6, 8, 10)

STONES = (0, 2, 4, 1, 3, 0)

TONES = [0, 2, 4, 1]

def _config(tmp_path: Path) -> ServerConfig:
    counter = 0

    def tokens() -> str:
        nonlocal counter
        counter += 1
        return f"tok{counter}"

    async def no_sleep(_delay: float) -> None:
        raise AssertionError("manual-clock tests must never sleep")

    return ServerConfig(
        seed=11,
        start_day=348,
        manual_clock=True,
        archive_path=tmp_path / "hearth.sqlite",
        token_factory=tokens,
        sleep_fn=no_sleep,
    )

def _until(socket: object, kind: str, limit: int = 512) -> dict[str, object]:
    for _ in range(limit):
        message = socket.receive_json()  # type: ignore[attr-defined]
        if message.get("t") == kind:
            return message
    raise AssertionError(f"no {kind!r} frame within {limit} messages")

def _until_draft(socket: object, limit: int = 512) -> dict[str, object]:
    for _ in range(limit):
        message = socket.receive_json()  # type: ignore[attr-defined]
        if message.get("t") == "draft" and message.get("steps"):
            return message
    raise AssertionError("no non-empty draft frame")

def _until_state(socket: object, present: bool, limit: int = 512) -> dict[str, object]:
    for _ in range(limit):
        message = socket.receive_json()  # type: ignore[attr-defined]
        if message.get("t") == "state" and bool(message.get("stage_present")) is present:
            return message
    raise AssertionError(f"no state with stage_present={present}")

def _drain_until(socket: object, kind: str, limit: int = 512) -> list[object]:
    seen: list[object] = []
    for _ in range(limit):
        message = socket.receive_json()  # type: ignore[attr-defined]
        seen.append(message.get("t"))
        if message.get("t") == kind:
            return seen
    raise AssertionError(f"no {kind!r} frame while draining")

def _set_trust(session: object, values: dict[tuple[int, int], float]) -> None:
    from singing_circle._engine.tribe import TrustGraph

    circle = session.circle  # type: ignore[attr-defined]
    names = circle.names
    rows = [[0.0 if i == j else 0.5 for j in range(len(names))] for i in range(len(names))]
    for (sender, recipient), value in values.items():
        rows[sender][recipient] = value
    session.circle = TrustGraph(names, tuple(tuple(row) for row in rows))  # type: ignore[attr-defined]

@unittest.skipUnless(_HAS_EXTRAS, "fastapi.testclient (server extra) not installed")
class TestPortedM55StageModePy(unittest.TestCase):
    def test_observer_boots_an_empty_room_without_a_seat(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client, contextlib.ExitStack() as stack:
            tv = stack.enter_context(client.websocket_connect("/ws/room/hearth"))
            tv.send_json({"t": "join", "name": "Hearth", "observer": True})
            welcome = tv.receive_json()
            assert welcome["t"] == "welcome"
            assert welcome["seat"] is None
            assert welcome["seat_token"] is None
            assert welcome["observer"] is True

            empty = _until(tv, "state")
            assert empty["stage_present"] is True
            assert empty["day"] == 348
            assert all(seat["connected"] is False for seat in empty["seats"])

            room = client.app.state.registry.get("hearth")
            assert room is not None and room.session is not None
            assert room.connected_count() == 0
            assert client.app.state.hub.stage_present("hearth") is True

            phone = stack.enter_context(client.websocket_connect("/ws/room/hearth"))
            phone.send_json({"t": "join", "name": "Uma"})
            seated = phone.receive_json()
            assert seated["seat"] == 0
            assert seated["seat_token"] == "tok1"
            assert seated["observer"] is False

            joined = _until(phone, "state")
            assert joined["stage_present"] is True
            assert joined["seats"][0]["connected"] is True
            tv_state = _until_state(tv, True)
            assert tv_state["seats"][0]["connected"] is True
            assert room.connected_count() == 1
            assert room.seats[6].connected is False

    def test_observer_never_receives_drafts_but_players_do(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client, contextlib.ExitStack() as stack:
            a = stack.enter_context(client.websocket_connect("/ws/room/drafts"))
            a.send_json({"t": "join", "name": "Uma"})
            assert a.receive_json()["seat"] == 0
            _until(a, "state")
            b = stack.enter_context(client.websocket_connect("/ws/room/drafts"))
            b.send_json({"t": "join", "name": "Kal"})
            assert b.receive_json()["seat"] == 1
            _until(a, "state")
            _until(b, "state")
            tv = stack.enter_context(client.websocket_connect("/ws/room/drafts"))
            tv.send_json({"t": "join", "name": "Hearth", "observer": True})
            assert tv.receive_json()["observer"] is True
            _until(tv, "state")
            _until(a, "state")  # observer join fan-out to the players

            room = client.app.state.registry.get("drafts")
            assert room is not None and room.session is not None
            _set_trust(room.session, {(0, 1): 0.70, (1, 0): 0.70})

            a.send_json({"t": "stage", "steps": [[0, 0]], "glyph": None})
            draft = _until_draft(b)
            assert draft["visibility"] == "full" and draft["steps"] == [[0, 0]]

            tv.send_json({"t": "ping"})
            seen = _drain_until(tv, "pong")
            assert "draft" not in seen, seen

    def test_committed_score_and_glyph_reach_the_observer(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client, contextlib.ExitStack() as stack:
            a = stack.enter_context(client.websocket_connect("/ws/room/commit"))
            a.send_json({"t": "join", "name": "Uma"})
            assert a.receive_json()["seat"] == 0
            _until(a, "state")
            b = stack.enter_context(client.websocket_connect("/ws/room/commit"))
            b.send_json({"t": "join", "name": "Kal"})
            assert b.receive_json()["seat"] == 1
            _until(a, "state")
            _until(b, "state")
            tv = stack.enter_context(client.websocket_connect("/ws/room/commit"))
            tv.send_json({"t": "join", "name": "Hearth", "observer": True})
            assert tv.receive_json()["observer"] is True
            _until_state(tv, True)
            _until(a, "state")  # observer join fan-out to the players

            a.send_json(
                {"t": "stage", "steps": [[0, 0], [4, 2]], "glyph": "offer_feast"}
            )
            _until_draft(b)
            response = client.post("/api/rooms/commit/tick", params={"beats": 16})
            assert response.status_code == 200

            expected = [[0, 0, 0], [0, 4, 2]]
            observed = None
            for _ in range(512):
                frame = tv.receive_json()
                if frame.get("t") == "state" and frame.get("score") == expected:
                    observed = frame
                    break
            assert observed is not None
            player_state = _until(a, "state")
            assert player_state["score"] == expected

            glyph = _until(tv, "glyph")
            assert glyph["seat"] == 0 and glyph["intent"] == "offer_feast"
            health = client.get("/health").json()
            assert health["rooms"][0]["connected"] == 2

    def test_observer_sees_the_committed_tablet(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client, contextlib.ExitStack() as stack:
            tv = stack.enter_context(client.websocket_connect("/ws/room/gate"))
            tv.send_json({"t": "join", "name": "Hearth", "observer": True})
            assert tv.receive_json()["observer"] is True
            _until(tv, "state")

            sockets = []
            for name in ("Uma", "Kal", "Nim"):
                socket = stack.enter_context(client.websocket_connect("/ws/room/gate"))
                socket.send_json({"t": "join", "name": name})
                assert socket.receive_json()["t"] == "welcome"
                sockets.append(socket)

            day_states: list[dict[str, object]] = []
            for day in range(13):
                if day == 0:
                    sockets[1].send_json(
                        {
                            "t": "glyph",
                            "intent": "warn_drought",
                            "target": "brine_flats",
                            "tones": TONES,
                        }
                    )
                sockets[0].send_json(
                    {
                        "t": "glyph",
                        "intent": "offer_feast",
                        "target": "brine_flats",
                        "tones": TONES,
                    }
                )
                latest: dict[str, object] | None = None
                for beat in range(16):
                    if beat in PHASES:
                        index = PHASES.index(beat)
                        sockets[index % 3].send_json(
                            {"t": "note", "stone": STONES[index]}
                        )
                    response = client.post("/api/rooms/gate/tick", params={"beats": 1})
                    assert response.status_code == 200
                    payload = response.json()
                    if payload["days"]:
                        latest = payload["days"][-1]
                assert latest is not None
                day_states.append(latest)
                for socket in sockets:
                    _until(socket, "state")

            tablet = _until(tv, "tablet")
            assert tablet["verified"] is True
            assert tablet["tablet"]["fired_day"] == 361
            assert day_states[-1]["wayeb"] is True
            listed = client.get("/api/tablets", params={"room_id": "gate"}).json()
            assert listed["count"] == 1
            assert listed["tablets"][0]["tablet_hash"] == tablet["tablet"]["tablet_hash"]

    def test_observer_read_only_frames_are_rejected_without_mutation(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client, contextlib.ExitStack() as stack:
            player = stack.enter_context(client.websocket_connect("/ws/room/readonly"))
            player.send_json({"t": "join", "name": "Uma"})
            assert player.receive_json()["seat"] == 0
            _until(player, "state")
            tv = stack.enter_context(client.websocket_connect("/ws/room/readonly"))
            tv.send_json({"t": "join", "name": "Hearth", "observer": True})
            assert tv.receive_json()["observer"] is True
            _until_state(tv, True)

            room = client.app.state.registry.get("readonly")
            assert room is not None and room.session is not None
            session = room.session
            before = (
                session.window,
                session.clock.beat,
                dict(session.staged_patterns),
                dict(session.active_patterns),
                dict(session.glyphs_this_window),
            )
            seats_before = tuple(
                (slot.index, slot.name, slot.connected) for slot in room.seats
            )

            for frame in (
                {"t": "stage", "steps": [[0, 0]], "glyph": None},
                {"t": "note", "stone": 1},
                {"t": "glyph", "intent": "offer_feast", "tones": TONES},
                {"t": "reset"},
            ):
                tv.send_json(frame)
                rejection = _until(tv, "reject")
                assert rejection["code"] == "observer_readonly"

            after = (
                session.window,
                session.clock.beat,
                dict(session.staged_patterns),
                dict(session.active_patterns),
                dict(session.glyphs_this_window),
            )
            assert after == before
            assert (
                tuple((slot.index, slot.name, slot.connected) for slot in room.seats)
                == seats_before
            )
            assert client.app.state.registry.get("readonly") is room
            assert room.session is session

            tv.send_json({"t": "ping"})
            assert _until(tv, "pong")["t"] == "pong"
            player.send_json({"t": "note", "stone": 2})
            note = _until(tv, "note")
            assert note["seat"] == 0 and note["stone"] == 2

    def test_observer_disconnect_clears_stage_present_without_losing_seats(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client, contextlib.ExitStack() as stack:
            player = stack.enter_context(client.websocket_connect("/ws/room/leave"))
            player.send_json({"t": "join", "name": "Uma"})
            assert player.receive_json()["seat"] == 0
            _until(player, "state")
            tv = stack.enter_context(client.websocket_connect("/ws/room/leave"))
            tv.send_json({"t": "join", "name": "Hearth", "observer": True})
            assert tv.receive_json()["observer"] is True
            assert _until_state(player, True)["stage_present"] is True

            tv.close()

            cleared = _until_state(player, False)
            assert cleared["seats"][0]["connected"] is True
            assert cleared["seats"][6]["connected"] is False
            room = client.app.state.registry.get("leave")
            assert room is not None
            assert room.connected_count() == 1
            assert client.app.state.hub.stage_present("leave") is False

    def test_failed_observer_broadcast_waits_for_the_socket_finalizer(self) -> None:
        hub = RoomHub()

        class DeadSocket:
            async def send_json(self, _payload: object) -> None:
                raise RuntimeError("closed")

        dead = DeadSocket()
        hub.register_observer("edge", dead)  # type: ignore[arg-type]
        asyncio.run(hub.broadcast("edge", {"t": "state"}))
        # The finalizer, not the broadcast failure path, owns the stage_present edge.
        assert hub.stage_present("edge") is True

    def test_second_observer_release_keeps_stage_present_true(self) -> None:
        hub = RoomHub()
        first = SimpleNamespace()
        second = SimpleNamespace()
        hub.register_observer("twin", first)  # type: ignore[arg-type]
        hub.register_observer("twin", second)  # type: ignore[arg-type]
        room = SimpleNamespace(session=None)
        assert asyncio.run(_release_observer("twin", room, hub, second)) is False  # type: ignore[arg-type]
        assert hub.stage_present("twin") is True
        assert asyncio.run(_release_observer("twin", room, hub, first)) is True  # type: ignore[arg-type]
        assert hub.stage_present("twin") is False

    def test_observer_does_not_disturb_the_autonomous_trickster(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client, contextlib.ExitStack() as stack:
            tv = stack.enter_context(client.websocket_connect("/ws/room/trick"))
            tv.send_json({"t": "join", "name": "Hearth", "observer": True})
            assert tv.receive_json()["observer"] is True
            _until(tv, "state")

            a = stack.enter_context(client.websocket_connect("/ws/room/trick"))
            a.send_json({"t": "join", "name": "Uma"})
            assert a.receive_json()["seat"] == 0
            _until(a, "state")
            b = stack.enter_context(client.websocket_connect("/ws/room/trick"))
            b.send_json({"t": "join", "name": "Kal"})
            assert b.receive_json()["seat"] == 1
            _until(a, "state")
            _until(b, "state")

            a.send_json({"t": "stage", "steps": [[0, 0]], "glyph": None})
            _until_draft(b)
            b.send_json({"t": "stage", "steps": [[8, 0]], "glyph": None})
            _until_draft(a)

            first = client.post("/api/rooms/trick/tick", params={"beats": 16})
            assert first.status_code == 200
            state1 = first.json()["days"][-1]
            assert state1["score"] == [[0, 0, 0], [1, 8, 0]]
            assert not [row for row in state1["score"] if row[0] == 6]

            second = client.post("/api/rooms/trick/tick", params={"beats": 16})
            assert second.status_code == 200
            state2 = second.json()["days"][-1]
            seat6 = [row for row in state2["score"] if row[0] == 6]
            assert 2 <= len(seat6) <= 3
            assert state2["seats"][6]["connected"] is False
            assert client.app.state.hub.stage_present("trick") is True


if __name__ == "__main__":
    unittest.main()
