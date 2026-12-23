"""Multi-client WebSocket hub: join, seats, fan-out, reconnects, guards."""

from __future__ import annotations

import unittest
import shutil
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import asyncio
import contextlib
import time
from pathlib import Path
from singing_circle.world.config import ServerConfig
from singing_circle.world.server import create_app

try:  # optional [server]/[stage] extra
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect
    _HAS_EXTRAS = True
except Exception:  # pragma: no cover - extra not installed
    TestClient = None
    WebSocketDisconnect = None
    _HAS_EXTRAS = False

def _config(tmp_path: Path, **over: object) -> ServerConfig:
    counter = 0

    def tokens() -> str:
        nonlocal counter
        counter += 1
        return f"tok{counter}"

    base: dict[str, object] = {
        "seed": 11,
        "start_day": 348,
        "manual_clock": True,
        "archive_path": tmp_path / "hub.sqlite",
        "token_factory": tokens,
    }
    base.update(over)
    return ServerConfig(**base)  # type: ignore[arg-type]

def _until(socket: object, kind: str, limit: int = 64) -> dict[str, object]:
    for _ in range(limit):
        message = socket.receive_json()  # type: ignore[attr-defined]
        if message["t"] == kind:
            return message
    raise AssertionError(f"no {kind!r} frame within {limit} messages")

def _until_draft(socket: object, seat: int, limit: int = 80) -> dict[str, object]:
    for _ in range(limit):
        message = socket.receive_json()  # type: ignore[attr-defined]
        if (
            message.get("t") == "draft"
            and message.get("seat") == seat
            and message.get("steps")
        ):
            return message
    raise AssertionError(f"no draft for seat {seat}")

def _set_trust(session: object, values: dict[tuple[int, int], float]) -> None:
    from singing_circle._engine.tribe import TrustGraph

    circle = session.circle  # type: ignore[attr-defined]
    names = circle.names
    rows = [[0.0 if i == j else 0.5 for j in range(len(names))] for i in range(len(names))]
    for (sender, recipient), value in values.items():
        rows[sender][recipient] = value
    session.circle = TrustGraph(names, tuple(tuple(row) for row in rows))  # type: ignore[attr-defined]

@unittest.skipUnless(_HAS_EXTRAS, "fastapi.testclient (server extra) not installed")
class TestPortedServerWsPy(unittest.TestCase):
    def test_health_and_empty_tablets(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client:
            health = client.get("/health").json()
            assert health["status"] == "ok" and health["protocol"] == 1
            assert health["rooms"] == []
            root = client.get("/")
            assert root.status_code == 200
            assert root.headers["content-type"].startswith("text/html")
            assert "daykeeper" in root.text.lower()
            assert client.get("/api/tablets").json() == {"count": 0, "tablets": []}

    def test_join_grants_a_seat_and_broadcasts_state(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client, client.websocket_connect(
            "/ws/room/r1"
        ) as socket:
            socket.send_json({"t": "join", "name": "Uma"})
            welcome_frame = socket.receive_json()
            assert welcome_frame["t"] == "welcome"
            assert welcome_frame["seat"] == 0
            assert welcome_frame["seat_token"] == "tok1"
            assert welcome_frame["biome"] == "river_clay"
            state = _until(socket, "state")
            assert state["seats"][0]["connected"] is True
            assert "offer_feast" in state["seats"][0]["legal"]

    def test_three_clients_take_deterministic_seats_and_hear_notes(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client, contextlib.ExitStack() as stack:
            sockets = []
            welcomes = []
            for name in ("Uma", "Kal", "Nim"):
                socket = stack.enter_context(client.websocket_connect("/ws/room/r1"))
                socket.send_json({"t": "join", "name": name})
                welcomes.append(socket.receive_json())
                sockets.append(socket)
            assert [welcome["seat"] for welcome in welcomes] == [0, 1, 2]

            sockets[0].send_json({"t": "note", "stone": 3})
            for socket in sockets:
                note = _until(socket, "note")
                assert note["seat"] == 0 and note["stone"] == 3
                assert note["beat_phase"] == 0

    def test_manual_tick_closes_a_day_and_broadcasts_state(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client, client.websocket_connect(
            "/ws/room/r1"
        ) as socket:
            socket.send_json({"t": "join", "name": "Uma"})
            socket.receive_json()
            _until(socket, "state")
            response = client.post("/api/rooms/r1/tick", params={"beats": 16})
            assert response.status_code == 200
            payload = response.json()
            assert payload["beats"] == 16 and len(payload["days"]) == 1
            assert payload["days"][0]["day"] == 349
            state = _until(socket, "state")
            assert state["day"] == 349

    def test_token_reclaims_the_same_seat_after_reconnect(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client:
            with client.websocket_connect("/ws/room/r1") as first:
                first.send_json({"t": "join", "name": "Uma"})
                token = first.receive_json()["seat_token"]
            with client.websocket_connect("/ws/room/r1") as again:
                again.send_json({"t": "join", "name": "Uma", "seat_token": token})
                welcome_frame = again.receive_json()
                assert welcome_frame["seat"] == 0
                assert welcome_frame["reconnected"] is True

    def test_room_full_is_refused_cleanly(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path, capacity=2))) as client:
            with client.websocket_connect("/ws/room/r1") as a:
                a.send_json({"t": "join", "name": "A"})
                a.receive_json()
            with client.websocket_connect("/ws/room/r1") as b:
                b.send_json({"t": "join", "name": "B"})
                b.receive_json()
            with client.websocket_connect("/ws/room/r1") as c:
                c.send_json({"t": "join", "name": "C"})
                error_frame = c.receive_json()
                assert error_frame["code"] == "room_full"
                with self.assertRaises(WebSocketDisconnect):
                    c.receive_json()

    def test_malformed_frame_does_not_kill_the_socket(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client, client.websocket_connect(
            "/ws/room/r1"
        ) as socket:
            socket.send_json({"t": "join", "name": "Uma"})
            socket.receive_json()
            _until(socket, "state")
            socket.send_text("not json")
            error_frame = _until(socket, "error")
            assert error_frame["code"] == "malformed"
            socket.send_json({"t": "ping"})
            assert _until(socket, "pong")["t"] == "pong"

    def test_tick_is_disabled_without_manual_clock(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        async def never(_delay: float) -> None:
            await asyncio.Event().wait()

        config = _config(tmp_path, manual_clock=False, sleep_fn=never)
        with TestClient(create_app(config)) as client:
            assert client.post("/api/rooms/r1/tick").status_code == 409

    def test_second_join_fans_out_both_connected_seats(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client, client.websocket_connect(
            "/ws/room/r1"
        ) as a:
                a.send_json({"t": "join", "name": "Uma"})
                assert a.receive_json()["t"] == "welcome"
                first = _until(a, "state")
                assert first["seats"][0]["connected"] is True
                with client.websocket_connect("/ws/room/r1") as b:
                    b.send_json({"t": "join", "name": "Kal"})
                    assert b.receive_json()["t"] == "welcome"
                    joined_a = _until(a, "state")
                    joined_b = _until(b, "state")
                    for joined in (joined_a, joined_b):
                        assert [seat["seat"] for seat in joined["seats"][:2]] == [0, 1]
                        assert [seat["connected"] for seat in joined["seats"][:2]] == [
                            True,
                            True,
                        ]
                        assert joined["seats"][0]["name"] == "Uma"
                        assert joined["seats"][1]["name"] == "Kal"

    def test_leave_fans_out_the_released_seat(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client, client.websocket_connect(
            "/ws/room/r1"
        ) as a:
                a.send_json({"t": "join", "name": "Uma"})
                assert a.receive_json()["t"] == "welcome"
                _until(a, "state")
                with client.websocket_connect("/ws/room/r1") as b:
                    b.send_json({"t": "join", "name": "Kal"})
                    assert b.receive_json()["t"] == "welcome"
                    _until(a, "state")
                    _until(b, "state")
                    b.send_json({"t": "leave"})
                    assert _until(b, "bye")["reason"] == "left"
                    released = _until(a, "state")
                    assert released["seats"][1]["connected"] is False
                    assert released["seats"][1]["name"] == ""

    def test_replaced_socket_cannot_clobber_the_reconnected_seat(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client, client.websocket_connect(
            "/ws/room/r1"
        ) as a:
                a.send_json({"t": "join", "name": "Uma"})
                assert a.receive_json()["t"] == "welcome"
                _until(a, "state")
                with client.websocket_connect("/ws/room/r1") as b:
                    b.send_json({"t": "join", "name": "Kal"})
                    token = b.receive_json()["seat_token"]
                    _until(a, "state")
                    _until(b, "state")
                    with client.websocket_connect("/ws/room/r1") as again:
                        again.send_json(
                            {"t": "join", "name": "Kal", "seat_token": token}
                        )
                        welcome = again.receive_json()
                        assert welcome["seat"] == 1
                        assert welcome["reconnected"] is True
                        assert _until(b, "bye")["reason"] == "replaced"
                        b.close()
                        time.sleep(0.05)
                        room = client.app.state.registry.get("r1")
                        assert room is not None
                        assert room.seats[1].connected is True
                        assert client.app.state.hub.socket_for("r1", 1) is not None

    def test_staged_loop_trusted_drafts_arm_and_commit(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client, contextlib.ExitStack() as stack:
            a = stack.enter_context(client.websocket_connect("/ws/room/r1"))
            a.send_json({"t": "join", "name": "Uma"})
            assert a.receive_json()["t"] == "welcome"
            _until(a, "state")
            b = stack.enter_context(client.websocket_connect("/ws/room/r1"))
            b.send_json({"t": "join", "name": "Kal"})
            assert b.receive_json()["t"] == "welcome"
            _until(a, "state")
            _until(b, "state")

            room = client.app.state.registry.get("r1")
            assert room is not None and room.session is not None
            _set_trust(room.session, {(0, 1): 0.70, (1, 0): 0.40})

            a.send_json({"t": "stage", "steps": [[0, 0], [4, 2]], "glyph": None})
            full = _until_draft(b, 0)
            assert full["visibility"] == "full"
            assert full["steps"] == [[0, 0], [4, 2]]

            b.send_json({"t": "stage", "steps": [[2, 1]], "glyph": None})
            rhythm = _until_draft(a, 1)
            assert rhythm["visibility"] == "rhythm"
            assert rhythm["steps"] == [[2, None]]

            a.send_json(
                {"t": "stage", "steps": [[0, 0], [4, 2]], "glyph": "offer_feast"}
            )
            assert _until_draft(b, 0)["glyph"] == "offer_feast"
            response = client.post("/api/rooms/r1/tick", params={"beats": 16})
            assert response.status_code == 200
            state_a = _until(a, "state")
            state_b = _until(b, "state")
            assert state_a["score"] == [[0, 0, 0], [0, 4, 2], [1, 2, 1]]
            assert state_b["score"] == state_a["score"]
            glyph = _until(a, "glyph")
            assert glyph["seat"] == 0 and glyph["intent"] == "offer_feast"

            response = client.post("/api/rooms/r1/tick", params={"beats": 16})
            assert response.status_code == 200
            persisted = _until(a, "state")
            assert persisted["score"] == state_a["score"]
            assert persisted["day"] == 350


if __name__ == "__main__":
    unittest.main()
