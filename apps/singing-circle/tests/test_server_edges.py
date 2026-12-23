"""Server edge cases: seven seats, rejections, leave, reset and frame size."""

from __future__ import annotations

import unittest
import shutil
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import contextlib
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
        "manual_clock": True,
        "start_day": 348,
        "seed": 11,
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
    raise AssertionError(f"no {kind!r} frame")

@unittest.skipUnless(_HAS_EXTRAS, "fastapi.testclient (server extra) not installed")
class TestPortedServerEdgesPy(unittest.TestCase):
    def test_seven_clients_fill_the_circle(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client, contextlib.ExitStack() as stack:
            seats = []
            for name in ("A", "B", "C", "D", "E", "F", "G"):
                socket = stack.enter_context(client.websocket_connect("/ws/room/seven"))
                socket.send_json({"t": "join", "name": name})
                seats.append(socket.receive_json()["seat"])
            assert seats == list(range(7))
            assert len(client.get("/health").json()["rooms"]) == 1

    def test_unknown_ritual_is_rejected_with_structured_feedback(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client, client.websocket_connect(
            "/ws/room/r1"
        ) as socket:
            socket.send_json({"t": "join", "name": "Uma"})
            socket.receive_json()
            _until(socket, "state")
            socket.send_json({"t": "glyph", "intent": "shout", "tones": [0, 2, 4, 1]})
            rejection = _until(socket, "reject")
            assert rejection["code"] == "symbol"
            assert rejection["intent"] == "shout"

    def test_leave_frees_the_seat_for_the_next_join(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client, contextlib.ExitStack() as stack:
            first = stack.enter_context(client.websocket_connect("/ws/room/r1"))
            first.send_json({"t": "join", "name": "Uma"})
            first.receive_json()
            first.send_json({"t": "leave"})
            _until(first, "bye")
            second = stack.enter_context(client.websocket_connect("/ws/room/r1"))
            second.send_json({"t": "join", "name": "Kal"})
            assert second.receive_json()["seat"] == 0

    def test_reset_from_a_non_host_is_denied(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client, contextlib.ExitStack() as stack:
            host = stack.enter_context(client.websocket_connect("/ws/room/r1"))
            host.send_json({"t": "join", "name": "Host"})
            host.receive_json()
            guest = stack.enter_context(client.websocket_connect("/ws/room/r1"))
            guest.send_json({"t": "join", "name": "Guest"})
            guest.receive_json()
            guest.send_json({"t": "reset"})
            denial = _until(guest, "error")
            assert denial["code"] == "reset_denied"

    def test_oversized_frame_closes_the_socket(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path, max_message_bytes=64))) as client, client.websocket_connect(
            "/ws/room/r1"
        ) as socket:
            socket.send_json({"t": "join", "name": "Uma"})
            socket.receive_json()
            _until(socket, "state")
            socket.send_json({"t": "glyph", "intent": "offer_feast", "tones": list(range(40))})
            error_frame = _until(socket, "error")
            assert error_frame["code"] == "too_large"
            with self.assertRaises(WebSocketDisconnect):
                socket.receive_json()


if __name__ == "__main__":
    unittest.main()
