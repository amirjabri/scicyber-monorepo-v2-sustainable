"""M5.4: the staged-loop path wakes the autonomous Trickster end-to-end."""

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
    _HAS_EXTRAS = True
except Exception:  # pragma: no cover - extra not installed
    TestClient = None
    _HAS_EXTRAS = False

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
        archive_path=tmp_path / "trickster.sqlite",
        token_factory=tokens,
        sleep_fn=no_sleep,
    )

def _until(socket: object, kind: str, limit: int = 128) -> dict[str, object]:
    for _ in range(limit):
        message = socket.receive_json()  # type: ignore[attr-defined]
        if message["t"] == kind:
            return message
    raise AssertionError(f"no {kind!r} frame")

def _until_draft(socket: object, seat: int, limit: int = 120) -> dict[str, object]:
    for _ in range(limit):
        message = socket.receive_json()  # type: ignore[attr-defined]
        if message.get("t") == "draft" and message.get("seat") == seat and message.get("steps"):
            return message
    raise AssertionError(f"no draft for seat {seat}")

@unittest.skipUnless(_HAS_EXTRAS, "fastapi.testclient (server extra) not installed")
class TestPortedM54TricksterPy(unittest.TestCase):
    def test_stage_path_injects_autonomous_trickster_steps(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        app = create_app(_config(tmp_path))
        with TestClient(app) as client, contextlib.ExitStack() as stack:
            a = stack.enter_context(client.websocket_connect("/ws/room/trick"))
            a.send_json({"t": "join", "name": "Uma"})
            assert a.receive_json()["t"] == "welcome"
            _until(a, "state")
            b = stack.enter_context(client.websocket_connect("/ws/room/trick"))
            b.send_json({"t": "join", "name": "Kal"})
            assert b.receive_json()["t"] == "welcome"
            _until(a, "state")
            _until(b, "state")

            a.send_json({"t": "stage", "steps": [[0, 0]], "glyph": None})
            _until_draft(b, 0)
            b.send_json({"t": "stage", "steps": [[8, 0]], "glyph": None})
            _until_draft(a, 1)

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
            assert state2["score"] == sorted(state2["score"])
            assert state2["circle"]["motif_entropy"] > state1["circle"]["motif_entropy"]


if __name__ == "__main__":
    unittest.main()
