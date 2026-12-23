"""The M4 exit gate: concurrent players, drought -> feast -> Wayeb' -> tablet."""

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
        archive_path=tmp_path / "gate.sqlite",
        token_factory=tokens,
        sleep_fn=no_sleep,
    )

def _until(socket: object, kind: str, limit: int = 128) -> dict[str, object]:
    for _ in range(limit):
        message = socket.receive_json()  # type: ignore[attr-defined]
        if message["t"] == kind:
            return message
    raise AssertionError(f"no {kind!r} frame within {limit} messages")

@unittest.skipUnless(_HAS_EXTRAS, "fastapi.testclient (server extra) not installed")
class TestPortedM4ExitGatePy(unittest.TestCase):
    def test_drought_feast_wayeb_and_trecena_tablet(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        app = create_app(_config(tmp_path))
        with TestClient(app) as client, contextlib.ExitStack() as stack:
            sockets = []
            for name in ("Uma", "Kal", "Nim"):
                socket = stack.enter_context(client.websocket_connect("/ws/room/gate"))
                socket.send_json({"t": "join", "name": name})
                welcome = socket.receive_json()
                assert welcome["t"] == "welcome"
                sockets.append(socket)

            day_states: list[dict[str, object]] = []
            tablet_envelopes: list[dict[str, object]] = []
            for day in range(13):
                if day == 0:
                    sockets[1].send_json(
                        {"t": "glyph", "intent": "warn_drought", "target": "brine_flats", "tones": TONES}
                    )
                sockets[0].send_json(
                    {"t": "glyph", "intent": "offer_feast", "target": "brine_flats", "tones": TONES}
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
                        tablet_envelopes.extend(payload["tablets"])
                assert latest is not None
                day_states.append(latest)
                for socket in sockets:
                    _until(socket, "state")
            for socket in sockets:
                tablet_envelopes.append(_until(socket, "tablet"))

            assert len(
                {envelope["tablet"]["tablet_hash"] for envelope in tablet_envelopes}
            ) == 1
            assert len(tablet_envelopes) == 4  # one tick response + three broadcasts
            envelope = tablet_envelopes[0]
            tablet_hash = envelope["tablet"]["tablet_hash"]
            listed = client.get("/api/tablets", params={"room_id": "gate"}).json()
            lineage = client.get("/api/tablets", params={"hash": tablet_hash}).json()
            missing = client.get("/api/tablets", params={"hash": "missing"}).status_code

        first = day_states[0]
        assert all(biome["famine"] for biome in first["biomes"])
        assert first["warnings"] == ["brine_flats"]
        assert any(event["kind"] == "feast" for event in first["events"])
        assert day_states[-1]["wayeb"] is True

        assert envelope["verified"] is True
        assert envelope["fold"] >= 8
        assert envelope["tablet"]["fired_day"] == 361
        assert envelope["trecena"]["start_day"] == 349
        assert envelope["trecena"]["positive_days"] >= 10
        assert envelope["parent_hash"] is None

        assert listed["count"] == 1
        assert listed["tablets"][0]["tablet_hash"] == tablet_hash
        assert listed["tablets"][0]["verified"] is True
        assert lineage["count"] == 1
        assert lineage["tablets"][0]["parent_hash"] is None
        assert missing == 404


if __name__ == "__main__":
    unittest.main()
