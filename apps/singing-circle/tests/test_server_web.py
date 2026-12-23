"""The M5 static route: client HTML, manifest, icon and degradation guards."""

from __future__ import annotations

import unittest
import shutil
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import json
import re
from pathlib import Path
from singing_circle.world.config import ServerConfig
from singing_circle.world.server import create_app

try:  # optional [server]/[stage] extra
    from fastapi.testclient import TestClient
    _HAS_EXTRAS = True
except Exception:  # pragma: no cover - extra not installed
    TestClient = None
    _HAS_EXTRAS = False

ROOT = Path(__file__).resolve().parents[1]

WEB = ROOT / "web"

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
        "web_dir": WEB,
    }
    base.update(over)
    return ServerConfig(**base)  # type: ignore[arg-type]

def _until(socket: object, kind: str, limit: int = 64) -> dict[str, object]:
    for _ in range(limit):
        message = socket.receive_json()  # type: ignore[attr-defined]
        if message["t"] == kind:
            return message
    raise AssertionError(f"no {kind!r} frame within {limit} messages")

def _protocol() -> dict[str, object]:
    text = (WEB / "index.html").read_text(encoding="utf-8")
    match = re.search(
        r'<script type="application/json" id="protocol">(.*?)</script>',
        text,
        re.DOTALL,
    )
    assert match is not None
    payload: dict[str, object] = json.loads(match.group(1))
    return payload

def _resolve(payload: object, path: str) -> object:
    node: object = payload
    for part in path.split("."):
        if part.endswith("[]"):
            key = part[:-2]
            node = node[key]  # type: ignore[index]
            assert isinstance(node, list) and node, path
            node = node[0]
        else:
            node = node[part]  # type: ignore[index]
    return node

@unittest.skipUnless(_HAS_EXTRAS, "fastapi.testclient (server extra) not installed")
class TestPortedServerWebPy(unittest.TestCase):
    def test_root_serves_the_client_html(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client:
            response = client.get("/")
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/html")
            assert '<canvas id="stage"' in response.text
            assert response.headers["cache-control"] == "no-store"

    def test_root_accepts_room_query_without_validation(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client:
            plain = client.get("/")
            room = client.get("/", params={"room": "night_1"})
            invalid = client.get("/", params={"room": "bad id"})
            assert plain.status_code == room.status_code == invalid.status_code == 200
            assert plain.text == room.text == invalid.text

    def test_manifest_route_serves_pwa_json(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client:
            response = client.get("/manifest.json")
            assert response.status_code == 200
            assert response.headers["content-type"].startswith(
                "application/manifest+json"
            )
            payload = response.json()
            assert payload["display"] == "standalone"
            assert payload["start_url"] in {"./", "/"}
            assert payload["icons"]

    def test_icon_route_serves_svg(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client:
            response = client.get("/icon.svg")
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("image/svg+xml")
            assert response.text.lstrip().startswith("<svg")

    def test_missing_web_assets_return_503_and_health_stays_up(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        config = _config(tmp_path, web_dir=tmp_path / "missing")
        with TestClient(create_app(config)) as client:
            for path in ("/", "/manifest.json", "/icon.svg"):
                response = client.get(path)
                assert response.status_code == 503
                assert response.json()["status"] == "degraded"
            assert client.get("/health").json()["status"] == "ok"
            with client.websocket_connect("/ws/room/missing") as socket:
                socket.send_json({"t": "join", "name": "Uma"})
                assert socket.receive_json()["t"] == "welcome"

    def test_configured_web_dir_is_used(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        web = tmp_path / "web"
        web.mkdir()
        (web / "index.html").write_text("<p>sentinel</p>", encoding="utf-8")
        (web / "manifest.json").write_text('{"name": "sentinel"}', encoding="utf-8")
        (web / "icon.svg").write_text("<svg></svg>", encoding="utf-8")
        with TestClient(create_app(_config(tmp_path, web_dir=web))) as client:
            assert "sentinel" in client.get("/").text
            assert client.get("/manifest.json").json() == {"name": "sentinel"}
            assert client.get("/icon.svg").text == "<svg></svg>"

    def test_live_state_satisfies_the_client_state_contract(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        protocol = _protocol()
        with TestClient(create_app(_config(tmp_path))) as client:
            with client.websocket_connect("/ws/room/contract") as socket:
                socket.send_json({"t": "join", "name": "Uma"})
                socket.receive_json()
                _until(socket, "state")
            response = client.post("/api/rooms/contract/tick", params={"beats": 16})
            assert response.status_code == 200
            state = response.json()["days"][0]
        allowed_null = {"archive.latest", "circle.damping", "circle.dominant_seat", "ancestor"}
        paths = protocol["state_paths"]
        assert isinstance(paths, list)
        for path in paths:
            value = _resolve(state, str(path))
            if str(path) in allowed_null:
                continue
            assert value is not None, path

    def test_m4_routes_still_work(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client:
            health = client.get("/health").json()
            assert health["status"] == "ok" and health["protocol"] == 1
            assert client.get("/api/tablets").json() == {"count": 0, "tablets": []}

    def test_root_accepts_stage_mode_query(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client:
            plain = client.get("/")
            stage = client.get("/", params={"room": "night", "mode": "stage"})
            assert plain.status_code == stage.status_code == 200
            assert plain.text == stage.text
            assert "stage_present" in plain.text

    def test_observer_welcome_and_live_state_stage_present(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with TestClient(create_app(_config(tmp_path))) as client:
            with client.websocket_connect("/ws/room/tv") as socket:
                socket.send_json({"t": "join", "name": "Hearth", "observer": True})
                welcome = socket.receive_json()
                assert welcome["seat"] is None
                assert welcome["seat_token"] is None
                assert welcome["observer"] is True
                state = _until(socket, "state")
                assert state["stage_present"] is True
                assert all(not seat["connected"] for seat in state["seats"])
                response = client.post("/api/rooms/tv/tick", params={"beats": 16})
                assert response.status_code == 200
                days = response.json()["days"]
                assert len(days) == 1 and days[0]["stage_present"] is True
            assert client.app.state.hub.stage_present("tv") is False


if __name__ == "__main__":
    unittest.main()
