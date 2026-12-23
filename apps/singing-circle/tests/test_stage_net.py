"""M5.6 observer client: join handshake, read-only ingest and dropped drafts."""

from __future__ import annotations

import unittest
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import time
from singing_circle.stage.net import ObserverClient, RoomView, hello_frame

def _state(**over: object) -> dict[str, object]:
    base: dict[str, object] = {
        "t": "state",
        "v": 1,
        "room_id": "night",
        "stage_present": True,
        "day": 361,
        "beat": 7,
        "window": 22,
        "wayeb": True,
        "biomes": [
            {"name": "river_clay", "eco": 0.71, "surplus": 0.6, "famine": False},
            {"name": "brine_flats", "eco": 0.4, "surplus": 0.2, "famine": True},
            {"name": "oak_ridge", "eco": 0.66, "surplus": 0.3, "famine": False},
        ],
        "seats": [
            {"seat": index, "connected": index in {0, 1}, "notes": index, "biome": "river_clay", "role": "valley"}
            for index in range(7)
        ],
        "score": [[0, 0, 0], [0, 4, 2], [1, 8, 4]],
        "trust": {
            "circle": {
                "mean": 0.6,
                "lam2": 1.1,
                "weakest": ["seat_0", "seat_2", 0.55],
                "edges": [["seat_0", "seat_1", 0.7], ["seat_1", "seat_2", 0.55]],
            }
        },
        "alpha": {"regime": "optimal", "alpha": 0.93},
        "circle": {
            "bloom": 0.82,
            "velocity": 0.03,
            "d_eff": 3.9,
            "phase_coherence": 0.8,
            "fracture": False,
            "habit": False,
        },
        "memes": {"clash": 0.21, "harmony": 0.44, "norms": [0.2] * 5, "covenants": 0},
        "ancestor": None,
    }
    base.update(over)
    return base

class TestPortedStageNetPy(unittest.TestCase):
    def test_join_frame_is_the_observer_handshake(self) -> None:
        frame = hello_frame()
        assert frame == {"t": "join", "v": 1, "name": "Hearth-Vulkan", "observer": True}
        assert "seat_token" not in frame
        client = ObserverClient("ws://127.0.0.1:8000/ws/room/night")
        assert client.hello_frame() == frame

    def test_state_ingest_builds_a_room_view(self) -> None:
        client = ObserverClient("ws://x")
        client.ingest(_state())
        view = client.snapshot()
        assert isinstance(view, RoomView)
        assert view.connected is True and view.room_id == "night"
        assert view.day == 361 and view.beat == 7 and view.window == 22
        assert view.wayeb is True and view.regime == "optimal"
        assert abs(view.alpha - 0.93) < 1e-9 and abs(view.d_eff - 3.9) < 1e-9
        assert view.covenants == 0
        assert view.biomes[1] == ("brine_flats", 0.4, 0.2)
        assert view.seats[6] == (6, False, 6)
        assert view.score == ((0, 0, 0), (0, 4, 2), (1, 8, 4))
        assert view.edges == ((0, 1, 0.7), (1, 2, 0.55))
        assert view.weakest_cut == (0, 2, 0.55)
        assert view.ancestor is None

    def test_covenant_and_trickster_rising_edges(self) -> None:
        client = ObserverClient("ws://x")
        client.ingest(_state(memes={"clash": 0.2, "harmony": 0.0, "norms": [], "covenants": 0}))
        assert client.snapshot().covenant_bloom() == 0.0
        client.ingest(_state(memes={"clash": 0.2, "harmony": 0.4, "norms": [], "covenants": 1}))
        view = client.snapshot()
        assert view.covenant_bloom() > 0.9
        assert view.covenant_bloom(now=view.covenant_at + 5.0) == 0.0

        assert view.trickster_pulse() == 0.0
        auto = _state(score=[[0, 0, 0], [6, 2, 1], [6, 10, 3]])
        client.ingest(auto)
        view = client.snapshot()
        assert view.trickster_pulse() > 0.9
        assert view.trickster_pulse(now=view.trickster_at + 5.0) == 0.0

    def test_draft_frames_are_hard_dropped(self) -> None:
        client = ObserverClient("ws://x")
        client.ingest(_state())
        before = client.snapshot()
        draft = {
            "t": "draft",
            "seat": 1,
            "window": 22,
            "visibility": "full",
            "steps": [[0, 3], [4, 1]],
            "glyph": "offer_feast",
        }
        client.ingest(draft)
        assert client.snapshot() == before
        assert client.drafts_dropped == 1
        assert client.frames == 2

    def test_tablet_grid_and_ancestor_are_read_verbatim(self) -> None:
        client = ObserverClient("ws://x")
        grid = [[(row * 16 + col) % 256 for col in range(16)] for row in range(16)]
        client.ingest({"t": "tablet", "tablet": {"tablet_hash": "hash"}, "grid": grid, "verified": True})
        client.ingest(_state(ancestor={"generation": 2, "digest": "hash", "motif": [0, 2, 4], "grid": grid}))
        view = client.snapshot()
        assert view.tablet_hash == "hash"
        assert view.ancestor is not None
        assert len(view.ancestor) == 16 and len(view.ancestor[0]) == 16
        assert view.ancestor[1][2] == 18

    def test_state_ancestor_null_clears_a_stale_rom(self) -> None:
        client = ObserverClient("ws://x")
        grid = [[1 for _ in range(16)] for _ in range(16)]
        client.ingest(_state(ancestor={"generation": 2, "digest": "hash", "motif": [], "grid": grid}))
        assert client.snapshot().ancestor is not None
        client.ingest(_state(ancestor=None))
        assert client.snapshot().ancestor is None

    def test_unknown_frames_and_bye_are_safe(self) -> None:
        client = ObserverClient("ws://x")
        client.ingest({"t": "nonsense"})
        client.ingest({"t": "welcome", "v": 1, "room_id": "night", "seat": None, "observer": True})
        assert client.snapshot().connected is True
        client.ingest({"t": "bye", "reason": "left"})
        assert client.snapshot().connected is False

    def test_close_without_a_thread_is_idempotent(self) -> None:
        client = ObserverClient("ws://x")
        client.close()
        client.close()
        assert client.snapshot().connected is False
        assert isinstance(time.monotonic(), float)


if __name__ == "__main__":
    unittest.main()
