"""Room and seat lifecycle: deterministic scaling, tokens, grace, reset."""

from __future__ import annotations

import unittest
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

from types import SimpleNamespace
from singing_circle.world.config import ServerConfig
from singing_circle.world.rooms import (
    SEAT_LAYOUT,
    Room,
    RoomRegistry,
    sanitize_name,
    validate_room_id,
)

class _Archive:
    def count(self, room_id: str) -> int:
        return 0

class _Session:
    world = SimpleNamespace(day_index=0)
    archive = _Archive()

    def is_wayeb(self) -> bool:
        return False

def _factory(room_id: str, seat_views: object) -> _Session:
    return _Session()

def _tokens() -> object:
    counter = 0

    def next_token() -> str:
        nonlocal counter
        counter += 1
        return f"tok{counter}"

    return next_token

def _room(capacity: int = 7, grace: float = 10.0) -> Room:
    config = ServerConfig(
        manual_clock=True,
        capacity=capacity,
        reconnect_grace_s=grace,
        token_factory=_tokens(),
    )
    return Room("room_a", config, session_factory=_factory, token_factory=config.token_factory)

class TestPortedRoomsPy(unittest.TestCase):
    def test_seat_layout_is_two_per_valley_then_the_trickster(self) -> None:
        assert SEAT_LAYOUT[0] == ("river_clay", "valley")
        assert SEAT_LAYOUT[1] == ("brine_flats", "valley")
        assert SEAT_LAYOUT[2] == ("oak_ridge", "valley")
        assert SEAT_LAYOUT[-1] == ("oak_ridge", "trickster")
        assert sum(1 for _biome, role in SEAT_LAYOUT[:6] if role == "valley") == 6
        for biome in ("river_clay", "brine_flats", "oak_ridge"):
            assert [b for b, role in SEAT_LAYOUT[:6] if role == "valley"].count(biome) == 2

    def test_one_to_seven_players_scale_deterministically(self) -> None:
        room = _room()
        seats = [room.join(f"p{index}", None, 0).seat for index in range(7)]
        assert seats == [0, 1, 2, 3, 4, 5, 6]
        assert room.seat_views()[6].role == "trickster"
        assert room.join("eighth", None, 0).ok is False

    def test_capacity_limits_the_round(self) -> None:
        room = _room(capacity=2)
        assert room.join("a", None, 0).seat == 0
        assert room.join("b", None, 0).seat == 1
        assert room.join("c", None, 0).reason == "room_full"

    def test_token_reclaims_the_same_seat_after_a_disconnect(self) -> None:
        room = _room()
        first = room.join("Uma", None, 0)
        room.disconnect(0, 1.0)
        reconnected = room.join("Uma", first.seat_token, 2.0)
        assert reconnected.ok and reconnected.reconnected and not reconnected.replaced
        assert reconnected.seat == 0
        assert room.host_seat() == 0

    def test_token_takeover_closes_the_old_socket_semantics(self) -> None:
        room = _room()
        first = room.join("Uma", None, 0)
        again = room.join("Uma", first.seat_token, 1.0)
        assert again.reconnected is True
        assert again.replaced is True

    def test_grace_holds_then_releases_the_seat(self) -> None:
        room = _room(grace=10.0)
        room.join("Uma", None, 0)
        room.disconnect(0, 0.0)
        held = room.join("Kal", None, 5.0)
        assert held.seat == 1
        released = room.join("Nim", None, 11.0)
        assert released.seat == 0

    def test_leave_frees_immediately_and_invalidates_the_token(self) -> None:
        room = _room()
        first = room.join("Uma", None, 0)
        room.leave(0)
        assert room.join("Uma", first.seat_token, 1.0).seat == 0
        assert room.join("Kal", None, 1.0).seat == 1

    def test_reset_clears_tokens_and_the_session(self) -> None:
        room = _room()
        first = room.join("Uma", None, 0)
        room.reset()
        assert room.session is None
        assert room.join("Uma", first.seat_token, 1.0).seat == 0

    def test_host_transfers_to_the_lowest_connected_seat(self) -> None:
        room = _room()
        room.join("Uma", None, 0)
        room.join("Kal", None, 0)
        room.disconnect(0, 1.0)
        assert room.host_seat() == 1

    def test_room_ids_are_validated(self) -> None:
        assert validate_room_id("night-1") == "night-1"
        for bad in ("", "UPPER", "has space", "x" * 40):
            with self.assertRaises(ValueError):
                validate_room_id(bad)

    def test_names_are_sanitised(self) -> None:
        assert sanitize_name("  Uma   the\tWise  ", "") == "Uma the Wise"
        assert sanitize_name("", "Voice 1") == "Voice 1"
        assert len(sanitize_name("x" * 100, "")) == 32

    def test_registry_creates_and_resets_by_room_id(self) -> None:
        config = ServerConfig(manual_clock=True)
        registry = RoomRegistry(config, _factory)
        room = registry.get_or_create("night")
        assert registry.get("night") is room
        fresh = registry.reset("night")
        assert fresh is not room and registry.get("night") is fresh
        assert registry.health()["status"] == "ok"


if __name__ == "__main__":
    unittest.main()
