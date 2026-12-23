"""Autonomous Trickster: deterministic counter-steps when Seat 6 is empty."""

from __future__ import annotations

import unittest
import shutil
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

from pathlib import Path
from singing_circle.world.archive_store import ArchiveStore
from singing_circle.world.config import ServerConfig
from singing_circle.world.rooms import SeatView
from singing_circle.world.session import RoomSession
from singing_circle._engine.tribe import load_balance_config

BALANCE = load_balance_config()

def _all_views(*, seat6: bool = False) -> tuple[SeatView, ...]:
    specs = (
        (0, "Uma", "river_clay", "valley"),
        (1, "Kal", "brine_flats", "valley"),
        (2, "Nim", "oak_ridge", "valley"),
        (3, "", "river_clay", "valley"),
        (4, "", "brine_flats", "valley"),
        (5, "", "oak_ridge", "valley"),
        (6, "", "oak_ridge", "trickster"),
    )
    active = {0, 1} | ({6} if seat6 else set())
    return tuple(SeatView(i, n, b, r, i in active) for i, n, b, r in specs)

def _session(path: Path, seat_views) -> RoomSession:
    config = ServerConfig(
        seed=11,
        start_day=348,
        manual_clock=True,
        archive_path=path / "archive.sqlite",
    )
    return RoomSession(
        "r1",
        seat_views,
        config=config,
        balance=BALANCE,
        archive=ArchiveStore(path / "archive.sqlite"),
    )

def _play(session: RoomSession, schedule: dict[int, tuple[int, int]]):
    """Play one full 16-beat bar through the legacy-note ingestion path."""
    outcome = None
    for beat in range(16):
        if beat in schedule:
            seat, stone = schedule[beat]
            assert session.ingest_note(seat, stone).ok
        closed = session.advance_beats(1)
        if closed:
            outcome = closed[-1]
    return outcome

_STAGNANT = {0: (0, 0), 8: (1, 0)}

_DISTINCT = {0: (0, 0), 8: (1, 4)}

_DOMINANT = {0: (0, 0), 2: (0, 2), 4: (0, 3), 6: (0, 4), 8: (0, 1), 12: (1, 2)}

def _seat_six(outcome) -> list[list[int]]:
    return [row for row in outcome.state["score"] if row[0] == 6]

class TestPortedTricksterPy(unittest.TestCase):
    def test_habit_injects_deterministic_open_gap_counter_steps(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path, lambda: _all_views())
        _play(session, _STAGNANT)  # bar 1 hears the monotone loop; no prior decision
        assert session.auto_steps == ()
        outcome = _play(session, _STAGNANT)
        assert outcome is not None
        seat6 = _seat_six(outcome)
        assert 2 <= len(seat6) <= 3
        assert {row[1] for row in seat6}.isdisjoint({0, 8})
        assert all(0 <= row[2] <= 4 for row in seat6)
        assert outcome.metrics.active_seats >= 3
        assert outcome.metrics.habit is False  # the motif was genuinely perturbed
        assert session.auto_active is True
        assert outcome.state["seats"][6]["connected"] is False
        assert outcome.state["seats"][6]["notes"] == len(seat6)

    def test_healthy_motifs_do_not_wake_the_trickster(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path, lambda: _all_views())
        _play(session, _DISTINCT)
        outcome = _play(session, _DISTINCT)
        assert outcome is not None
        assert _seat_six(outcome) == []
        assert session.auto_active is False

    def test_dominance_wakes_the_trickster(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path, lambda: _all_views())
        _play(session, _DOMINANT)
        outcome = _play(session, _DOMINANT)
        assert outcome is not None
        seat6 = _seat_six(outcome)
        assert 2 <= len(seat6) <= 3

    def test_human_seat_six_yields_immediately(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        holder = {"views": _all_views()}
        session = _session(tmp_path, lambda: holder["views"])
        _play(session, _STAGNANT)
        session.auto_steps = ((2, 2),)
        session.auto_active = True
        assert session.state()["score"] == [[6, 2, 2]]
        holder["views"] = _all_views(seat6=True)
        state = session.state()
        assert not [row for row in state["score"] if row[0] == 6]
        assert state["seats"][6]["connected"] is True
        assert session._trickster_active() is False
        outcome = session.advance_beats(16)[0]
        assert _seat_six(outcome) == []

    def test_trickster_steps_are_reproducible(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        left = _session(tmp_path / "left", lambda: _all_views())
        right = _session(tmp_path / "right", lambda: _all_views())
        _play(left, _STAGNANT)
        _play(right, _STAGNANT)
        first = _play(left, _STAGNANT)
        second = _play(right, _STAGNANT)
        assert first is not None and second is not None
        assert first.state["score"] == second.state["score"]
        assert _seat_six(first) and _seat_six(first) == _seat_six(second)


if __name__ == "__main__":
    unittest.main()
