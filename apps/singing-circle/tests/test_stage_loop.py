"""M5.3 staged-loop session semantics: two buffers, trust drafts, bar commits."""

from __future__ import annotations

import unittest
import shutil
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

from pathlib import Path
from singing_circle.world.archive_store import ArchiveStore
from singing_circle.world.config import ServerConfig
from singing_circle.world.rooms import SeatView
from singing_circle.world.session import RoomSession
from singing_circle._engine.tribe import TrustGraph, load_balance_config

BALANCE = load_balance_config()

def _views(count: int = 3) -> tuple[SeatView, ...]:
    specs = (
        (0, "Uma", "river_clay", "valley"),
        (1, "Kal", "brine_flats", "valley"),
        (2, "Nim", "oak_ridge", "valley"),
    )
    return tuple(SeatView(i, n, b, r, True) for i, n, b, r in specs[:count])

def _session(path: Path, *, seats: tuple[SeatView, ...] | None = None) -> RoomSession:
    seats = seats or _views()
    config = ServerConfig(
        seed=11,
        start_day=348,
        manual_clock=True,
        archive_path=path / "archive.sqlite",
    )
    return RoomSession(
        "r1",
        lambda: seats,
        config=config,
        balance=BALANCE,
        archive=ArchiveStore(path / "archive.sqlite"),
    )

def _set_trust(session: RoomSession, values: dict[tuple[int, int], float]) -> None:
    names = session.circle.names
    rows = [[0.0 for _ in names] for _ in names]
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                rows[i][j] = 0.5
    for (sender, recipient), value in values.items():
        rows[sender][recipient] = value
    session.circle = TrustGraph(names, tuple(tuple(row) for row in rows))

class TestPortedStageLoopPy(unittest.TestCase):
    def test_stage_is_canonical_and_persists_across_bars(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        result = session.stage(0, ((4, 1), (0, 3)), None)
        assert result.ok and result.steps == ((0, 3), (4, 1))
        assert session.state()["score"] == []
        first = session.advance_beats(16)[0]
        assert first.state["score"] == [[0, 0, 3], [0, 4, 1]]
        assert first.state["seats"][0]["notes"] == 2
        second = session.advance_beats(16)[0]
        assert second.state["score"] == [[0, 0, 3], [0, 4, 1]]

    def test_clear_stage_empties_the_next_bar(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        assert session.stage(0, ((0, 0),), None).ok
        session.advance_beats(16)
        assert session.stage(0, (), None).ok
        outcome = session.advance_beats(16)[0]
        assert outcome.state["score"] == []

    def test_stage_mode_rejects_legacy_notes(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        assert session.stage(0, ((0, 0),), None).ok
        result = session.ingest_note(0, 1)
        assert not result.ok and result.code == "bad_stage"

    def test_stage_validation_and_cap(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        assert session.stage(0, ((0, 0), (0, 1)), None).code == "bad_stage"
        assert session.stage(0, ((16, 0),), None).code == "bad_stage"
        assert session.stage(0, tuple((i, i % 5) for i in range(9)), None).code == "bad_stage"
        for _ in range(BALANCE.circle.stage_max_updates_per_window):
            assert session.stage(0, ((0, 0),), None).ok
        assert session.stage(0, ((0, 1),), None).code == "bad_stage"

    def test_drafts_are_trust_filtered_and_directional(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        _set_trust(session, {(0, 1): 0.70, (0, 2): 0.40, (1, 0): 0.20})
        assert session.stage(0, ((0, 2), (4, 3)), None).ok
        own = session.draft_for(0, 0)
        full = session.draft_for(0, 1)
        rhythm = session.draft_for(0, 2)
        hidden = session.draft_for(1, 0)
        assert own["visibility"] == "full" and own["steps"] == [[0, 2], [4, 3]]
        assert full["visibility"] == "full" and full["steps"] == [[0, 2], [4, 3]]
        assert rhythm["visibility"] == "rhythm" and rhythm["steps"] == [[0, None], [4, None]]
        assert hidden["visibility"] == "hidden" and hidden["steps"] == []
        _set_trust(session, {(0, 1): 0.20})
        assert session.draft_for(0, 1)["visibility"] == "hidden"

    def test_armed_feast_commits_on_the_bar_line(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        assert session.stage(0, ((0, 0), (4, 2)), "offer_feast").ok
        session.stage(1, ((2, 1),), None)
        outcome = session.advance_beats(16)[0]
        assert outcome.glyph_events and outcome.glyph_events[0]["t"] == "glyph"
        assert outcome.glyph_events[0]["seat"] == 0
        assert 4 <= len(outcome.glyph_events[0]["tones"]) <= 8
        assert any(event["kind"] == "feast" for event in outcome.events)
        assert outcome.state["score"] == [[0, 0, 0], [0, 4, 2], [1, 2, 1]]
        assert not outcome.stage_rejects

    def test_illegal_stage_glyph_is_rejected_atomically(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        result = session.stage(0, ((0, 0),), "propose_covenant")
        assert not result.ok and result.code == "unavailable"
        assert session.state()["score"] == []

    def test_stage_glyph_is_rechecked_at_commit(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        assert session.stage(0, ((0, 0),), "offer_feast").ok
        # The seat consumes its one-glyph window before the staged commit.
        assert session.submit_glyph(0, "offer_feast", None, (0, 1, 2, 3), None).accepted
        outcome = session.advance_beats(16)[0]
        assert not outcome.glyph_events
        assert outcome.stage_rejects and outcome.stage_rejects[0][0] == 0

    def test_commit_feeds_the_analyzer_and_advances_the_world(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        session = _session(tmp_path)
        assert session.stage(0, ((0, 0), (4, 2)), None).ok
        assert session.stage(1, ((2, 1),), None).ok
        outcome = session.advance_beats(16)[0]
        assert outcome.day == 349
        assert outcome.metrics.notes == 3
        assert outcome.metrics.active_seats == 2
        assert outcome.state["day"] == 349
        assert outcome.state["score"] == [[0, 0, 0], [0, 4, 2], [1, 2, 1]]


if __name__ == "__main__":
    unittest.main()
