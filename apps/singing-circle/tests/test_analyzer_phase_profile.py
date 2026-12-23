"""The read-only phase occupancy the autonomous Trickster reads."""

from __future__ import annotations

import unittest
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

from singing_circle.world.analyzer import BehavioralAnalyzer, NoteEvent
from singing_circle._engine.tribe import load_balance_config

CFG = load_balance_config().circle

class TestPortedAnalyzerPhaseProfilePy(unittest.TestCase):
    def test_phase_profile_is_sorted_and_survives_scoring(self) -> None:
        analyzer = BehavioralAnalyzer(CFG)
        analyzer.ingest(NoteEvent(1, 4, 3))
        analyzer.ingest(NoteEvent(0, 2, 3))
        analyzer.ingest(NoteEvent(2, 0, 7))
        assert analyzer.phase_profile() == {3: (2, 4), 7: (0,)}
        analyzer.metrics()
        assert analyzer.phase_profile() == {3: (2, 4), 7: (0,)}
        analyzer.close()
        assert analyzer.phase_profile() == {}


if __name__ == "__main__":
    unittest.main()
