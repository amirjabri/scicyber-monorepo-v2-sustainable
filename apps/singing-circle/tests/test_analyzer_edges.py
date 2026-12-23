"""Analyzer edge cases: wrap-around, ties, counts and bounded guards."""

from __future__ import annotations

import unittest
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

from singing_circle.world.analyzer import BehavioralAnalyzer, NoteEvent
from singing_circle._engine.tribe import load_balance_config

CFG = load_balance_config().circle

def _analyzer() -> BehavioralAnalyzer:
    return BehavioralAnalyzer(CFG)

class TestPortedAnalyzerEdgesPy(unittest.TestCase):
    def test_interlock_wraps_across_the_window_boundary(self) -> None:
        analyzer = _analyzer()
        analyzer.ingest(NoteEvent(0, 0, 14))
        analyzer.ingest(NoteEvent(1, 2, 2))
        metrics = analyzer.metrics()
        assert metrics.interlock_count == 1
        assert metrics.interlocks[0].gap == 4

    def test_per_seat_and_stone_counts_are_sorted(self) -> None:
        analyzer = _analyzer()
        analyzer.ingest(NoteEvent(2, 0, 0))
        analyzer.ingest(NoteEvent(0, 3, 1))
        analyzer.ingest(NoteEvent(0, 3, 2))
        metrics = analyzer.metrics()
        assert metrics.per_seat == ((0, 2), (2, 1))
        assert metrics.stone_counts == (1, 0, 0, 2, 0)
        assert metrics.dominant_seat == 0

    def test_dominant_tie_breaks_to_the_lowest_seat(self) -> None:
        analyzer = _analyzer()
        analyzer.ingest(NoteEvent(1, 0, 0))
        analyzer.ingest(NoteEvent(0, 2, 2))
        assert analyzer.metrics().dominant_seat == 0

    def test_three_equal_seats_are_perfectly_balanced(self) -> None:
        analyzer = _analyzer()
        for seat, phase in enumerate((0, 2, 4)):
            analyzer.ingest(NoteEvent(seat, seat, phase))
        metrics = analyzer.metrics()
        assert metrics.turn_taking_balance == approx(1.0)
        assert metrics.normalized_dominance == approx(0.0)

    def test_habit_is_flagged_for_a_monotone_motif(self) -> None:
        analyzer = _analyzer()
        for phase in range(4):
            analyzer.ingest(NoteEvent(phase % 2, 2, phase))
        assert analyzer.metrics().habit is True

    def test_four_stones_have_more_entropy_than_two(self) -> None:
        two = _analyzer()
        for phase, stone in enumerate((0, 1, 0, 1)):
            two.ingest(NoteEvent(phase, stone, phase))
        four = _analyzer()
        for phase, stone in enumerate((0, 1, 2, 3)):
            four.ingest(NoteEvent(phase, stone, phase))
        assert two.metrics().motif_entropy < four.metrics().motif_entropy

    def test_damping_gain_never_drops_below_the_minimum(self) -> None:
        analyzer = _analyzer()
        for phase in range(8):
            analyzer.ingest(NoteEvent(0, 0, phase))
        analyzer.ingest(NoteEvent(1, 1, 9))
        damping = analyzer.metrics().damping
        assert damping is not None
        assert damping.gain >= CFG.damping_min_gain
        assert damping.gain <= 1.0

    def test_collisions_count_extra_seats_only(self) -> None:
        analyzer = _analyzer()
        analyzer.ingest(NoteEvent(0, 0, 3))
        analyzer.ingest(NoteEvent(0, 1, 3))
        assert analyzer.metrics().collisions == 0
        analyzer.ingest(NoteEvent(1, 2, 3))
        metrics = analyzer.metrics()
        assert metrics.collisions == 1
        assert metrics.fracture is True

    def test_metrics_add_grace_only_once_per_answer(self) -> None:
        analyzer = _analyzer()
        analyzer.ingest(NoteEvent(0, 0, 0))
        analyzer.ingest(NoteEvent(1, 1, 5))
        analyzer.ingest(NoteEvent(2, 2, 10))
        metrics = analyzer.metrics()
        assert metrics.interlock_count == 2
        assert metrics.phase_coherence == approx((0.5 + 0.5) / 3)


if __name__ == "__main__":
    unittest.main()
