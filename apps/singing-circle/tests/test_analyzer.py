"""The Singing Circle analyzer: exact, pure window math."""

from __future__ import annotations

import unittest
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import math
from singing_circle.world.analyzer import BehavioralAnalyzer, NoteEvent
from singing_circle._engine.tribe import load_balance_config

CFG = load_balance_config().circle

def _analyzer() -> BehavioralAnalyzer:
    return BehavioralAnalyzer(CFG)

def _chain() -> BehavioralAnalyzer:
    analyzer = _analyzer()
    for index, (phase, stone) in enumerate(
        zip((0, 2, 4, 6, 8, 10), (0, 2, 4, 1, 3, 0))
    ):
        analyzer.ingest(NoteEvent(seat=index % 3, stone=stone, beat_phase=phase))
    return analyzer

class TestPortedAnalyzerPy(unittest.TestCase):
    def test_empty_window_is_all_zero_and_safe(self) -> None:
        metrics = _analyzer().metrics()
        assert metrics.notes == 0 and metrics.active_seats == 0
        assert metrics.dominance == 0.0 and metrics.motif_entropy == 0.0
        assert metrics.phase_coherence == 0.0 and metrics.damping is None
        assert metrics.fracture is False and metrics.dominant_seat is None

    def test_chain_scores_the_locked_5_of_6_phase_coherence(self) -> None:
        metrics = _chain().metrics()
        assert metrics.notes == 6
        assert metrics.interlock_count == 5
        assert metrics.phase_coherence == approx(5 / 6)
        assert metrics.turn_taking_balance == approx(1.0)
        assert metrics.motif_entropy == approx(0.9697, abs=1e-3)
        assert metrics.normalized_dominance == approx(0.0)
        assert metrics.fracture is False and metrics.damping is None

    def test_grace_accepts_one_late_beat_at_half_weight(self) -> None:
        analyzer = _analyzer()
        analyzer.ingest(NoteEvent(0, 0, 0))
        analyzer.ingest(NoteEvent(1, 2, 5))
        metrics = analyzer.metrics()
        assert metrics.interlock_count == 1
        assert metrics.interlocks[0].gap == 5
        assert metrics.interlocks[0].weight == approx(CFG.interlock_grace_weight)
        assert metrics.phase_coherence == approx(0.25)

    def test_six_beat_gap_is_not_an_interlock(self) -> None:
        analyzer = _analyzer()
        analyzer.ingest(NoteEvent(0, 0, 0))
        analyzer.ingest(NoteEvent(1, 2, 6))
        assert analyzer.metrics().interlock_count == 0
        assert analyzer.metrics().phase_coherence == 0.0

    def test_complementary_interval_is_recorded(self) -> None:
        analyzer = _analyzer()
        analyzer.ingest(NoteEvent(0, 0, 0))
        analyzer.ingest(NoteEvent(1, 2, 2))
        interlock = analyzer.metrics().interlocks[0]
        assert interlock.complementary is True
        assert interlock.from_seat == 0 and interlock.to_seat == 1

    def test_non_complementary_interval_is_recorded_honestly(self) -> None:
        analyzer = _analyzer()
        analyzer.ingest(NoteEvent(0, 0, 0))
        analyzer.ingest(NoteEvent(1, 1, 2))
        assert analyzer.metrics().interlocks[0].complementary is False

    def test_same_beat_collision_is_fracture_not_interlock(self) -> None:
        analyzer = _analyzer()
        analyzer.ingest(NoteEvent(0, 0, 0))
        analyzer.ingest(NoteEvent(1, 2, 0))
        metrics = analyzer.metrics()
        assert metrics.collisions == 1
        assert metrics.fracture is True
        assert metrics.interlock_count == 0

    def test_density_above_sixty_percent_fractures(self) -> None:
        analyzer = _analyzer()
        for phase in range(10):
            analyzer.ingest(NoteEvent(phase % 3, phase % 5, phase))
        metrics = analyzer.metrics()
        assert metrics.beat_density == approx(10 / 16)
        assert metrics.fracture is True

    def test_entropy_edges(self) -> None:
        mono = _analyzer()
        for phase in range(4):
            mono.ingest(NoteEvent(phase % 2, 0, phase))
        assert mono.metrics().motif_entropy == approx(0.0)
        uniform = _analyzer()
        for phase, stone in enumerate((0, 1, 2, 3, 4)):
            uniform.ingest(NoteEvent(phase, stone, phase))
        assert uniform.metrics().motif_entropy == approx(1.0)

    def test_balance_and_normalized_dominance(self) -> None:
        analyzer = _analyzer()
        for phase in range(9):
            analyzer.ingest(NoteEvent(0 if phase < 7 else 1 + (phase - 7), 0, phase))
        metrics = analyzer.metrics()
        assert metrics.dominance == approx(7 / 9)
        assert metrics.turn_taking_balance == approx(0.622, abs=1e-3)
        assert metrics.normalized_dominance == approx(0.667, abs=1e-3)

    def test_damping_hint_has_an_exact_gain(self) -> None:
        analyzer = _analyzer()
        for phase in range(7):
            analyzer.ingest(NoteEvent(0, 0, phase))
        analyzer.ingest(NoteEvent(1, 2, 7))
        analyzer.ingest(NoteEvent(2, 4, 8))
        damping = analyzer.metrics().damping
        assert damping is not None
        assert damping.seat == 0
        assert damping.excess == approx((7 / 9 - 0.45) / 0.55)
        assert damping.gain == approx(1.0 - 0.60 * damping.excess)

    def test_balanced_two_seats_are_not_damped(self) -> None:
        analyzer = _analyzer()
        for phase in (0, 2, 4, 6):
            analyzer.ingest(NoteEvent(phase % 2, phase % 5, phase))
        assert analyzer.metrics().damping is None

    def test_single_note_and_solo_guards(self) -> None:
        analyzer = _analyzer()
        analyzer.ingest(NoteEvent(0, 2, 3))
        metrics = analyzer.metrics()
        assert metrics.dominance == 1.0
        assert metrics.turn_taking_balance == 0.0
        assert metrics.normalized_dominance == 0.0
        assert metrics.damping is None
        assert metrics.rhythmic_lock == 1.0

    def test_unison_locks_and_spread_does_not(self) -> None:
        unison = _analyzer()
        for seat in range(3):
            unison.ingest(NoteEvent(seat, seat % 5, 0))
        assert unison.metrics().rhythmic_lock == approx(1.0)
        spread = _analyzer()
        for seat, phase in enumerate((0, 5, 10)):
            spread.ingest(NoteEvent(seat, seat % 5, phase))
        assert spread.metrics().rhythmic_lock < 0.1

    def test_metrics_are_deterministic_and_inputs_untouched(self) -> None:
        first = _chain()
        before = tuple(event for event, _seq in first._events)
        assert first.metrics() == first.metrics()
        assert tuple(event for event, _seq in first._events) == before
        second = _analyzer()
        for event in reversed(before):
            second.ingest(event)
        assert first.metrics() == second.metrics()

    def test_close_scores_then_resets(self) -> None:
        analyzer = _chain()
        metrics = analyzer.close()
        assert metrics.notes == 6
        assert len(analyzer) == 0
        assert analyzer.metrics().notes == 0

    def test_out_of_range_events_are_refused(self) -> None:
        analyzer = _analyzer()
        with self.assertRaises(ValueError):
            analyzer.ingest(NoteEvent(7, 0, 0))
        with self.assertRaises(ValueError):
            analyzer.ingest(NoteEvent(0, 5, 0))
        with self.assertRaises(ValueError):
            analyzer.ingest(NoteEvent(0, 0, 16))

    def test_every_metric_is_bounded(self) -> None:
        metrics = _chain().metrics()
        assert 0.0 <= metrics.motif_entropy <= 1.0
        assert 0.0 <= metrics.phase_coherence <= 1.0
        assert 0.0 <= metrics.turn_taking_balance <= 1.0
        assert 0.0 <= metrics.normalized_dominance <= 1.0
        assert math.isfinite(metrics.rhythmic_lock)


if __name__ == "__main__":
    unittest.main()
