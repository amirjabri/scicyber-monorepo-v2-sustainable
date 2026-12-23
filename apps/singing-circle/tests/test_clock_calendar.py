"""The pure beat clock and the Maya day labels."""

from __future__ import annotations

import unittest
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

from singing_circle.world.calendar import (
    TRECENA_DAYS,
    trecena_label,
    trecena_start_index,
    tzolkin_label,
)
from singing_circle.world.clock import BeatClock

class TestPortedClockCalendarPy(unittest.TestCase):
    def test_phase_and_window_math(self) -> None:
        clock = BeatClock(16)
        assert clock.phase == 0 and clock.window == 0
        clock.advance(5)
        assert clock.phase == 5 and clock.window == 0
        clock.advance(11)
        assert clock.phase == 0 and clock.window == 1

    def test_advance_reports_closed_windows(self) -> None:
        clock = BeatClock(16)
        assert clock.advance(16) == 1
        assert clock.advance(17) == 1
        assert clock.phase == 1
        assert clock.advance(0) == 0

    def test_negative_advance_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            BeatClock(16).advance(-1)

    def test_window_size_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            BeatClock(0)

    def test_tzolkin_cycle(self) -> None:
        assert tzolkin_label(0) == "1 Imix"
        assert tzolkin_label(13) == "1 Ix"
        assert tzolkin_label(260) == "1 Imix"
        assert tzolkin_label(TRECENA_DAYS - 1) == "13 Ben"
        with self.assertRaises(ValueError):
            tzolkin_label(-1)

    def test_trecena_window_and_label(self) -> None:
        assert trecena_start_index(0) == 0
        assert trecena_start_index(12) == 0
        assert trecena_start_index(13) == 13
        assert trecena_label(0) == "Imix Trecena"
        assert trecena_label(14) == "Ix Trecena"


if __name__ == "__main__":
    unittest.main()
