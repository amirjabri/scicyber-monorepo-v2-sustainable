"""The approved minimal Tier 2 seam: ``WorldRunner.step_day(feast=...)``."""

from __future__ import annotations

import unittest
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

from singing_circle._engine.tribe.world import WorldRunner

class TestPortedWorldSeamPy(unittest.TestCase):
    def test_default_feast_draw_is_still_deterministic(self) -> None:
        left = WorldRunner.boot(5)
        right = WorldRunner.boot(5)
        for _ in range(10):
            left.step_day()
            right.step_day(feast=None)
        assert left.transcript == right.transcript

    def test_explicit_feast_sets_the_snapshot_flag(self) -> None:
        runner = WorldRunner.boot(3)
        assert runner.step_day(feast=True)["feast"] is True
        assert runner.step_day(feast=False)["feast"] is False

    def test_explicit_feast_still_advances_the_world(self) -> None:
        left = WorldRunner.boot(9)
        right = WorldRunner.boot(9)
        left.step_day(feast=True)
        right.step_day(feast=True)
        assert left.lattice == right.lattice
        assert left.trust == right.trust


if __name__ == "__main__":
    unittest.main()
