"""Tier 1 topology: the 4-D participation ratio and the frozen state contract."""

from __future__ import annotations

import unittest
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import dataclasses
import math
from singing_circle._engine.scicyber.topology import TopologyState, participation_ratio

class TestPortedTopologyPy(unittest.TestCase):
    def test_participation_ratio_all_zero_is_one(self) -> None:
        assert participation_ratio((0.0, 0.0, 0.0, 0.0)) == 1.0

    def test_participation_ratio_single_axis_is_one(self) -> None:
        assert participation_ratio((1.0, 0.0, 0.0, 0.0)) == approx(1.0)
        assert participation_ratio((0.0, -2.0, 0.0, 0.0)) == approx(1.0)

    def test_participation_ratio_uniform_is_four(self) -> None:
        assert participation_ratio((1.0, 1.0, 1.0, 1.0)) == approx(4.0)
        assert participation_ratio((3.0, 3.0, 3.0, 3.0)) == approx(4.0)

    def test_participation_ratio_two_components_is_two(self) -> None:
        assert participation_ratio((1.0, 1.0, 0.0, 0.0)) == approx(2.0)

    def test_participation_ratio_is_scale_invariant(self) -> None:
        vec = (0.2, -0.5, 0.9, 0.1)
        scaled = tuple(1000.0 * v for v in vec)
        assert participation_ratio(vec) == approx(participation_ratio(scaled))

    def test_participation_ratio_survives_large_values(self) -> None:
        result = participation_ratio((1e200, 1e200, 1e200, 1e200))
        assert result == approx(4.0)
        assert math.isfinite(result)

    def test_participation_ratio_rejects_wrong_length(self) -> None:
        with self.assertRaisesRegex(ValueError, "four"):
            participation_ratio((1.0, 0.0, 0.0))

    def test_participation_ratio_rejects_non_finite(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            participation_ratio((1.0, math.nan, 0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "finite"):
            participation_ratio((1.0, math.inf, 0.0, 0.0))

    def test_topology_state_defaults_are_valid(self) -> None:
        state = TopologyState()
        assert state.lambda_2 == 0.0
        assert state.d_eff == 1.0
        assert state.coherence == 1.0
        assert state.novelty == 0.0
        assert state.strain == 0.0
        assert state.resonance_window is False

    def test_topology_state_is_frozen(self) -> None:
        state = TopologyState()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            state.d_eff = 2.0  # type: ignore[misc]

    def test_topology_state_rejects_out_of_range(self) -> None:
        for field, value in [
        ("lambda_2", -0.1),
        ("lambda_2", 2.1),
        ("d_eff", 0.99),
        ("d_eff", 4.01),
        ("coherence", -0.1),
        ("coherence", 1.1),
        ("novelty", -0.1),
        ("novelty", 1.1),
        ("strain", -0.1),
        ("strain", 1.1),
    ]:
            with self.subTest(field=field, value=value):
                with self.assertRaisesRegex(ValueError, field):
                    TopologyState(**{field: value})

    def test_topology_state_accepts_boundaries(self) -> None:
        assert TopologyState(lambda_2=0.0, d_eff=1.0, coherence=0.0, novelty=0.0, strain=0.0)
        assert TopologyState(lambda_2=2.0, d_eff=4.0, coherence=1.0, novelty=1.0, strain=1.0)

    def test_topology_state_rejects_non_finite(self) -> None:
        for field in ["lambda_2", "d_eff", "coherence", "novelty", "strain"]:
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    TopologyState(**{field: math.nan})
                with self.assertRaisesRegex(ValueError, field):
                    TopologyState(**{field: math.inf})

    def test_topology_state_equality_and_hash(self) -> None:
        a = TopologyState(lambda_2=0.5, d_eff=2.5, coherence=0.8, novelty=0.6, strain=0.1)
        b = TopologyState(lambda_2=0.5, d_eff=2.5, coherence=0.8, novelty=0.6, strain=0.1)
        assert a == b
        assert hash(a) == hash(b)


if __name__ == "__main__":
    unittest.main()
