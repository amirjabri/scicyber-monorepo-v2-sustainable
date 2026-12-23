"""Tier 1 steering: regime classification, continuous gain, and safe application."""

from __future__ import annotations

import unittest
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import dataclasses
import math
from singing_circle._engine.scicyber.steering import (
    ControllerConfig,
    HyperspaceAlphaController,
    apply_steering,
)
from singing_circle._engine.scicyber.topology import Regime, TopologyState

def state(**over: object) -> TopologyState:
    base: dict[str, object] = {
        "lambda_2": 0.5,
        "d_eff": 2.5,
        "coherence": 0.9,
        "novelty": 0.1,
        "strain": 0.1,
        "resonance_window": False,
    }
    base.update(over)
    return TopologyState(**base)  # type: ignore[arg-type]

def controller(**over: object) -> HyperspaceAlphaController:
    return HyperspaceAlphaController(ControllerConfig(**over))  # type: ignore[arg-type]

class TestPortedSteeringPy(unittest.TestCase):
    def test_config_defaults_match_gdd_anchors(self) -> None:
        cfg = ControllerConfig()
        assert cfg.baseline_alpha == approx(1.00)
        assert cfg.alpha_max == approx(1.20)
        assert cfg.turbulence_scale == approx(0.50)
        assert cfg.habit_scale == approx(0.72)
        assert cfg.metastable_scale == approx(0.85)
        assert cfg.optimal_scale == approx(1.00)
        assert cfg.resonance_scale == approx(1.10)
        assert cfg.habit_novelty_max == approx(0.35)
        assert cfg.optimal_novelty_min == approx(0.55)
        assert cfg.bloom_novelty_min == approx(0.75)
        assert cfg.turbulence_strain_min == approx(0.65)
        assert cfg.turbulence_coherence_max == approx(0.30)
        assert cfg.habit_strain_max == approx(0.35)
        assert cfg.optimal_coherence_min == approx(0.55)

    def test_config_is_frozen(self) -> None:
        cfg = ControllerConfig()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            cfg.alpha_max = 2.0  # type: ignore[misc]

    def test_config_rejects_invalid_values(self) -> None:
        for over in [
        {"alpha_max": -1.0},
        {"baseline_alpha": -1.0},
        {"habit_scale": -0.1},
        {"habit_novelty_max": 0.6, "optimal_novelty_min": 0.55},
        {"optimal_novelty_min": 0.9, "bloom_novelty_min": 0.8},
        {"turbulence_coherence_max": 0.8, "optimal_coherence_min": 0.55},
        {"habit_strain_max": 0.8, "turbulence_strain_min": 0.65},
    ]:
            with self.subTest(over=over):
                with self.assertRaises(ValueError):
                    ControllerConfig(**over)

    def test_classify_turbulence_on_strain_boundary(self) -> None:
        assert controller().classify(state(strain=0.65)) is Regime.TURBULENCE

    def test_classify_turbulence_on_coherence_boundary(self) -> None:
        assert controller().classify(state(coherence=0.30, strain=0.1)) is Regime.TURBULENCE

    def test_classify_habit(self) -> None:
        assert controller().classify(state(novelty=0.35, strain=0.35)) is Regime.HABIT

    def test_classify_optimal(self) -> None:
        assert controller().classify(state(novelty=0.55, coherence=0.55, strain=0.1)) is Regime.OPTIMAL

    def test_classify_metastable(self) -> None:
        assert controller().classify(state(novelty=0.45, coherence=0.9, strain=0.1)) is Regime.METASTABLE

    def test_turbulence_precedence_over_habit(self) -> None:
        assert controller().classify(state(novelty=0.0, strain=0.9)) is Regime.TURBULENCE

    def test_alpha_habit_anchor_at_zero_novelty(self) -> None:
        assert controller().alpha(state(novelty=0.0, strain=0.1)) == approx(0.72)

    def test_alpha_habit_ramps_to_metastable_at_boundary(self) -> None:
        assert controller().alpha(state(novelty=0.35, strain=0.1)) == approx(0.85)

    def test_alpha_metastable_is_constant(self) -> None:
        ctrl = controller()
        assert ctrl.alpha(state(novelty=0.40)) == approx(0.85)
        assert ctrl.alpha(state(novelty=0.50)) == approx(0.85)

    def test_alpha_optimal_ramp(self) -> None:
        ctrl = controller()
        assert ctrl.alpha(state(novelty=0.55, coherence=0.9)) == approx(0.85)
        assert ctrl.alpha(state(novelty=0.65, coherence=0.9)) == approx(0.925)
        assert ctrl.alpha(state(novelty=0.75, coherence=0.9)) == approx(1.00)
        assert ctrl.alpha(state(novelty=0.90, coherence=0.9)) == approx(1.00)

    def test_alpha_turbulence_is_half(self) -> None:
        ctrl = controller()
        assert ctrl.alpha(state(strain=0.9)) == approx(0.50)
        assert ctrl.alpha(state(coherence=0.1)) == approx(0.50)

    def test_alpha_resonance_boost_only_in_optimal(self) -> None:
        ctrl = controller()
        assert ctrl.alpha(state(novelty=0.8, coherence=0.9, resonance_window=True)) == approx(1.10)
        assert ctrl.alpha(state(novelty=0.0, resonance_window=True)) == approx(0.72)
        assert ctrl.alpha(state(novelty=0.45, resonance_window=True)) == approx(0.85)
        assert ctrl.alpha(state(strain=0.9, resonance_window=True)) == approx(0.50)

    def test_alpha_is_clamped_to_alpha_max(self) -> None:
        assert controller(baseline_alpha=2.0, alpha_max=1.2).alpha(
            state(novelty=0.9, coherence=0.9)
        ) == approx(1.2)

    def test_alpha_zero_habit_guard_does_not_divide(self) -> None:
        ctrl = controller(habit_novelty_max=0.0, optimal_novelty_min=0.0, bloom_novelty_min=0.0)
        assert ctrl.alpha(state(novelty=0.0, strain=0.1)) == approx(0.85)

    def test_alpha_continuity_at_internal_boundaries(self) -> None:
        ctrl = controller()
        eps = 1e-9
        for boundary in (0.35, 0.55, 0.75):
            left = ctrl.alpha(state(novelty=boundary - eps, coherence=0.9, strain=0.1))
            right = ctrl.alpha(state(novelty=boundary + eps, coherence=0.9, strain=0.1))
            assert left == approx(right, abs=1e-9)

    def test_technical_query_returns_zero_alpha(self) -> None:
        for topology in [
        state(novelty=0.1, strain=0.1),
        state(novelty=0.45, strain=0.1),
        state(novelty=0.8, coherence=0.9, strain=0.1),
        state(strain=0.9),
    ]:
            with self.subTest(topology=topology):
                ctrl = controller(baseline_alpha=2.0)
                decision = ctrl.decide(topology, is_technical_query=True)
                assert decision.alpha == 0.0
                assert decision.technical_bypass is True
                assert ctrl.alpha(topology, is_technical_query=True) == 0.0

    def test_decision_reports_regime_and_reason(self) -> None:
        decision = controller().decide(state(novelty=0.8, coherence=0.9), is_technical_query=False)
        assert decision.regime is Regime.OPTIMAL
        assert decision.technical_bypass is False
        assert decision.reason == "optimal"

    def test_apply_steering_preserves_norm(self) -> None:
        result = apply_steering((3.0, 4.0), (1.0, 0.0), 0.5)
        assert math.hypot(*result) == approx(5.0)

    def test_apply_steering_zero_alpha_returns_input_exactly(self) -> None:
        assert apply_steering((3.0, 4.0), (1.0, 0.0), 0.0) == (3.0, 4.0)

    def test_apply_steering_zero_hidden_vector(self) -> None:
        assert apply_steering((0.0, 0.0), (1.0, 0.0), 0.5) == (0.0, 0.0)

    def test_apply_steering_zero_direction_returns_hidden(self) -> None:
        assert apply_steering((3.0, 4.0), (0.0, 0.0), 0.5) == (3.0, 4.0)

    def test_apply_steering_dimension_mismatch(self) -> None:
        with self.assertRaisesRegex(ValueError, "dimension"):
            apply_steering((1.0, 2.0), (1.0,), 0.5)

    def test_apply_steering_rejects_non_finite(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            apply_steering((math.nan, 1.0), (1.0, 0.0), 0.5)
        with self.assertRaisesRegex(ValueError, "finite"):
            apply_steering((1.0, 1.0), (math.inf, 0.0), 0.5)

    def test_apply_steering_rejects_negative_alpha(self) -> None:
        with self.assertRaisesRegex(ValueError, "alpha"):
            apply_steering((1.0, 2.0), (1.0, 0.0), -0.1)

    def test_apply_steering_is_overflow_safe(self) -> None:
        result = apply_steering((1e200, 1e200), (1e200, 0.0), 1.0)
        assert all(math.isfinite(value) for value in result)


if __name__ == "__main__":
    unittest.main()
