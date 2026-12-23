"""The analyzer's frozen ``circle`` section is loaded, never hardcoded."""

from __future__ import annotations

import shutil
import unittest

from _testkit import approx, dump_simple_yaml, make_tmp_path
from singing_circle._engine.tribe.config import (
    DEFAULT_PATH,
    ConfigError,
    _load_yaml_subset,
    load_balance_config,
)


class TestPortedCircleConfigPy(unittest.TestCase):
    def test_every_circle_constant_is_loaded(self) -> None:
        circle = load_balance_config().circle
        self.assertEqual(circle.window_beats, 16)
        self.assertEqual(circle.interlock_gap_min, 1)
        self.assertEqual(circle.interlock_gap_max, 4)
        self.assertEqual(circle.interlock_optimal_min, 2)
        self.assertEqual(circle.interlock_optimal_max, 3)
        self.assertEqual(circle.interlock_grace_beats, 1)
        self.assertEqual(circle.interlock_grace_weight, approx(0.50))
        self.assertEqual(circle.complementary_steps, (2, 3))
        self.assertEqual(circle.fracture_density, approx(0.60))
        self.assertEqual(circle.habit_entropy_max, approx(0.35))
        self.assertEqual(circle.dominance_threshold, approx(0.45))
        self.assertEqual(circle.damping_balance_max, approx(0.70))
        self.assertEqual(circle.damping_depth, approx(0.60))
        self.assertEqual(circle.damping_min_gain, approx(0.35))
        self.assertEqual(circle.interlock_trust_gain, approx(0.02))
        self.assertEqual(circle.fracture_trust_penalty, approx(0.02))
        self.assertEqual(circle.dominance_trust_penalty, approx(0.01))
        self.assertEqual(circle.warn_trust_gain, approx(0.02))
        self.assertEqual(circle.bridge_gain, approx(0.10))
        self.assertEqual(circle.max_notes_per_seat_per_window, 8)
        self.assertEqual(circle.max_glyphs_per_seat_per_window, 1)
        self.assertEqual(circle.draft_full_trust, approx(0.60))
        self.assertEqual(circle.draft_rhythm_trust, approx(0.35))
        self.assertEqual(circle.stage_max_updates_per_window, 32)

    def test_missing_circle_section_fails_by_name(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        document = _load_yaml_subset(DEFAULT_PATH.read_text(encoding="utf-8"))
        del document["circle"]
        path = tmp_path / "broken.yaml"
        path.write_text(dump_simple_yaml(document), encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "circle"):
            load_balance_config(path)

    def test_trickster_circle_fields_are_loaded(self) -> None:
        circle = load_balance_config().circle
        self.assertEqual(circle.trickster_dominance_threshold, approx(0.70))
        self.assertIs(circle.trickster_habit_trigger, True)
        self.assertEqual(circle.trickster_injected_steps, 3)

    def test_trickster_step_count_out_of_range_fails_by_name(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        document = _load_yaml_subset(DEFAULT_PATH.read_text(encoding="utf-8"))
        document["circle"]["trickster_injected_steps"] = 5
        path = tmp_path / "broken.yaml"
        path.write_text(dump_simple_yaml(document), encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "trickster_injected_steps"):
            load_balance_config(path)


if __name__ == "__main__":
    unittest.main()
