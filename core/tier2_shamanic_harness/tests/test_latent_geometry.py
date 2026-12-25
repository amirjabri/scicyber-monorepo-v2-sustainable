import math
import unittest

from glyphlang import AnalogicalGlyph
from shamanic_engine import (
    LatentGeometryAssessment,
    LatentGeometryPort,
    NullLatentGeometryPort,
    normalized_surprise,
    project_analogical_lexicon,
)
from shamanic_engine.lexicon_projection import (
    MANIFOLD_DRIFT_BOUND,
    SURPRISE_HEAT_GAIN,
)


def _analogy(source: str, target: str, suffix: str = "") -> AnalogicalGlyph:
    falsifier = (
        "if plaque deposition fails to track bed load in flume trials the map is void"
    )
    if suffix:
        falsifier = f"{falsifier} ({suffix})"
    return AnalogicalGlyph(
        source_domain=source,
        target_domain=target,
        shared_invariant="branching transport conserves flux",
        variable_map=(
            ("bed_load", "plaque_deposition"),
            ("bank_erosion", "vessel_wall_shear"),
        ),
        falsifier=falsifier,
    )


def _assessment(**overrides: object) -> LatentGeometryAssessment:
    base: dict[str, object] = {
        "surprise_score": 0.0,
        "directed_goal_cost": 0.0,
        "manifold_x": 0.0,
        "manifold_y": 0.0,
        "is_anomalous": False,
        "model_digest": "model-digest",
    }
    base.update(overrides)
    return LatentGeometryAssessment(**base)  # type: ignore[arg-type]


class TestLatentGeometryPort(unittest.TestCase):
    def test_assessment_validates_finite_floats_and_types(self) -> None:
        assessment = _assessment()
        self.assertEqual(assessment.surprise_score, 0.0)
        for field_name in (
            "surprise_score",
            "directed_goal_cost",
            "manifold_x",
            "manifold_y",
        ):
            for bad in (math.nan, math.inf, -math.inf):
                with self.assertRaises(ValueError):
                    _assessment(**{field_name: bad})
            with self.assertRaises(TypeError):
                _assessment(**{field_name: "1.0"})
            with self.assertRaises(TypeError):
                _assessment(**{field_name: True})
        with self.assertRaises(TypeError):
            _assessment(is_anomalous=1)
        with self.assertRaises(TypeError):
            _assessment(model_digest=7)

    def test_null_port_satisfies_protocol_and_returns_neutral_scores(self) -> None:
        port = NullLatentGeometryPort()
        self.assertIsInstance(port, LatentGeometryPort)
        first = port.encode_and_score((0.1, 0.2), (0.3, 0.4), (0.5, 0.6))
        second = port.encode_and_score((0.1, 0.2), (0.3, 0.4), (0.5, 0.6))
        self.assertEqual(first, second)
        self.assertEqual(first.surprise_score, 0.0)
        self.assertEqual(first.directed_goal_cost, 0.0)
        self.assertEqual((first.manifold_x, first.manifold_y), (0.0, 0.0))
        self.assertFalse(first.is_anomalous)
        self.assertEqual(len(first.model_digest), 64)
        self.assertEqual(
            port.encode_and_score((0.0,), (0.0,)).model_digest, first.model_digest
        )
        scores = port.score_candidates((0.0, 0.1), ((1.0,), (2.0,), (3.0,)))
        self.assertEqual(len(scores), 3)
        self.assertTrue(all(item.surprise_score == 0.0 for item in scores))
        self.assertTrue(all(not item.is_anomalous for item in scores))

    def test_null_port_rejects_non_finite_or_malformed_vectors(self) -> None:
        port = NullLatentGeometryPort()
        with self.assertRaises(ValueError):
            port.encode_and_score((math.nan,), (0.0,))
        with self.assertRaises(ValueError):
            port.encode_and_score((0.0,), (math.inf,))
        with self.assertRaises(ValueError):
            port.encode_and_score((0.0,), (0.0,), (math.nan,))
        with self.assertRaises(TypeError):
            port.encode_and_score("not-a-vector", (0.0,))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            port.encode_and_score((True,), (0.0,))  # type: ignore[arg-type]

    def test_normalized_surprise_is_smooth_and_bounded(self) -> None:
        self.assertEqual(normalized_surprise(0.0), 0.0)
        self.assertEqual(normalized_surprise(-5.0), 0.0)
        self.assertEqual(normalized_surprise(math.nan), 0.0)
        self.assertAlmostEqual(normalized_surprise(1.0), 0.5, places=12)
        self.assertAlmostEqual(normalized_surprise(3.0), 0.75, places=12)
        values = [normalized_surprise(x) for x in (0.0, 0.5, 1.0, 2.0, 10.0, 1e6)]
        self.assertEqual(values, sorted(values))
        self.assertTrue(all(0.0 <= value < 1.0 for value in values))


class TestLatentAssessmentLexiconWiring(unittest.TestCase):
    def _project(self, **latent_kwargs: object):
        analogies = (
            _analogy("river_meander", "arterial_flow"),
            _analogy("firebreak", "immune_checkpoint"),
        )
        return project_analogical_lexicon(
            analogies,
            kula_circulation_ratio=0.82,
            seed_digest="latent-test",
            latent_assessment=(_assessment(**latent_kwargs) if latent_kwargs else None),
        )

    def test_null_assessment_is_identity(self) -> None:
        baseline = self._project()
        neutral = self._project(surprise_score=0.0, manifold_x=0.0, manifold_y=0.0)
        self.assertEqual(baseline, neutral)
        self.assertEqual(baseline.myths[0].center_x, 0.0)
        self.assertEqual(baseline.myths[0].center_y, 0.0)

    def test_surprise_elevates_epistemic_heat_only(self) -> None:
        baseline = self._project()
        surprised = self._project(surprise_score=1.0)
        expected_bump = SURPRISE_HEAT_GAIN * normalized_surprise(1.0)
        for base_glyph, hot_glyph in zip(baseline.glyphs, surprised.glyphs):
            self.assertEqual(hot_glyph.canonical_name, base_glyph.canonical_name)
            self.assertEqual(hot_glyph.solidity, base_glyph.solidity)
            self.assertEqual(hot_glyph.pos_xy, base_glyph.pos_xy)
            self.assertEqual(hot_glyph.radius, base_glyph.radius)
            self.assertEqual(hot_glyph.flags, base_glyph.flags)
            self.assertEqual(hot_glyph.glyph_seed, base_glyph.glyph_seed)
            self.assertEqual(
                hot_glyph.epistemic_heat,
                round(min(1.0, base_glyph.epistemic_heat + expected_bump), 6),
            )
            self.assertGreater(hot_glyph.epistemic_heat, base_glyph.epistemic_heat)
        # Channel A bridge syntax is untouched.
        self.assertEqual(baseline.bridges, surprised.bridges)
        # Channel B envelope center stays at the origin without manifold drift.
        self.assertEqual(surprised.myths[0].center_x, 0.0)
        self.assertEqual(surprised.myths[0].center_y, 0.0)

    def test_heat_is_capped_and_solidity_is_never_overridden(self) -> None:
        from shamanic_engine import VERDICT_DIVERGENT, AnalogyVerdict

        analogies = (_analogy("river_meander", "arterial_flow"),)
        failing = AnalogyVerdict(
            honest_passed=False, loop_contraction=0.42, verdict_code=VERDICT_DIVERGENT
        )
        base = project_analogical_lexicon(
            analogies,
            verdicts=(failing,),
            kula_circulation_ratio=0.31,
            rupture_count=2,
            seed_digest="latent-fail",
        )
        hot = project_analogical_lexicon(
            analogies,
            verdicts=(failing,),
            kula_circulation_ratio=0.31,
            rupture_count=2,
            seed_digest="latent-fail",
            latent_assessment=_assessment(surprise_score=1e9, is_anomalous=True),
        )
        for base_glyph, hot_glyph in zip(base.glyphs, hot.glyphs):
            self.assertLessEqual(hot_glyph.solidity, 0.25)
            self.assertEqual(hot_glyph.solidity, base_glyph.solidity)
            self.assertEqual(hot_glyph.epistemic_heat, 1.0)
        self.assertEqual(base.bridges, hot.bridges)
        self.assertEqual(base.honest_pass_ratio, hot.honest_pass_ratio)

    def test_manifold_drift_moves_only_the_active_envelope_center(self) -> None:
        baseline = self._project()
        drifted = self._project(manifold_x=0.05, manifold_y=-0.04)
        envelope = drifted.myths[0]
        self.assertTrue(envelope.is_active_envelope)
        self.assertEqual(envelope.center_x, 0.05)
        self.assertEqual(envelope.center_y, -0.04)
        self.assertEqual(drifted.glyphs, baseline.glyphs)
        self.assertEqual(drifted.bridges, baseline.bridges)
        clamped = self._project(manifold_x=9.0, manifold_y=-9.0)
        self.assertEqual(clamped.myths[0].center_x, MANIFOLD_DRIFT_BOUND)
        self.assertEqual(clamped.myths[0].center_y, -MANIFOLD_DRIFT_BOUND)

    def test_latent_assessment_type_is_validated(self) -> None:
        with self.assertRaises(TypeError):
            project_analogical_lexicon(
                (_analogy("river_meander", "arterial_flow"),),
                latent_assessment="not-an-assessment",  # type: ignore[arg-type]
            )


if __name__ == "__main__":
    unittest.main()
