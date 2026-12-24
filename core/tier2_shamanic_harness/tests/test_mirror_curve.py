import math
import unittest

from shamanic_engine import (
    MirrorCurveTopology,
    kula_to_mirror_curve,
    trace_mirror_curves,
)


class TestMirrorCurveTopology(unittest.TestCase):
    def test_gcd_component_counts(self) -> None:
        cases = ((3, 4, 1), (3, 5, 1), (2, 4, 2), (4, 4, 4), (6, 9, 3), (1, 1, 1))
        for rows, cols, expected in cases:
            topology = trace_mirror_curves(rows, cols)
            self.assertIsInstance(topology, MirrorCurveTopology)
            self.assertEqual(topology.component_count, expected, (rows, cols))
            self.assertEqual(topology.component_count, math.gcd(rows, cols))
            self.assertEqual(len(topology.loops), topology.component_count)
            self.assertEqual(topology.is_monolinear, expected == 1)
            self.assertEqual((topology.rows, topology.cols), (rows, cols))
            self.assertEqual(topology.h_mirrors, ())
            self.assertEqual(topology.v_mirrors, ())

    def test_traced_loops_stay_inside_the_unit_lattice(self) -> None:
        topology = trace_mirror_curves(3, 4)
        self.assertTrue(topology.loops)
        for loop in topology.loops:
            self.assertTrue(loop)
            for x, y in loop:
                self.assertGreaterEqual(x, 0.0)
                self.assertLessEqual(x, 1.0)
                self.assertGreaterEqual(y, 0.0)
                self.assertLessEqual(y, 1.0)

    def test_invalid_dimensions_and_mirror_filtering(self) -> None:
        for rows, cols in ((0, 3), (3, 0), (-1, 4)):
            with self.assertRaises(ValueError):
                trace_mirror_curves(rows, cols)
        # Out-of-range mirrors are silently discarded (boundary walls reflect anyway).
        topology = trace_mirror_curves(
            3,
            4,
            h_mirrors=frozenset({(0, 0), (3, 0), (7, 1)}),
            v_mirrors=frozenset({(0, 0), (0, 4), (9, 2)}),
        )
        self.assertEqual(topology.h_mirrors, ())
        self.assertEqual(topology.v_mirrors, ())
        self.assertEqual(topology.component_count, 1)

    def test_interior_mirror_splits_the_weave(self) -> None:
        base = trace_mirror_curves(3, 4)
        split = trace_mirror_curves(3, 4, v_mirrors=frozenset({(1, 1)}))
        self.assertEqual(base.component_count, 1)
        self.assertEqual(split.component_count, 2)
        self.assertFalse(split.is_monolinear)
        self.assertEqual(split.v_mirrors, ((1, 1),))

    def test_healthy_kula_yields_monolinear_unity(self) -> None:
        topology = kula_to_mirror_curve(0.82, 0, "phase1-seed")
        self.assertIsInstance(topology, MirrorCurveTopology)
        self.assertEqual(topology.component_count, 1)
        self.assertTrue(topology.is_monolinear)
        self.assertEqual(topology.h_mirrors, ())
        self.assertEqual(topology.v_mirrors, ())
        self.assertEqual(topology, trace_mirror_curves(3, 4))
        # Exact 0.55 threshold is still healthy; 0.549 is not.
        self.assertTrue(kula_to_mirror_curve(0.55, 0, "edge").is_monolinear)
        self.assertFalse(kula_to_mirror_curve(0.549, 0, "edge").is_monolinear)

    def test_degraded_kula_or_ruptures_split_the_weave(self) -> None:
        for kula, ruptures in ((0.30, 0), (0.82, 1), (0.10, 3), (0.0, 0), (0.54, 0)):
            topology = kula_to_mirror_curve(kula, ruptures, "split-seed")
            self.assertGreater(topology.component_count, 1, (kula, ruptures))
            self.assertFalse(topology.is_monolinear, (kula, ruptures))
            self.assertTrue(topology.h_mirrors or topology.v_mirrors, (kula, ruptures))
            self.assertLessEqual(topology.component_count, topology.rows * topology.cols)
        worst = kula_to_mirror_curve(0.0, 5, "split-seed")
        self.assertGreaterEqual(worst.component_count, 2)
        self.assertLessEqual(worst.component_count, 3 * 4)

    def test_non_finite_kula_coerces_to_zero(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            topology = kula_to_mirror_curve(bad, 0, "nan-seed")
            self.assertGreater(topology.component_count, 1)
            self.assertFalse(topology.is_monolinear)

    def test_dual_seed_determinism(self) -> None:
        for kula, ruptures in ((0.82, 0), (0.31, 2), (0.0, 4)):
            for seed in ("seed-a", "seed-b", "seed-\u00e9\u00e8"):
                first = kula_to_mirror_curve(kula, ruptures, seed)
                second = kula_to_mirror_curve(kula, ruptures, seed)
                self.assertEqual(first, second)
                self.assertEqual(first.component_count, second.component_count)
                self.assertEqual(first.h_mirrors, second.h_mirrors)
                self.assertEqual(first.v_mirrors, second.v_mirrors)
        # Splitting under ruptures is stable regardless of seed digest content.
        for seed in ("", "x", "0" * 64):
            self.assertFalse(kula_to_mirror_curve(0.4, 1, seed).is_monolinear)

    def test_kula_to_mirror_curve_requires_coprime_lattice(self) -> None:
        with self.assertRaises(ValueError):
            kula_to_mirror_curve(0.9, 0, "seed", rows=2, cols=4)
        with self.assertRaises(ValueError):
            kula_to_mirror_curve(0.9, 0, "seed", rows=4, cols=4)
        coprime = kula_to_mirror_curve(0.9, 0, "seed", rows=3, cols=5)
        self.assertEqual((coprime.rows, coprime.cols), (3, 5))
        self.assertEqual(coprime.component_count, 1)


if __name__ == "__main__":
    unittest.main()
