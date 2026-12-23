"""The 16x16 loom: deterministic, fold-selected by N, exactly D4 (or D2) symmetric.

Geometry under test (per the design discussion): ``grid[y][x]`` is a Cartesian
pixel for Canvas/RGB565, produced by sampling a continuous polar-folded field at
pixel centres ``(x - 7.5, y - 7.5)`` with ``wedge = theta % (2*pi / fold)``.

A 16x16 lattice is closed under 90-degree rotation, so folds whose period divides
``pi/2`` (4, 8, 12) are *exactly* D4-symmetric. Fold 2 is not: adding ``pi/2`` to
theta changes ``theta mod pi``, so it gets D2 (two reflections plus 180 degrees)
only. These tests pin exactly that, rather than a hoped-for C12.
"""

from __future__ import annotations

import unittest
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import json
import subprocess
import sys
from singing_circle.daykeeper.loom import generate_16x16_loom, render_loom_ascii, select_loom_fold

SEED = (7, 11, 13)

def _rot90(grid: list[list[int]]) -> list[list[int]]:
    """Rotate a square grid 90 degrees clockwise: new[y][x] = old[15-x][y]."""
    n = len(grid)
    return [[grid[n - 1 - x][y] for x in range(n)] for y in range(n)]

def _rot180(grid: list[list[int]]) -> list[list[int]]:
    return [row[::-1] for row in grid[::-1]]

def _flip_h(grid: list[list[int]]) -> list[list[int]]:
    return [row[::-1] for row in grid]

def _flip_v(grid: list[list[int]]) -> list[list[int]]:
    return grid[::-1]

class TestPortedLoomPy(unittest.TestCase):
    def test_select_loom_fold_thresholds(self) -> None:
        assert select_loom_fold(0.00) == 2
        assert select_loom_fold(0.39) == 2
        assert select_loom_fold(0.40) == 4
        assert select_loom_fold(0.69) == 4
        assert select_loom_fold(0.70) == 8
        assert select_loom_fold(0.84) == 8
        assert select_loom_fold(0.85) == 12
        assert select_loom_fold(1.00) == 12

    def test_loom_is_deterministic_within_a_process(self) -> None:
        first = generate_16x16_loom(SEED, 0.72)
        second = generate_16x16_loom(SEED, 0.72)
        assert first == second

    def test_loom_is_deterministic_across_processes(self) -> None:
        """A fresh interpreter must produce the same loom: no hash randomisation."""
        code = (
            "import json; from singing_circle.daykeeper.loom import generate_16x16_loom;"
            "print(json.dumps(generate_16x16_loom((7, 11, 13), 0.72), sort_keys=True))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, proc.stderr
        here = generate_16x16_loom(SEED, 0.72)
        assert proc.stdout.strip() == json.dumps(here, sort_keys=True)

    def test_fold_depends_only_on_novelty(self) -> None:
        fold_a, _ = generate_16x16_loom(SEED, 0.72, velocity_dn=-0.05, d_eff=1.5)
        fold_b, _ = generate_16x16_loom(SEED, 0.72, velocity_dn=0.05, d_eff=3.9)
        assert fold_a == fold_b == 8

    def test_velocity_and_deff_perturb_the_pattern(self) -> None:
        _, base = generate_16x16_loom(SEED, 0.72, velocity_dn=0.0, d_eff=2.0)
        _, fast = generate_16x16_loom(SEED, 0.72, velocity_dn=0.05, d_eff=2.0)
        _, deep = generate_16x16_loom(SEED, 0.72, velocity_dn=0.0, d_eff=3.5)
        assert base != fast, "velocity_dn must affect the pattern, not just the fold"
        assert base != deep, "d_eff must affect the pattern, not just the fold"

    def test_grid_shape_and_range(self) -> None:
        fold, grid = generate_16x16_loom(SEED, 0.72)
        assert fold == 8
        assert len(grid) == 16
        assert all(len(row) == 16 for row in grid)
        assert all(0 <= value <= 255 for row in grid for value in row)

    def test_fold2_has_d2_symmetry_only(self) -> None:
        fold, grid = generate_16x16_loom(SEED, 0.20)
        assert fold == 2
        assert _flip_h(grid) == grid
        assert _flip_v(grid) == grid
        assert _rot180(grid) == grid

    def test_fold2_is_not_90_degree_symmetric(self) -> None:
        _, grid = generate_16x16_loom(SEED, 0.20)
        assert _rot90(grid) != grid, "fold 2 must not claim a symmetry it cannot have"

    def test_folds_4_8_12_have_exact_d4_symmetry(self) -> None:
        for novelty, fold in ((0.50, 4), (0.72, 8), (0.90, 12)):
            got_fold, grid = generate_16x16_loom(SEED, novelty)
            assert got_fold == fold
            assert _rot90(grid) == grid, f"fold {fold}: 90-degree rotation"
            assert _rot180(grid) == grid, f"fold {fold}: 180-degree rotation"
            assert _flip_h(grid) == grid, f"fold {fold}: horizontal reflection"
            assert _flip_v(grid) == grid, f"fold {fold}: vertical reflection"

    def test_folds_4_8_12_are_distinct_for_the_same_seed(self) -> None:
        grids = {fold: generate_16x16_loom(SEED, novelty)[1]
                 for novelty, fold in ((0.50, 4), (0.72, 8), (0.90, 12))}
        assert len({json.dumps(g) for g in grids.values()}) == 3

    def test_ascii_render_is_square_and_non_empty(self) -> None:
        _, grid = generate_16x16_loom(SEED, 0.72)
        art = render_loom_ascii(grid)
        lines = art.splitlines()
        assert len(lines) == 16
        assert all(len(line) == 16 for line in lines)


if __name__ == "__main__":
    unittest.main()
