"""Tier 1 linear algebra: Laplacians, a pure-Python Jacobi solver, and Fiedler.

No numpy: Tier 1 may import `glyphlang` only, so the eigensolver is written here
and used by Tier 2. The expected spectra below were measured independently with
numpy before being pinned, because a hand-derived value is exactly the kind of
claim that should be checked (my first draft asserted {0, 2-sqrt2, 2, 2+sqrt2}
for the *normalized* P4 Laplacian, whose trace would have been 3, not 4).
"""

from __future__ import annotations

import unittest
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import math
from singing_circle._engine.scicyber.linalg import (
    build_adjacency,
    degree,
    fiedler,
    jacobi_eigenvalues,
    laplacian,
    normalized_laplacian,
    von_neumann_entropy,
)

P4 = [[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]]

K4 = [[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]]

TWO_EDGES = [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]

ISOLATE = [[0, 1, 0], [1, 0, 1], [0, 1, 0]]

def _close(actual: list[float], expected: list[float], tol: float = 1e-9) -> bool:
    if len(actual) != len(expected):
        return False
    return all(abs(a - e) <= tol for a, e in zip(actual, expected))

class TestPortedLinalgPy(unittest.TestCase):
    def test_degree_and_unnormalized_laplacian(self) -> None:
        assert degree(P4) == [1.0, 2.0, 2.0, 1.0]
        L = laplacian(P4)
        assert L[0][0] == 1.0 and L[1][1] == 2.0
        assert L[0][1] == -1.0 and L[0][2] == 0.0
        assert abs(sum(sum(row) for row in L)) < 1e-12

    def test_jacobi_on_unnormalized_k4(self) -> None:
        values = jacobi_eigenvalues(laplacian(K4))
        assert _close(values, [0.0, 4.0, 4.0, 4.0]), values

    def test_jacobi_on_unnormalized_p4(self) -> None:
        root2 = math.sqrt(2.0)
        values = jacobi_eigenvalues(laplacian(P4))
        assert _close(values, [0.0, 2.0 - root2, 2.0, 2.0 + root2]), values

    def test_normalized_laplacian_on_k4(self) -> None:
        values = jacobi_eigenvalues(normalized_laplacian(K4))
        assert _close(values, [0.0, 4.0 / 3.0, 4.0 / 3.0, 4.0 / 3.0]), values

    def test_normalized_laplacian_on_p4(self) -> None:
        values = jacobi_eigenvalues(normalized_laplacian(P4))
        assert _close(values, [0.0, 0.5, 1.5, 2.0]), values

    def test_normalized_spectrum_stays_within_zero_and_two(self) -> None:
        for adjacency in (P4, K4, TWO_EDGES):
            values = jacobi_eigenvalues(normalized_laplacian(adjacency))
            assert all(-1e-9 <= v <= 2.0 + 1e-9 for v in values), values

    def test_disconnected_graph_has_zero_lambda2_and_no_nan(self) -> None:
        values = jacobi_eigenvalues(normalized_laplacian(TWO_EDGES))
        assert _close(values, [0.0, 0.0, 2.0, 2.0]), values
        lam2, vector = fiedler(TWO_EDGES)
        assert lam2 == 0.0
        assert all(math.isfinite(v) for v in vector)

    def test_zero_degree_node_is_handled(self) -> None:
        single = [[0.0]]
        assert jacobi_eigenvalues(normalized_laplacian(single)) == [0.0]
        lam2, vector = fiedler(single)
        assert lam2 == 0.0 and vector == [0.0]
        assert all(math.isfinite(v) for v in vector)

    def test_fiedler_on_p4_is_one_half(self) -> None:
        lam2, vector = fiedler(P4)
        assert abs(lam2 - 0.5) <= 1e-9, lam2
        assert abs(sum(v * v for v in vector) - 1.0) <= 1e-6
        assert abs(sum(vector)) <= 1e-6  # orthogonal to the constant vector

    def test_jacobi_is_deterministic_and_tie_stable(self) -> None:
        first = jacobi_eigenvalues(normalized_laplacian(K4))
        second = jacobi_eigenvalues(normalized_laplacian(K4))
        assert first == second
        # A symmetric graph has repeated eigenvalues; the solver must not depend on
        # dict or set ordering to reach them.
        reversed_rows = [row[::-1] for row in K4[::-1]]
        third = jacobi_eigenvalues(normalized_laplacian(reversed_rows))
        assert _close(first, third), (first, third)

    def test_von_neumann_entropy_is_finite_and_bounded(self) -> None:
        h_k4 = von_neumann_entropy(K4)
        assert math.isfinite(h_k4) and h_k4 >= 0.0
        h_disconnected = von_neumann_entropy(TWO_EDGES)
        assert math.isfinite(h_disconnected) and h_disconnected >= 0.0

    def test_build_adjacency_uses_sorted_names(self) -> None:
        adj = build_adjacency({"b": {"a": 0.5, "c": 0.25}}, ["a", "b", "c"])
        assert adj[0][1] == 0.5 and adj[1][0] == 0.5
        assert adj[1][2] == 0.25 and adj[2][1] == 0.25
        assert adj[0][0] == 0.0
        with self.assertRaises(KeyError):
            build_adjacency({"z": {"a": 1.0}}, ["a", "b"])


if __name__ == "__main__":
    unittest.main()
