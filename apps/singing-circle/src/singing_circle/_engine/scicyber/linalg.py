"""Tier 1 linear algebra: Laplacians, a Jacobi eigensolver, and the Fiedler value.

Everything here is pure Python. Tier 1 may import ``glyphlang`` only, so numpy is
not an option, and at the sizes this project cares about (3 to 21 agents) a cyclic
Jacobi sweep costs microseconds anyway.

Three numerical promises
------------------------
* **Deterministic.** Fixed sweep order, fixed pivot tie-break, no dictionaries
  iterated for arithmetic. Two interpreters produce the same numbers.
* **No NaN from a degenerate graph.** A zero-degree node contributes
  ``D^(-1/2) = 0`` to the normalised Laplacian, so a disconnected graph reports
  ``lambda_2 = 0.0`` rather than dividing by zero.
* **Snapped at zero.** Eigenvalues below ``ZERO_TOL`` are reported as exactly
  ``0.0``: the symmetrised Laplacian cannot be negative, and -1e-17 must not leak
  into a threshold comparison.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

#: Eigenvalues smaller than this in magnitude are reported as exactly zero.
ZERO_TOL = 1e-12
#: Convergence tolerance on the off-diagonal Frobenius norm.
DEFAULT_TOL = 1e-12
#: Sweep cap: 100 is far beyond the ~8 sweeps a 21x21 matrix needs.
DEFAULT_MAX_SWEEPS = 100


def build_adjacency(
    rows: Mapping[str, Mapping[str, float]], names: Sequence[str]
) -> list[list[float]]:
    """Build a symmetric dense adjacency matrix in ``names`` order.

    Args:
        rows: ``{row_name: {column_name: weight}}``. Weights are made symmetric
            by taking the larger of the two directions, so a one-sided entry
            still produces a usable matrix.
        names: the canonical ordering (callers pass sorted names).

    Returns:
        A dense ``len(names) x len(names)`` matrix.

    Raises:
        KeyError: if ``rows`` names a node that is not in ``names``.
    """
    index = {name: i for i, name in enumerate(names)}
    n = len(names)
    matrix = [[0.0] * n for _ in range(n)]
    for row_name, columns in rows.items():
        if row_name not in index:
            raise KeyError(f"unknown node {row_name!r}")
        i = index[row_name]
        for column_name, weight in columns.items():
            if column_name not in index:
                raise KeyError(f"unknown node {column_name!r}")
            j = index[column_name]
            value = max(float(weight), matrix[i][j])
            matrix[i][j] = value
            matrix[j][i] = value
    return matrix


def degree(adjacency: Sequence[Sequence[float]]) -> list[float]:
    """Weighted degree of every node."""
    return [float(sum(row)) for row in adjacency]


def laplacian(adjacency: Sequence[Sequence[float]]) -> list[list[float]]:
    """Combinatorial Laplacian ``D - A``."""
    n = len(adjacency)
    deg = degree(adjacency)
    return [
        [deg[i] if i == j else -float(adjacency[i][j]) for j in range(n)]
        for i in range(n)
    ]


def normalized_laplacian(adjacency: Sequence[Sequence[float]]) -> list[list[float]]:
    """Symmetric normalised Laplacian ``D^(-1/2) L D^(-1/2)``.

    A zero-degree node gets a zero diagonal, which keeps the matrix finite and
    makes every isolated component contribute its own zero eigenvalue. Spectra of
    this matrix lie in ``[0, 2]``.
    """
    n = len(adjacency)
    deg = degree(adjacency)
    inv_sqrt = [(1.0 / math.sqrt(d)) if d > 0.0 else 0.0 for d in deg]
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        if deg[i] <= 0.0:
            continue
        for j in range(n):
            if i == j:
                out[i][j] = 1.0
            elif deg[j] > 0.0:
                out[i][j] = -float(adjacency[i][j]) * inv_sqrt[i] * inv_sqrt[j]
    return out


def jacobi_eigen(
    matrix: Sequence[Sequence[float]],
    tol: float = DEFAULT_TOL,
    max_sweeps: int = DEFAULT_MAX_SWEEPS,
) -> tuple[list[float], list[list[float]]]:
    """Eigen-decompose a symmetric matrix by cyclic Jacobi rotations.

    Args:
        matrix: square symmetric matrix.
        tol: off-diagonal Frobenius tolerance for early exit.
        max_sweeps: rotation sweeps before giving up.

    Returns:
        ``(values, vectors)`` with values ascending and ``vectors[i]`` the
        eigenvector for ``values[i]``. Values below ``ZERO_TOL`` snap to ``0.0``.

    Raises:
        ValueError: if ``matrix`` is not square.
    """
    n = len(matrix)
    if any(len(row) != n for row in matrix):
        raise ValueError("jacobi_eigen requires a square matrix")
    a = [[float(value) for value in row] for row in matrix]
    vectors = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for _ in range(max_sweeps):
        off = math.sqrt(
            sum(a[i][j] * a[i][j] for i in range(n) for j in range(n) if i != j)
        )
        if off <= tol:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) <= 1e-18:
                    continue
                theta = (a[q][q] - a[p][p]) / (2.0 * apq)
                if theta >= 0.0:
                    t = 1.0 / (theta + math.sqrt(1.0 + theta * theta))
                else:
                    t = -1.0 / (-theta + math.sqrt(1.0 + theta * theta))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
                for k in range(n):
                    vkp, vkq = vectors[k][p], vectors[k][q]
                    vectors[k][p] = c * vkp - s * vkq
                    vectors[k][q] = s * vkp + c * vkq

    order = sorted(range(n), key=lambda i: a[i][i])
    values = [0.0 if abs(a[i][i]) < ZERO_TOL else float(a[i][i]) for i in order]
    columns = [[vectors[row][i] for row in range(n)] for i in order]
    return values, columns


def jacobi_eigenvalues(
    matrix: Sequence[Sequence[float]],
    tol: float = DEFAULT_TOL,
    max_sweeps: int = DEFAULT_MAX_SWEEPS,
) -> list[float]:
    """Eigenvalues only (ascending, zero-snapped)."""
    values, _ = jacobi_eigen(matrix, tol=tol, max_sweeps=max_sweeps)
    return values


def fiedler(adjacency: Sequence[Sequence[float]]) -> tuple[float, list[float]]:
    """Algebraic connectivity and its vector, on the normalised Laplacian.

    Args:
        adjacency: symmetric adjacency matrix.

    Returns:
        ``(lambda_2, vector)``. ``lambda_2`` is ``0.0`` for a single node or a
        disconnected graph -- never ``NaN`` -- which is exactly what the cut
        threshold needs for a parochial, unbridged world.
    """
    n = len(adjacency)
    if n == 0:
        return 0.0, []
    if n == 1:
        return 0.0, [0.0]
    values, vectors = jacobi_eigen(normalized_laplacian(adjacency))
    lam2 = max(0.0, values[1])
    vector = list(vectors[1])
    # Deterministic sign: the largest-magnitude component is positive.
    biggest = max(range(n), key=lambda i: (abs(vector[i]), -i))
    if vector[biggest] < 0.0:
        vector = [-v for v in vector]
    return lam2, vector


def von_neumann_entropy(adjacency: Sequence[Sequence[float]]) -> float:
    """Normalised von Neumann entropy of the normalised Laplacian in [0, 1].

    Only non-zero eigenvalues contribute (``0 * log 0 = 0``), and the result is
    divided by ``log(n)`` so different graph sizes are comparable. A single node
    or a graph with no spectrum reports ``0.0``.
    """
    n = len(adjacency)
    if n <= 1:
        return 0.0
    total = 0.0
    for value in jacobi_eigenvalues(normalized_laplacian(adjacency)):
        if value > ZERO_TOL:
            total -= value * math.log(value)
    scale = math.log(n)
    return max(0.0, min(1.0, total / scale)) if scale > 0.0 else 0.0


__all__ = [
    "DEFAULT_MAX_SWEEPS",
    "DEFAULT_TOL",
    "ZERO_TOL",
    "build_adjacency",
    "degree",
    "fiedler",
    "jacobi_eigen",
    "jacobi_eigenvalues",
    "laplacian",
    "normalized_laplacian",
    "von_neumann_entropy",
]
