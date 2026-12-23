"""Tier 1 directed 3-cycle circulation metric (Kula anti-clique ratio)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True, slots=True)
class KulaAssessment:
    """Diagnostic summary of directed 3-cycle circulation vs 2-cycle lock-in."""

    ratio: float
    trace_w2: float
    trace_w3: float
    active_edges: int
    clique_flagged: bool


def _zero_diagonal(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    n = len(matrix)
    out: list[list[float]] = []
    for i in range(n):
        row = list(matrix[i])
        if len(row) != n:
            raise ValueError("adjacency matrix must be square")
        cleaned = [0.0 if i == j else max(0.0, float(row[j])) for j in range(n)]
        out.append(cleaned)
    return out


def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    n = len(a)
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        ai = a[i]
        oi = out[i]
        for k in range(n):
            aik = ai[k]
            if aik == 0.0:
                continue
            bk = b[k]
            for j in range(n):
                oi[j] += aik * bk[j]
    return out


def _trace(m: list[list[float]]) -> float:
    return sum(m[i][i] for i in range(len(m)))


def kula_circulation_ratio(
    weights: Sequence[Sequence[float]],
    *,
    eps: float = 1e-12,
) -> float:
    """Compute Tr(W^3) / (Tr(W^2) + Tr(W^3) + eps) on zero-diagonal non-negative W."""
    w = _zero_diagonal(weights)
    if not w:
        return 0.0
    w2 = _matmul(w, w)
    w3 = _matmul(w2, w)
    tr2 = _trace(w2)
    tr3 = _trace(w3)
    return tr3 / (tr2 + tr3 + eps)


def evaluate_kula_circulation(
    weights: Sequence[Sequence[float]],
    *,
    min_active_edges: int = 6,
    flag_threshold: float = 0.25,
    eps: float = 1e-12,
) -> KulaAssessment:
    """Evaluate Kula ratio and flag bilateral cliques once graph has enough activity."""
    w = _zero_diagonal(weights)
    active_edges = sum(1 for row in w for val in row if val > 0.0)
    if not w:
        return KulaAssessment(0.0, 0.0, 0.0, 0, False)

    w2 = _matmul(w, w)
    w3 = _matmul(w2, w)
    tr2 = _trace(w2)
    tr3 = _trace(w3)
    ratio = tr3 / (tr2 + tr3 + eps)
    flagged = active_edges >= min_active_edges and ratio < flag_threshold
    return KulaAssessment(
        ratio=round(ratio, 9),
        trace_w2=round(tr2, 9),
        trace_w3=round(tr3, 9),
        active_edges=active_edges,
        clique_flagged=flagged,
    )
