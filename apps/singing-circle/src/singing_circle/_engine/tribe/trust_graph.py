"""Asymmetric trust between villagers, and the Fiedler cut it implies (Tier 2).

The graph is deliberately **not** symmetric: that asymmetry is the only place a
schism can be *seen*. A single daily step runs three moves, always from the
pre-step matrix:

1. **erosion** -- ``t <- t * (1 - ego_drift_rate)``. Absolute loss tracks the
   level, so warm relationships lose more trust per day than cold ones. This is
   the form recorded in GDD.md; the mean-reverting reading was rejected because it
   lets high trust repair itself for free and would fight feast healing.
2. **hoarding resentment** -- neighbours of a above-median hoarder lose trust in
   the hoarder, so the penalty lands on the *incoming* edge and the matrix becomes
   asymmetric.
3. **feast healing** -- a feast adds ``feast_trust_gain`` in both directions.

Every read of the matrix is bounded by ``[0, 1]``, and every iteration is over
sorted names so a replay cannot depend on dictionary order.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from singing_circle._engine.scicyber.linalg import fiedler

from .config import BalanceConfig


def _clamp(value: float) -> float:
    return 0.0 if value < 0.0 else (min(value, 1.0))


@dataclass(frozen=True)
class TrustGraph:
    """An immutable ``N x N`` trust matrix in sorted-name order.

    Attributes:
        names: sorted agent names; index order is the matrix order.
        matrix: row-major tuple of tuples, diagonal zero, values in ``[0, 1]``.
    """

    names: tuple[str, ...]
    matrix: tuple[tuple[float, ...], ...]

    @classmethod
    def uniform(cls, names: Sequence[str], value: float = 0.5) -> TrustGraph:
        """A symmetric graph where every pair trusts at ``value``."""
        ordered = tuple(sorted(str(n) for n in names))
        n = len(ordered)
        clamped = _clamp(float(value))
        rows = tuple(
            tuple(0.0 if i == j else clamped for j in range(n)) for i in range(n)
        )
        return cls(names=ordered, matrix=rows)

    # -- reads -----------------------------------------------------------
    def _index(self, name: str) -> int:
        try:
            return self.names.index(name)
        except ValueError as exc:
            raise KeyError(f"unknown agent {name!r}") from exc

    def get(self, agent_a: str, agent_b: str) -> float:
        """Trust that ``agent_a`` extends to ``agent_b``."""
        return self.matrix[self._index(agent_a)][self._index(agent_b)]

    def with_edge(self, agent_a: str, agent_b: str, value: float) -> TrustGraph:
        """Return a copy with one symmetric edge set to ``value`` (clamped)."""
        i, j = self._index(agent_a), self._index(agent_b)
        rows = [list(row) for row in self.matrix]
        rows[i][j] = _clamp(float(value))
        rows[j][i] = _clamp(float(value))
        return TrustGraph(self.names, tuple(tuple(row) for row in rows))

    def symmetrized(self) -> list[list[float]]:
        """``0.5 * (T + T^T)``; the matrix the spectrum is computed on."""
        n = len(self.names)
        return [
            [0.5 * (self.matrix[i][j] + self.matrix[j][i]) for j in range(n)]
            for i in range(n)
        ]

    def lam2(self) -> float:
        """Fiedler value of the symmetrised normalised Laplacian."""
        return fiedler(self.symmetrized())[0]

    def weakest_cut(self) -> tuple[str, str, float]:
        """The least-trusted pair, ties broken by sorted ``(name_a, name_b)``.

        The tie-break is load-bearing: on a symmetric graph every pair ties, and
        any dependence on insertion order would leak straight into the replay
        digest.
        """
        n = len(self.names)
        best: tuple[str, str, float] | None = None
        for i in range(n):
            for j in range(i + 1, n):
                weight = 0.5 * (self.matrix[i][j] + self.matrix[j][i])
                candidate = (self.names[i], self.names[j], weight)
                if best is None or (weight, candidate[0], candidate[1]) < (
                    best[2],
                    best[0],
                    best[1],
                ):
                    best = candidate
        assert best is not None
        return best

    def cut_below(self, threshold: float) -> list[tuple[str, str, float]]:
        """Every pair whose symmetrised trust is below ``threshold``."""
        n = len(self.names)
        edges: list[tuple[str, str, float]] = []
        for i in range(n):
            for j in range(i + 1, n):
                weight = 0.5 * (self.matrix[i][j] + self.matrix[j][i])
                if weight < threshold:
                    edges.append((self.names[i], self.names[j], weight))
        return edges

    def schism_depth(self) -> float:
        """Largest one-sided gap ``|t[i][j] - t[j][i]|``."""
        n = len(self.names)
        return max(
            (abs(self.matrix[i][j] - self.matrix[j][i]) for i in range(n) for j in range(i + 1, n)),
            default=0.0,
        )


def advance(
    graph: TrustGraph,
    *,
    config: BalanceConfig,
    hoard_ratios: Mapping[str, float] | None = None,
    feast: bool = False,
) -> TrustGraph:
    """One day of trust dynamics, computed entirely from the pre-step matrix.

    Args:
        graph: yesterday's trust.
        config: the frozen balance constants.
        hoard_ratios: ``{agent: hoard_ratio}`` for the day, or ``None``.
        feast: whether an open-hearth feast happened today.

    Returns:
        A new :class:`TrustGraph` with the diagonal zero and every edge in
        ``[0, 1]``.
    """
    names = graph.names
    n = len(names)
    matrix = [[graph.matrix[i][j] for j in range(n)] for i in range(n)]

    erosion = 1.0 - config.social.ego_drift_rate
    for i in range(n):
        for j in range(n):
            if i != j:
                matrix[i][j] *= erosion

    if hoard_ratios:
        ratios = [float(hoard_ratios.get(name, 0.0)) for name in names]
        median = statistics.median(ratios)
        penalty = config.social.hoard_asymmetry_penalty
        for hoarder_index, ratio in enumerate(ratios):
            if ratio <= median:
                continue
            for other in range(n):
                if other != hoarder_index:
                    # The receiver resents the hoarder, so the incoming edge falls.
                    matrix[other][hoarder_index] -= penalty

    if feast:
        gain = config.social.feast_trust_gain
        for i in range(n):
            for j in range(n):
                if i != j:
                    matrix[i][j] += gain

    rows = tuple(
        tuple(0.0 if i == j else _clamp(matrix[i][j]) for j in range(n))
        for i in range(n)
    )
    return TrustGraph(names=names, matrix=rows)


__all__ = ["TrustGraph", "advance"]
