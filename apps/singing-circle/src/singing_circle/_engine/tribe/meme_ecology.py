"""Five competing norms per biome: replicator, diffusion, clash, covenant (Tier 2).

Invariants this module exists to keep:

* **Simplex.** Frequencies are non-negative and sum to one after *every* step.
  The replicator step is projected (clip, renormalise, renormalise again after
  diffusion), so drift cannot accumulate.
* **Bounded diversity.** ``norm_eff_dim = exp(H)`` over the five norms lies in
  ``[1, 5]``. This is the *meme* diversity index; ``D_eff`` is reserved for Tier
  1's 4-D participation ratio, and the two must not share a name.
* **Monotone covenant ratchet.** A synthesis moves one compatibility entry from
  its clash value to the sacred value and never back. Once mediated, a norm pair
  stays mediated -- that is the ratchet the design asks for.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import BalanceConfig
from .trust_graph import TrustGraph

#: The five traditions, in a fixed order (index order is the matrix order).
NORMS: tuple[str, ...] = (
    "open_hearth_feast",
    "crock_vaulting",
    "bride_capture",
    "reciprocal_bride_service",
    "trickster_cult",
)

#: The pair the GDD names as the canonical clash.
CLASH_PAIR: tuple[str, str] = ("open_hearth_feast", "crock_vaulting")


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return low if value < low else (min(value, high))


def _normalise(freqs: list[float]) -> list[float]:
    """Project onto the simplex; a degenerate vector becomes uniform."""
    cleaned = [max(0.0, v) if math.isfinite(v) else 0.0 for v in freqs]
    total = sum(cleaned)
    if total <= 0.0:
        return [1.0 / len(cleaned)] * len(cleaned)
    return [v / total for v in cleaned]


def norm_eff_dim(freqs: tuple[float, ...]) -> float:
    """Effective number of norms ``exp(H)``, clamped to ``[1, len(NORMS)]``.

    Args:
        freqs: frequency vector; need not be normalised.

    Returns:
        A number in ``[1, 5]``. A monomorphic vector returns ``1.0`` and a uniform
        one returns ``5.0``; a zero vector returns ``1.0`` rather than raising.
    """
    if not freqs:
        return 1.0
    projected = _normalise(list(freqs))
    entropy = -sum(p * math.log(p) for p in projected if p > 0.0)
    return _clamp(math.exp(entropy), 1.0, float(len(freqs)))


@dataclass(frozen=True)
class CovenantRegistry:
    """Norm compatibility ``C_kl``, with a ratchet that only moves one way."""

    matrix: tuple[tuple[float, ...], ...]
    sacred: float
    synthesized: tuple[tuple[str, str], ...] = ()

    @classmethod
    def initial(cls, config: BalanceConfig) -> CovenantRegistry:
        """Start from the frozen clash value and no mediations."""
        n = len(NORMS)
        rows = [[0.0] * n for _ in range(n)]
        k, l = NORMS.index(CLASH_PAIR[0]), NORMS.index(CLASH_PAIR[1])
        rows[k][l] = config.covenant.clash_compatibility
        rows[l][k] = config.covenant.clash_compatibility
        return cls(
            matrix=tuple(tuple(row) for row in rows),
            sacred=config.covenant.sacred_compatibility,
        )

    def compatibility_between(self, norm_a: str, norm_b: str) -> float:
        """The current ``C_kl`` for a pair of norms."""
        return self.matrix[NORMS.index(norm_a)][NORMS.index(norm_b)]

    def synthesize(self, norm_a: str, norm_b: str) -> CovenantRegistry:
        """Rewrite one pair to the sacred value. Idempotent; never reverts."""
        i, j = NORMS.index(norm_a), NORMS.index(norm_b)
        rows = [list(row) for row in self.matrix]
        rows[i][j] = self.sacred
        rows[j][i] = self.sacred
        pair: tuple[str, str] = (norm_a, norm_b) if norm_a <= norm_b else (norm_b, norm_a)
        pairs = tuple(sorted(set(self.synthesized) | {pair}))
        return CovenantRegistry(
            matrix=tuple(tuple(row) for row in rows), sacred=self.sacred,
            synthesized=pairs,
        )


@dataclass(frozen=True)
class MemeState:
    """Frequencies per biome, plus the compatibility matrix they are judged by."""

    biomes: tuple[str, ...]
    matrix: tuple[tuple[float, ...], ...]
    compatibility: tuple[tuple[float, ...], ...] = ()

    def _row(self, biome: str) -> tuple[float, ...]:
        return self.matrix[self.biomes.index(biome)]

    def freqs(self, biome: str) -> tuple[float, ...]:
        """The frequency vector for one biome."""
        return self._row(biome)

    def eff_dim(self, biome: str) -> float:
        """``exp(H)`` for one biome, in ``[1, 5]``."""
        return norm_eff_dim(self._row(biome))

    def clash_phi(self) -> float:
        """Clash friction: ``sum max(0, -C_kl) * min(p_k, p_l)`` over biomes."""
        if not self.compatibility:
            return 0.0
        total = 0.0
        n = len(NORMS)
        for row in self.matrix:
            for k in range(n):
                for l in range(k + 1, n):
                    penalty = max(0.0, -self.compatibility[k][l])
                    if penalty:
                        total += penalty * min(row[k], row[l])
        return total

    def harmony_phi(self) -> float:
        """Reconciled compatibility: ``sum max(0, C_kl) * min(p_k, p_l)``.

        Zero before a covenant ratchets the clash pair to its sacred value, and
        positive afterwards; the counterpart of :meth:`clash_phi`.
        """
        if not self.compatibility:
            return 0.0
        total = 0.0
        n = len(NORMS)
        for row in self.matrix:
            for k in range(n):
                for l in range(k + 1, n):
                    bonus = max(0.0, self.compatibility[k][l])
                    if bonus:
                        total += bonus * min(row[k], row[l])
        return total


def advance(
    state: MemeState,
    *,
    config: BalanceConfig,
    trust: TrustGraph,
    registry: CovenantRegistry,
    surplus: dict[str, float],
    is_wayeb: bool = False,
    feast: bool = False,
) -> tuple[MemeState, CovenantRegistry, dict]:
    """One day of meme ecology.

    Args:
        state: yesterday's frequencies.
        config: frozen balance constants.
        trust: the trust graph, for diffusion neighbours.
        registry: the covenant ratchet.
        surplus: ``{biome: surplus}`` used by the fitness bonuses.
        is_wayeb: whether covenants may be synthesised today.
        feast: whether a feast happened (boosts the feast norm).

    Returns:
        ``(new_state, new_registry, info)`` where ``info['covenants']`` counts the
        mediations performed this day.
    """
    info = {"covenants": 0}
    registry_after = registry

    # -- covenant synthesis, only inside Wayeb' --------------------------
    if is_wayeb and state.clash_phi() >= config.covenant.clash_threshold:
        n = len(NORMS)
        worst: tuple[float, int, int] | None = None
        for k in range(n):
            for l in range(k + 1, n):
                penalty = max(0.0, -registry_after.matrix[k][l])
                if penalty <= 0.0:
                    continue
                # Summed across biomes, on the same scale as ``clash_phi``.
                share = sum(min(row[k], row[l]) for row in state.matrix)
                candidate = (penalty * share, k, l)
                if worst is None or candidate[0] > worst[0] or (
                    candidate[0] == worst[0] and (k, l) < (worst[1], worst[2])
                ):
                    worst = candidate
        if worst is not None and worst[0] >= config.covenant.clash_threshold:
            k, l = worst[1], worst[2]
            registry_after = registry_after.synthesize(NORMS[k], NORMS[l])
            info["covenants"] = 1

    matrix_c = registry_after.matrix
    n_norms = len(NORMS)
    # -- replicator with compatibility fitness ---------------------------
    stepped: list[list[float]] = []
    for biome_name, row in zip(state.biomes, state.matrix):
        share = float(surplus.get(biome_name, 0.0))
        fitness = []
        for norm_index, norm in enumerate(NORMS):
            value = config.meme_fitness.baseline
            if norm == "open_hearth_feast":
                value += config.meme_fitness.feast_surplus_bonus * share
                if is_wayeb:
                    value += config.meme.wayeb_synergy_boost
            if norm == "crock_vaulting":
                value += config.meme_fitness.vault_full_bonus * (1.0 - share)
            value += sum(matrix_c[norm_index][other] * row[other] for other in range(n_norms))
            fitness.append(value)
        mean_fitness = sum(p * f for p, f in zip(row, fitness))
        updated = [
            p + config.meme.replicator_dt * p * (f - mean_fitness)
            for p, f in zip(row, fitness)
        ]
        stepped.append(_normalise(updated))

    # -- diffusion across trusted neighbours -----------------------------
    names = list(state.biomes)
    trust_index = {name: i for i, name in enumerate(trust.names)}
    diffusion = config.meme.inter_biome_diffusion
    diffused: list[list[float]] = []
    for position, biome_name in enumerate(names):
        neighbours = []
        for other_name in names:
            if other_name == biome_name:
                continue
            i, j = trust_index.get(biome_name), trust_index.get(other_name)
            if i is None or j is None:
                continue
            edge = 0.5 * (trust.matrix[i][j] + trust.matrix[j][i])
            if edge >= config.social.fiedler_cut_threshold:
                neighbours.append(other_name)
        blended = stepped[position]
        if neighbours:
            mean = _normalise(
                [
                    sum(state.freqs(name)[k] for name in neighbours) / len(neighbours)
                    for k in range(n_norms)
                ]
            )
            blended = _normalise(
                [(1.0 - diffusion) * blended[k] + diffusion * mean[k]
                 for k in range(n_norms)]
            )
        diffused.append(blended)

    new_state = MemeState(
        biomes=state.biomes,
        matrix=tuple(tuple(row) for row in diffused),
        compatibility=matrix_c,
    )
    return new_state, registry_after, info


__all__ = [
    "CLASH_PAIR",
    "NORMS",
    "CovenantRegistry",
    "MemeState",
    "advance",
    "norm_eff_dim",
]
