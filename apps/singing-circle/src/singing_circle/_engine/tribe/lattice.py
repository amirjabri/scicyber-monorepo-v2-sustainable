"""The three-biome perishable lattice (Tier 2).

One day, always computed from the pre-step snapshot so the result cannot depend
on iteration order:

1. **Spoilage, then harvest** -- ``available = surplus * (1 - spoilage_rate)
   + harvest_rate * eco``, both terms taken from the *pre-step* snapshot. Harvest
   is eco-linked on purpose: a biome below the Allee cliff has almost no eco, so
   it cannot harvest its way out of collapse. Its steady state is
   ``harvest_rate * eco / spoilage_rate`` (``0.10 * eco / 0.28``).
2. **Relief** -- the single richest biome holds the open hearth for the day
   (ties broken by sorted name) and gives to distressed, trusted neighbours. Each
   request is ``relief_rate * post_spoil``; if the requests together exceed
   ``post_spoil - header_keep`` they are scaled proportionally, so spoilage plus
   relief can never drain a donor below ``header_keep``.
3. **Parochial closure** -- a pair whose symmetrised trust is under the Fiedler
   cut threshold receives nothing, and the refusal is logged.
4. **Allee-gated regrowth** -- ``dEco = r * eco * (1 - eco/cap) * (eco - A) / A``,
   continuous at the cliff ``A`` and cap-aware.

Receiver overflow above ``cap`` is discarded, never minted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import BalanceConfig
from .trust_graph import TrustGraph


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else (min(value, high))


@dataclass(frozen=True)
class Biome:
    """One settlement's ecological state.

    Attributes:
        name: stable key (``river_clay``, ``brine_flats``, ``oak_ridge``).
        eco: ecological health in ``[0, cap]``.
        surplus: stored food in ``[0, cap]``.
        cap: carrying capacity for both quantities.
    """

    name: str
    eco: float
    surplus: float
    cap: float = 1.0


@dataclass(frozen=True)
class LatticeState:
    """The three biomes plus whatever the last step had to say about them."""

    biomes: tuple[Biome, ...]
    events: tuple[str, ...] = field(default_factory=tuple)

    def get(self, name: str) -> Biome:
        """Look a biome up by name."""
        for biome in self.biomes:
            if biome.name == name:
                return biome
        raise KeyError(f"unknown biome {name!r}")

    def famine_stress(self, threshold: float) -> float:
        """Fraction of biomes whose surplus is below the famine threshold."""
        if not self.biomes:
            return 0.0
        hungry = sum(1 for b in self.biomes if b.surplus < threshold)
        return hungry / len(self.biomes)


def advance(
    state: LatticeState, *, trust: TrustGraph, config: BalanceConfig
) -> LatticeState:
    """One day of spoilage, relief, closure and regrowth.

    Args:
        state: yesterday's biomes.
        trust: the trust graph (symmetrised before use).
        config: the frozen balance constants.

    Returns:
        A new :class:`LatticeState` with biomes sorted by name, every field
        clamped to ``[0, cap]``, and human-readable events.
    """
    biomes = sorted(state.biomes, key=lambda b: b.name)
    ecology = config.ecology
    spoilage = 1.0 - ecology.spoilage_rate
    harvest = ecology.harvest_rate
    available: dict[str, float] = {}
    for biome in biomes:
        # Both terms come from the pre-step snapshot; the cap is applied here so
        # relief never draws against food that does not fit.
        available[biome.name] = _clamp(
            biome.surplus * spoilage + harvest * biome.eco, 0.0, biome.cap
        )
    post = dict(available)
    events: list[str] = []

    # -- 2. one open hearth for the day ----------------------------------
    transfers: dict[str, float] = {}
    donor_name: str | None = None
    if biomes:
        donor_name = min(biomes, key=lambda b: (-post[b.name], b.name)).name
        donor_post = post[donor_name]
        budget = max(0.0, donor_post - config.relief.header_keep)
        index = {name: i for i, name in enumerate(trust.names)}
        trusted: list[str] = []
        for biome in biomes:
            name = biome.name
            if name == donor_name or post[name] >= donor_post:
                continue
            if post[name] >= ecology.famine_threshold:
                continue  # not distressed; the hearth is for famine relief
            i, j = index.get(donor_name), index.get(name)
            edge = 0.0 if i is None or j is None else 0.5 * (
                trust.matrix[i][j] + trust.matrix[j][i]
            )
            if edge < config.social.fiedler_cut_threshold:
                events.append(
                    f"closure {donor_name}->{name} (cut {edge:.3f} < "
                    f"{config.social.fiedler_cut_threshold:.3f})"
                )
                continue
            trusted.append(name)

        if trusted and budget > 0.0:
            wanted = {name: config.relief.relief_rate * donor_post for name in trusted}
            total = sum(wanted.values())
            scale = 1.0 if total <= budget else budget / total
            transfers = {name: wanted[name] * scale for name in trusted}
            for name in sorted(transfers):
                events.append(
                    f"relief {donor_name}->{name} {transfers[name]:.6f} (scale {scale:.6f})"
                )

    # -- 3-4. new surpluses and Allee-gated regrowth ----------------------
    moved = sum(transfers.values())
    updated: list[Biome] = []
    for biome in biomes:
        surplus = post[biome.name]
        if biome.name in transfers:
            surplus = min(biome.cap, surplus + transfers[biome.name])
        elif transfers and biome.name == donor_name:
            surplus = surplus - moved

        cap = biome.cap if biome.cap > 0.0 else 1.0
        allee = ecology.allee_cliff
        growth = (
            ecology.regrowth_rate
            * biome.eco
            * (1.0 - biome.eco / cap)
            * (biome.eco - allee)
            / allee
        )
        updated.append(
            Biome(
                name=biome.name,
                eco=_clamp(biome.eco + growth, 0.0, cap),
                surplus=_clamp(surplus, 0.0, biome.cap),
                cap=biome.cap,
            )
        )
    return LatticeState(biomes=tuple(updated), events=tuple(events))


__all__ = ["Biome", "LatticeState", "advance"]
