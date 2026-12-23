"""The deterministic world runner: trust x lattice x meme ecology (Tier 2).

Determinism contract, which the integration replay test proves in two separate
interpreters:

* one injected ``random.Random(seed)``; no module-level ``random.*`` anywhere;
* every iteration over names is over a **sorted** sequence, never a set or a
  dict's natural order;
* every subsystem reads the *pre-step* state and returns new state (no hidden
  mutation), so the result cannot depend on the order subsystems run in;
* the transcript stores one **canonical JSON** string per day, and the digest is
  taken over the whole sequence -- not over final totals, so a divergence that
  later re-converges is still caught.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from typing import Any

from .config import BalanceConfig, load_balance_config
from .lattice import Biome, LatticeState
from .lattice import advance as advance_lattice
from .meme_ecology import CovenantRegistry, MemeState
from .meme_ecology import advance as advance_memes
from .trust_graph import TrustGraph
from .trust_graph import advance as advance_trust

#: Default villagers. Names are the only identity the simulation uses.
AGENTS: tuple[str, ...] = ("Ix", "Kal", "Nim", "Wren")
#: The three biomes, with the GDD's starting eco and surplus.
BIOMES: tuple[Biome, ...] = (
    Biome(name="brine_flats", eco=0.68, surplus=0.24),
    Biome(name="oak_ridge", eco=0.72, surplus=0.26),
    Biome(name="river_clay", eco=0.78, surplus=0.30),
)
#: Wayeb' is the last five days of the 365-day Haab'.
HAAB_DAYS = 365
WAYEB_START = 360


def canonical(payload: Any) -> str:
    """Canonical JSON: sorted keys, no whitespace, ASCII off."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    """Hex digest of a string, used for per-day and whole-run hashing."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _uniform_memes(biomes: tuple[Biome, ...], norms: int) -> MemeState:
    return MemeState(
        biomes=tuple(sorted(b.name for b in biomes)),
        matrix=tuple(tuple(1.0 / norms for _ in range(norms)) for _ in biomes),
    )


@dataclass
class WorldRunner:
    """A seeded, replayable day-by-day simulation.

    Attributes:
        seed: the master seed, recorded in every snapshot.
        config: frozen balance constants.
        rng: an injected generator; the runner never touches global state.
        trust: current (asymmetric) trust graph.
        lattice: current biomes.
        memes: current norm frequencies.
        registry: the covenant ratchet.
        day_index: days simulated so far.
        transcript: canonical JSON per day, in order.
    """

    seed: int
    config: BalanceConfig
    rng: random.Random
    trust: TrustGraph
    lattice: LatticeState
    memes: MemeState
    registry: CovenantRegistry
    day_index: int = 0
    transcript: list[str] = field(default_factory=list)
    snapshots: list[dict[str, Any]] = field(default_factory=list)
    hoard_probability: float = 0.12
    feast_probability: float = 0.15

    @classmethod
    def boot(cls, seed: int, config: BalanceConfig | None = None) -> WorldRunner:
        """Start a world from the frozen configuration and the GDD's biomes."""
        cfg = config or load_balance_config()
        from .meme_ecology import NORMS

        return cls(
            seed=int(seed),
            config=cfg,
            rng=random.Random(int(seed)),
            trust=TrustGraph.uniform(AGENTS, 0.5),
            lattice=LatticeState(biomes=BIOMES),
            memes=_uniform_memes(BIOMES, len(NORMS)),
            registry=CovenantRegistry.initial(cfg),
        )

    def is_wayeb(self, day: int) -> bool:
        """Whether ``day`` falls inside the five-day Wayeb' portal."""
        return WAYEB_START <= (day % HAAB_DAYS) < HAAB_DAYS

    # -- one day ---------------------------------------------------------
    def step_day(self, *, feast: bool | None = None) -> dict[str, Any]:
        """Advance one day and return the snapshot that was appended.

        Args:
            feast: optional player-driven feast decision. ``None`` (the default)
                keeps the M2/M3 behaviour and draws the ambient feast from the
                injected random generator. Passing a value skips that draw, so
                the live hub can let a legal ``OFFER_FEAST`` ritual drive the
                next day without consuming extra randomness.
        """
        names = tuple(sorted(AGENTS))
        hoarder: str | None = None
        hoard_ratios: dict[str, float] | None = None
        if self.rng.random() < self.hoard_probability:
            hoarder = names[self.rng.randrange(len(names))]
            hoard_ratios = {name: (0.9 if name == hoarder else 0.0) for name in names}
        if feast is None:
            feast = self.rng.random() < self.feast_probability
        wayeb = self.is_wayeb(self.day_index)

        trust_after = advance_trust(
            self.trust, config=self.config, hoard_ratios=hoard_ratios, feast=feast
        )
        lattice_after = advance_lattice(
            self.lattice, trust=trust_after, config=self.config
        )
        surplus = {biome.name: biome.surplus for biome in lattice_after.biomes}
        memes_after, registry_after, info = advance_memes(
            self.memes,
            config=self.config,
            trust=trust_after,
            registry=self.registry,
            surplus=surplus,
            is_wayeb=wayeb,
            feast=feast,
        )

        self.trust = trust_after
        self.lattice = lattice_after
        self.memes = memes_after
        self.registry = registry_after
        self.day_index += 1

        snapshot = self.snapshot(
            hoarder=hoarder, feast=feast, wayeb=wayeb, covenants=info["covenants"]
        )
        encoded = canonical(snapshot)
        self.transcript.append(encoded)
        self.snapshots.append(snapshot)
        return snapshot

    def snapshot(
        self,
        *,
        hoarder: str | None = None,
        feast: bool = False,
        wayeb: bool = False,
        covenants: int = 0,
    ) -> dict[str, Any]:
        """A full, JSON-safe view of the current state."""
        edge = self.trust.weakest_cut()
        mean_trust = sum(
            self.trust.matrix[i][j]
            for i in range(len(self.trust.names))
            for j in range(len(self.trust.names))
            if i != j
        ) / max(1, len(self.trust.names) * (len(self.trust.names) - 1))
        return {
            "day": self.day_index,
            "seed": self.seed,
            "wayeb": wayeb,
            "feast": feast,
            "hoarder": hoarder,
            "covenants": covenants,
            "trust": {
                "mean": round(mean_trust, 12),
                "schism_depth": round(self.trust.schism_depth(), 12),
                "lam2": round(self.trust.lam2(), 12),
                "weakest_cut": [edge[0], edge[1], round(edge[2], 12)],
            },
            "biomes": [
                {
                    "name": biome.name,
                    "eco": round(biome.eco, 12),
                    "surplus": round(biome.surplus, 12),
                }
                for biome in self.lattice.biomes
            ],
            "memes": {
                name: {
                    "eff_dim": round(self.memes.eff_dim(name), 12),
                    "freqs": [round(v, 12) for v in self.memes.freqs(name)],
                }
                for name in self.memes.biomes
            },
            "phi": round(self.memes.clash_phi(), 12),
            "registry": [list(pair) for pair in self.registry.synthesized],
        }

    # -- many days --------------------------------------------------------
    def run(self, days: int) -> dict[str, Any]:
        """Run ``days`` steps and return digests plus the snapshots."""
        start = len(self.transcript)
        for _ in range(int(days)):
            self.step_day()
        per_day = [sha256_text(entry) for entry in self.transcript[start:]]
        return {
            "seed": self.seed,
            "days": int(days),
            "per_day": per_day,
            "digest": sha256_text("\n".join(self.transcript)),
            "snapshots": list(self.snapshots[start:]),
        }

    def all_finite(self) -> bool:
        """Whether every numeric field in every snapshot is finite."""
        def walk(value: Any) -> bool:
            if isinstance(value, float):
                return math.isfinite(value)
            if isinstance(value, dict):
                return all(walk(v) for v in value.values())
            if isinstance(value, list):
                return all(walk(v) for v in value)
            return True

        return all(walk(snapshot) for snapshot in self.snapshots)


__all__ = [
    "AGENTS",
    "BIOMES",
    "HAAB_DAYS",
    "WAYEB_START",
    "WorldRunner",
    "canonical",
    "sha256_text",
]
