"""The five-norm replicator: simplex, diversity bounds, clash, covenant ratchet."""

from __future__ import annotations

import unittest
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import math
from singing_circle._engine.tribe.config import load_balance_config
from singing_circle._engine.tribe.meme_ecology import (
    NORMS,
    CovenantRegistry,
    MemeState,
    advance,
    norm_eff_dim,
)
from singing_circle._engine.tribe.trust_graph import TrustGraph

BIOMES = ("brine_flats", "oak_ridge", "river_clay")

def _freqs(**over: float) -> tuple[float, ...]:
    base = {name: 1.0 / len(NORMS) for name in NORMS}
    base.update(over)
    total = sum(base.values())
    return tuple(base[name] / total for name in NORMS)

def _state(**over: dict[str, float]) -> MemeState:
    registry = CovenantRegistry.initial(load_balance_config())
    return MemeState(
        biomes=BIOMES,
        matrix=tuple(_freqs(**over.get(name, {})) for name in BIOMES),
        compatibility=registry.matrix,
    )

def _trust(value: float = 0.8) -> TrustGraph:
    return TrustGraph.uniform(BIOMES, value)

class TestPortedMemeEcologyPy(unittest.TestCase):
    def test_norms_are_the_five_named_traditions(self) -> None:
        assert NORMS == (
            "open_hearth_feast",
            "crock_vaulting",
            "bride_capture",
            "reciprocal_bride_service",
            "trickster_cult",
        )

    def test_simplex_invariant_holds_for_every_step(self) -> None:
        cfg = load_balance_config()
        state = _state()
        registry = CovenantRegistry.initial(cfg)
        for _ in range(200):
            state, registry, _info = advance(
                state,
                config=cfg,
                trust=_trust(),
                registry=registry,
                surplus={name: 0.30 for name in BIOMES},
            )
            for name in BIOMES:
                values = state.freqs(name)
                assert all(v >= 0.0 for v in values)
                assert abs(sum(values) - 1.0) <= 1e-9

    def test_norm_eff_dim_is_bounded(self) -> None:
        monomorphic = tuple(1.0 if i == 0 else 0.0 for i in range(len(NORMS)))
        assert norm_eff_dim(monomorphic) == approx(1.0)
        uniform = tuple(1.0 / len(NORMS) for _ in NORMS)
        assert norm_eff_dim(uniform) == approx(float(len(NORMS)))
        assert 1.0 <= norm_eff_dim(uniform) <= 5.0

    def test_eff_dim_stays_in_range_across_a_run(self) -> None:
        cfg = load_balance_config()
        state = _state()
        registry = CovenantRegistry.initial(cfg)
        for _ in range(60):
            state, registry, _info = advance(
                state,
                config=cfg,
                trust=_trust(),
                registry=registry,
                surplus={name: 0.30 for name in BIOMES},
            )
            for name in BIOMES:
                assert 1.0 - 1e-9 <= state.eff_dim(name) <= 5.0 + 1e-9

    def test_clash_friction_uses_the_compatibility_matrix(self) -> None:
        cfg = load_balance_config()
        clashing = _state(
            river_clay={"open_hearth_feast": 0.5, "crock_vaulting": 0.5}
        )
        phi_before = clashing.clash_phi()
        assert phi_before > 0.0
        registry = CovenantRegistry.initial(cfg)
        resolved, registry_after, info = advance(
            clashing,
            config=cfg,
            trust=_trust(),
            registry=registry,
            surplus={name: 0.30 for name in BIOMES},
            is_wayeb=True,
        )
        assert info["covenants"] >= 1
        assert resolved.clash_phi() < phi_before
        assert registry_after.compatibility_between("open_hearth_feast", "crock_vaulting") == (
            approx(cfg.covenant.sacred_compatibility)
        )

    def test_covenant_rewrite_is_monotone(self) -> None:
        cfg = load_balance_config()
        registry = CovenantRegistry.initial(cfg)
        once = registry.synthesize("open_hearth_feast", "crock_vaulting")
        twice = once.synthesize("open_hearth_feast", "crock_vaulting")
        assert twice.compatibility_between("open_hearth_feast", "crock_vaulting") == (
            approx(cfg.covenant.sacred_compatibility)
        )
        assert twice.synthesized == once.synthesized

    def test_no_covenant_outside_wayeb(self) -> None:
        cfg = load_balance_config()
        clashing = _state(
            river_clay={"open_hearth_feast": 0.5, "crock_vaulting": 0.5}
        )
        _state_after, registry_after, info = advance(
            clashing,
            config=cfg,
            trust=_trust(),
            registry=CovenantRegistry.initial(cfg),
            surplus={name: 0.30 for name in BIOMES},
            is_wayeb=False,
        )
        assert info["covenants"] == 0
        assert registry_after.synthesized == ()

    def test_diffusion_is_order_independent(self) -> None:
        cfg = load_balance_config()
        forward = _state(river_clay={"open_hearth_feast": 1.0})
        backward = MemeState(
            biomes=tuple(reversed(BIOMES)),
            matrix=tuple(reversed(forward.matrix)),
            compatibility=forward.compatibility,
        )
        a, _r1, _i1 = advance(forward, config=cfg, trust=_trust(), registry=CovenantRegistry.initial(cfg), surplus={n: 0.3 for n in BIOMES})
        b, _r2, _i2 = advance(backward, config=cfg, trust=_trust(), registry=CovenantRegistry.initial(cfg), surplus={n: 0.3 for n in BIOMES})
        assert {n: a.freqs(n) for n in BIOMES} == {n: b.freqs(n) for n in BIOMES}

    def test_entropy_is_finite_for_a_zero_vector(self) -> None:
        assert math.isfinite(norm_eff_dim((0.0,) * len(NORMS)))

    def test_harmony_phi_rises_only_after_a_covenant(self) -> None:
        cfg = load_balance_config()
        clashing = _state(
            river_clay={"open_hearth_feast": 0.5, "crock_vaulting": 0.5}
        )
        assert clashing.clash_phi() > 0.0
        assert clashing.harmony_phi() == 0.0
        resolved, registry_after, info = advance(
            clashing,
            config=cfg,
            trust=_trust(),
            registry=CovenantRegistry.initial(cfg),
            surplus={name: 0.30 for name in BIOMES},
            is_wayeb=True,
        )
        assert info["covenants"] >= 1
        assert registry_after.synthesized
        assert resolved.clash_phi() < clashing.clash_phi()
        assert resolved.harmony_phi() > 0.0


if __name__ == "__main__":
    unittest.main()
