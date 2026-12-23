"""The frozen balance configuration is loaded, validated and not hardcoded."""

from __future__ import annotations

import unittest
import shutil
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import dataclasses
from pathlib import Path
from singing_circle._engine.tribe.config import BalanceConfig, ConfigError, load_balance_config

class TestPortedConfigPy(unittest.TestCase):
    def test_loader_reads_every_documented_constant(self) -> None:
        cfg = load_balance_config()
        assert cfg.schema_version == "1.0"
        assert cfg.preset_name == "goldilocks_v1"
        assert cfg.ecology.allee_cliff == approx(0.30)
        assert cfg.ecology.regrowth_rate == approx(0.14)
        assert cfg.ecology.spoilage_rate == approx(0.28)
        assert cfg.ecology.famine_threshold == approx(0.40)
        assert cfg.social.fiedler_cut_threshold == approx(0.35)
        assert cfg.social.ego_drift_rate == approx(0.03)
        assert cfg.social.feast_trust_gain == approx(0.08)
        assert cfg.social.hoard_asymmetry_penalty == approx(0.12)
        assert cfg.meme.replicator_dt == approx(0.18)
        assert cfg.meme.inter_biome_diffusion == approx(0.06)
        assert cfg.meme.wayeb_synergy_boost == approx(0.35)
        assert cfg.concrescence.weights == approx((0.28, 0.24, 0.24, 0.24))
        assert cfg.concrescence.ema_alpha == approx(0.30)
        assert cfg.concrescence.trecena_min_positive_days == 10
        assert cfg.concrescence.trecena_min_net_growth == approx(0.04)
        assert cfg.concrescence.trecena_min_d_eff == approx(2.40)
        assert cfg.monte_carlo.min_survival_rate == approx(0.35)
        assert cfg.monte_carlo.max_survival_rate == approx(0.60)
        assert cfg.monte_carlo.min_crisis_rate == approx(0.15)
        assert cfg.monte_carlo.max_crisis_rate == approx(0.35)

    def test_relief_and_covenant_constants_are_loaded_not_hardcoded(self) -> None:
        cfg = load_balance_config()
        assert cfg.relief.relief_rate == approx(0.25)
        assert cfg.relief.header_keep == approx(0.05)
        assert cfg.covenant.clash_compatibility == approx(-0.45)
        assert cfg.covenant.sacred_compatibility == approx(0.35)
        assert cfg.covenant.clash_threshold == approx(0.10)
        assert cfg.meme_fitness.feast_surplus_bonus == approx(0.60)
        assert cfg.meme_fitness.vault_full_bonus == approx(0.60)

    def test_weights_sum_to_one(self) -> None:
        cfg = load_balance_config()
        assert abs(sum(cfg.concrescence.weights) - 1.0) <= 1e-9

    def test_config_is_frozen(self) -> None:
        cfg = load_balance_config()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            cfg.ecology.allee_cliff = 0.99  # type: ignore[misc]

    def test_missing_key_raises_a_named_error(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        broken = tmp_path / "broken.yaml"
        broken.write_text(
            'schema_version: "1.0"\npreset_name: "x"\necology:\n  allee_cliff: 0.30\n',
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ConfigError, "regrowth_rate"):
            load_balance_config(broken)

    def test_wrong_schema_version_is_refused(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        source = Path(__file__).resolve().parents[1] / "configs" / "balance_v1.yaml"
        copy = tmp_path / "copy.yaml"
        copy.write_text(
            source.read_text(encoding="utf-8").replace('"1.0"', '"0.9"'), encoding="utf-8"
        )
        with self.assertRaisesRegex(ConfigError, "schema_version"):
            load_balance_config(copy)

    def test_balance_config_type(self) -> None:
        assert isinstance(load_balance_config(), BalanceConfig)


if __name__ == "__main__":
    unittest.main()
