"""Tier 2 adapter: map a snapshot plus world metrics into a topology state."""

from __future__ import annotations

import unittest
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import math
import scicyber
from singing_circle.daykeeper.contracts import BiomeSnapshot
from singing_circle._engine.scicyber.harness import RejectionCode, TruthContext
from singing_circle._engine.tribe.adapter import glyphlang_truth_validator, snapshot_to_topology

def snapshot(**over: object) -> BiomeSnapshot:
    base: dict[str, object] = {
        "biome_name": "river_clay",
        "day_index": 137,
        "surplus_food": 0.30,
        "is_wayeb": False,
        "novelty_n": 0.60,
        "d_eff": 2.80,
        "eco": 0.80,
        "trust_cut": 0.40,
    }
    base.update(over)
    return BiomeSnapshot(**base)  # type: ignore[arg-type]

def proposal(**over: object) -> dict[str, object]:
    base: dict[str, object] = {
        "symbol": "offer_feast",
        "tones": [0, 2, 4, 1],
        "fields": {
            "sender": "river_clay",
            "target": "brine_flats",
            "day": 137,
            "loom_seed": [1, 2, 3],
            "novelty": 0.72,
        },
    }
    base.update(over)
    return base

class TestPortedAdapterPy(unittest.TestCase):
    def test_maps_all_fields(self) -> None:
        state = snapshot_to_topology(
            snapshot(novelty_n=0.62, is_wayeb=True),
            fiedler=0.7,
            mean_trust=0.6,
            clash_phi=0.2,
            famine_stress=0.1,
        )
        assert state.lambda_2 == approx(0.7)
        assert state.d_eff == approx(2.8)
        assert state.coherence == approx(0.6)
        assert state.novelty == approx(0.62)
        assert state.strain == approx(0.2)
        assert state.resonance_window is True

    def test_d_eff_falls_back_to_participation_ratio(self) -> None:
        state = snapshot_to_topology(
            snapshot(d_eff=0.0, novelty_n=0.5, eco=0.5, trust_cut=0.5, surplus_food=0.5)
        )
        assert state.d_eff == approx(4.0)

    def test_d_eff_is_clamped(self) -> None:
        assert snapshot_to_topology(snapshot(d_eff=9.0)).d_eff == approx(4.0)
        assert snapshot_to_topology(snapshot(d_eff=0.5)).d_eff == approx(1.0)
        assert snapshot_to_topology(snapshot(d_eff=-1.0, novelty_n=0.5, eco=0.5, trust_cut=0.5, surplus_food=0.5)).d_eff == approx(4.0)

    def test_coherence_falls_back_to_trust_cut(self) -> None:
        state = snapshot_to_topology(snapshot(trust_cut=0.42), mean_trust=None)
        assert state.coherence == approx(0.42)

    def test_strain_is_the_maximum_stressor(self) -> None:
        state = snapshot_to_topology(
            snapshot(eco=0.90), clash_phi=0.20, famine_stress=0.30
        )
        assert state.strain == approx(0.30)

    def test_explicit_strain_overrides_derivation(self) -> None:
        state = snapshot_to_topology(snapshot(eco=0.10), strain=0.42)
        assert state.strain == approx(0.42)

    def test_resonance_window_comes_from_snapshot(self) -> None:
        assert snapshot_to_topology(snapshot(is_wayeb=True)).resonance_window is True

    def test_adapter_is_pure_and_deterministic(self) -> None:
        original = snapshot(is_wayeb=True)
        first = snapshot_to_topology(original, fiedler=0.5, mean_trust=0.6)
        second = snapshot_to_topology(original, fiedler=0.5, mean_trust=0.6)
        assert first == second
        assert original == snapshot(is_wayeb=True)

    def test_adapter_rejects_non_finite_snapshot_fields(self) -> None:
        for metric in ["eco", "trust_cut", "surplus_food", "novelty_n", "d_eff"]:
            with self.subTest(metric=metric):
                with self.assertRaisesRegex(ValueError, metric):
                    snapshot_to_topology(snapshot(**{metric: math.nan}))

    def test_adapter_rejects_non_finite_metrics(self) -> None:
        for keyword in ["fiedler", "mean_trust", "clash_phi", "famine_stress", "strain"]:
            with self.subTest(keyword=keyword):
                kwargs = {keyword: math.nan}
                with self.assertRaisesRegex(ValueError, keyword):
                    snapshot_to_topology(snapshot(), **kwargs)

    def test_lambda2_is_clamped(self) -> None:
        assert snapshot_to_topology(snapshot(), fiedler=3.0).lambda_2 == approx(2.0)
        assert snapshot_to_topology(snapshot(), fiedler=-1.0).lambda_2 == approx(0.0)

    def test_adapter_is_not_in_tier1(self) -> None:
        assert not hasattr(scicyber, "snapshot_to_topology")

    def test_validator_refuses_feast_without_resource(self) -> None:
        verdict = glyphlang_truth_validator(
            proposal(), TruthContext(resource_level=0.10)
        )
        assert verdict.ok is False
        assert verdict.code is RejectionCode.HONESTY
        assert "0.15" in verdict.reason

    def test_validator_accepts_feast_with_resource(self) -> None:
        verdict = glyphlang_truth_validator(
            proposal(), TruthContext(resource_level=0.20)
        )
        assert verdict.ok is True
        assert verdict.code is None

    def test_validator_refuses_covenant_outside_special_window(self) -> None:
        verdict = glyphlang_truth_validator(
            proposal(symbol="propose_covenant"),
            TruthContext(resource_level=0.20, special_window=False),
        )
        assert verdict.ok is False
        assert verdict.code is RejectionCode.HONESTY
        assert "Wayeb" in verdict.reason

    def test_validator_accepts_covenant_inside_special_window(self) -> None:
        verdict = glyphlang_truth_validator(
            proposal(symbol="propose_covenant"),
            TruthContext(resource_level=0.20, special_window=True),
        )
        assert verdict.ok is True

    def test_validator_uses_sealed_artifact_context_for_gift(self) -> None:
        verdict = glyphlang_truth_validator(
            proposal(symbol="gift_tablet"),
            TruthContext(resource_level=0.20, sealed_artifact=True),
        )
        assert verdict.ok is True

    def test_validator_rejects_unknown_symbol(self) -> None:
        verdict = glyphlang_truth_validator(
            proposal(symbol="not_a_symbol"), TruthContext(resource_level=0.20)
        )
        assert verdict.ok is False
        assert verdict.code is RejectionCode.SYMBOL

    def test_validator_rejects_malformed_proposal(self) -> None:
        verdict = glyphlang_truth_validator({}, TruthContext(resource_level=0.20))
        assert verdict.ok is False
        assert verdict.code is RejectionCode.MALFORMED

    def test_validator_rejects_bad_loom_seed(self) -> None:
        bad = proposal(fields={"sender": "a", "target": "b", "loom_seed": [1, 2]})
        verdict = glyphlang_truth_validator(bad, TruthContext(resource_level=0.20))
        assert verdict.ok is False
        assert verdict.code is RejectionCode.MALFORMED


if __name__ == "__main__":
    unittest.main()
