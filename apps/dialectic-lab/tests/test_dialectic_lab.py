import tempfile
import unittest
from pathlib import Path

from dialectic_lab import (
    DialecticDomainState,
    DialecticReducer,
    JsonlCassettePort,
    SandboxGatePort,
    evaluate_drought_risk_pooling,
    strip_gemma_thoughts,
)
from glyphlang import LatentLoopTelemetry, RecurrentSteeringSchedule
from shamanic_engine import (
    DeterministicTestSigner,
    HarnessRunner,
    RitualArcState,
    ShamanicRitualEngine,
)


class _DeterministicTricksterStub:
    def propose(self, *, actor_id, context, schedule: RecurrentSteeringSchedule):
        return (
            {
                "source_domain": "kung_hxaro_exchange",
                "target_domain": "decentralized_microgrid_reserves",
                "shared_invariant": "Delayed asymmetric transfers prevent localized shock collapse.",
                "variable_map": [
                    ["surplus_gift", "healthy_pack_dispatch"],
                    ["drought_shock", "cloud_cover_outage"],
                ],
                "falsifier": "If pooled survival fails to beat isolated baseline over 30 drought shocks, reject.",
            },
            LatentLoopTelemetry((0.28, 0.12, 0.04), 3.7, 420),
        )


class TestDialecticLab(unittest.TestCase):
    def test_hxaro_risk_pooling_beats_isolated_baseline(self) -> None:
        self.assertGreater(
            evaluate_drought_risk_pooling(pooling_enabled=True),
            evaluate_drought_risk_pooling(pooling_enabled=False),
        )

    def test_strip_gemma_thoughts(self) -> None:
        self.assertEqual(strip_gemma_thoughts('<think>abc</think>{"ok": true}'), '{"ok": true}')

    def test_end_to_end_signed_cassette_and_domain_reducer(self) -> None:
        signer = DeterministicTestSigner(
            bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
        )
        with tempfile.TemporaryDirectory() as tmp:
            cassette = JsonlCassettePort(Path(tmp) / "trace.jsonl")
            runner: HarnessRunner[DialecticDomainState] = HarnessRunner(
                engine=ShamanicRitualEngine(),
                proposal_port=_DeterministicTricksterStub(),
                gate_port=SandboxGatePort(),
                reducer_port=DialecticReducer(),
                signer_port=signer,
                cassette_port=cassette,
            )
            res = runner.run_turn(
                RitualArcState(),
                DialecticDomainState(),
                actor_id="seat_6",
                target_actor=None,
                context={"prompt": "Map hxaro onto microgrid resilience"},
            )
            self.assertTrue(res.verdict.admitted)
            self.assertEqual(len(res.domain_state.surviving_glyph_digests), 1)
            records = cassette.read_all()
            self.assertEqual(len(records), 1)
            self.assertTrue(records[0]["signature_verified"])


if __name__ == "__main__":
    unittest.main()
