import unittest
from dataclasses import dataclass
from typing import Any, Mapping

from glyphlang import (
    ActorRole,
    EventId,
    LatentLoopTelemetry,
    RecurrentSteeringSchedule,
    canonical_sha256,
)
from shamanic_engine import (
    MICRO_UNIT,
    ActorSpec,
    BalanceEnvelope,
    DeterministicTestSigner,
    FlowLedger,
    GateVerdict,
    HarnessRunner,
    RitualArcState,
    Roster,
    ShamanicRitualEngine,
    circle7_preset,
    merge_states,
    seal_and_erode_epoch,
)


@dataclass(frozen=True, slots=True)
class _CellWorld:
    accepted_count: int = 0
    last_actor: str = ""


class _CellReducer:
    def apply(self, domain_state: _CellWorld, *, envelope, cue, verdict, glyph):
        if not verdict.admitted:
            return domain_state, canonical_sha256({"accepted": domain_state.accepted_count})
        nxt = _CellWorld(
            accepted_count=domain_state.accepted_count + 1,
            last_actor=envelope.actor_id,
        )
        return nxt, canonical_sha256({"accepted": nxt.accepted_count, "last": nxt.last_actor})


class _StubProposalPort:
    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self._payloads = list(payloads)

    def propose(
        self,
        *,
        actor_id: str,
        context: Mapping[str, Any],
        schedule: RecurrentSteeringSchedule,
    ) -> tuple[Mapping[str, Any], LatentLoopTelemetry | None]:
        payload = self._payloads.pop(0)
        tele = LatentLoopTelemetry((0.30, 0.14, 0.06), 3.5, 640)
        return payload, tele


class _StubGatePort:
    def evaluate(self, *, envelope: Any, glyph: Any) -> GateVerdict:
        return GateVerdict(admitted=True, reason="stub_ok", score=1.0)


class _MemoryCassette:
    def __init__(self) -> None:
        self.records: list[Mapping[str, Any]] = []

    def record(self, record: Mapping[str, Any]) -> None:
        self.records.append(record)


class TestTier2HardenedCore(unittest.TestCase):
    def test_circle7_preset_and_dynamic_12_actor_cell(self) -> None:
        c7 = circle7_preset()
        self.assertEqual(len(c7.peer_ids()), 5)
        self.assertEqual(c7.trickster_ids(), ("seat_6",))

        specs = [ActorSpec(f"member_{i:02d}", ActorRole.PEER) for i in range(12)]
        specs.append(ActorSpec("commons_substrate", ActorRole.SUBSTRATE))
        specs.append(ActorSpec("trickster_0", ActorRole.TRICKSTER))
        cell = Roster.from_specs(specs)
        self.assertEqual(len(cell.peer_ids()), 12)

    def test_exact_integer_flow_ledger_conservation_and_demurrage(self) -> None:
        ledger = FlowLedger(
            conserved=True,
            default_envelope=BalanceEnvelope(-10 * MICRO_UNIT, 10 * MICRO_UNIT, gamma=0.5),
        )
        r1 = ledger.apply_transfer(
            src_actor="alice",
            dst_actor="bob",
            amount_micro=4 * MICRO_UNIT,
            event_id=EventId(1, "alice", "tx1"),
        )
        self.assertTrue(r1.admitted)
        self.assertEqual(r1.ledger.total_supply_micro(), 0)

        r2 = r1.ledger.apply_transfer(
            src_actor="alice",
            dst_actor="bob",
            amount_micro=20 * MICRO_UNIT,
            event_id=EventId(2, "alice", "tx2"),
        )
        self.assertFalse(r2.admitted)
        self.assertGreater(r2.executed_micro, 0)
        self.assertEqual(r2.ledger.total_supply_micro(), 0)
        self.assertGreaterEqual(r2.ledger.balances()["alice"], -10 * MICRO_UNIT)

        decayed = r2.ledger.apply_unmaking_decay(
            demurrage_bps=500, event_id=EventId(3, "__unmaking__", "dec1")
        )
        self.assertEqual(decayed.total_supply_micro(), 0)
        self.assertLess(decayed.balances()["bob"], r2.ledger.balances()["bob"])

    def test_crdt_merge_states_associative_commutative_idempotent(self) -> None:
        engine = ShamanicRitualEngine()
        roster = Roster.from_specs(
            (
                ActorSpec("alice", ActorRole.PEER),
                ActorSpec("bob", ActorRole.PEER),
                ActorSpec("carol", ActorRole.PEER),
                ActorSpec("trickster", ActorRole.TRICKSTER),
            )
        )
        base = RitualArcState(roster=roster)

        sa, _ = engine.step(base, dt=1.0, actor_id="alice", target_actor="bob")
        sa = RitualArcState(
            **{
                **{k: getattr(sa, k) for k in sa.__slots__},
                "ledger": sa.ledger.apply_transfer(
                    src_actor="alice",
                    dst_actor="bob",
                    amount_micro=2 * MICRO_UNIT,
                    event_id=EventId(1, "alice", "t_ab"),
                ).ledger,
            }
        )

        sb, _ = engine.step(base, dt=1.0, actor_id="bob", target_actor="carol")
        sb = RitualArcState(
            **{
                **{k: getattr(sb, k) for k in sb.__slots__},
                "ledger": sb.ledger.apply_transfer(
                    src_actor="bob",
                    dst_actor="carol",
                    amount_micro=3 * MICRO_UNIT,
                    event_id=EventId(1, "bob", "t_bc"),
                ).ledger,
            }
        )

        sc, _ = engine.step(base, dt=1.0, actor_id="carol", target_actor="alice")
        sc = RitualArcState(
            **{
                **{k: getattr(sc, k) for k in sc.__slots__},
                "ledger": sc.ledger.apply_transfer(
                    src_actor="carol",
                    dst_actor="alice",
                    amount_micro=1 * MICRO_UNIT,
                    event_id=EventId(2, "carol", "t_ca"),
                ).ledger,
            }
        )

        self.assertEqual(merge_states(sa, sa).digest(), sa.digest())
        self.assertEqual(merge_states(sa, sb).digest(), merge_states(sb, sa).digest())

        left = merge_states(merge_states(sa, sb), sc)
        right = merge_states(sa, merge_states(sb, sc))
        self.assertEqual(left.digest(), right.digest())
        self.assertEqual(left.ledger.total_supply_micro(), 0)
        self.assertEqual(left.ledger.balances()["bob"], -1 * MICRO_UNIT)

    def test_generic_harness_runner_with_signer_and_domain_reducer(self) -> None:
        valid = {
            "source_domain": "mycorrhizal_network",
            "target_domain": "microgrid_dispatch",
            "shared_invariant": "Surplus equalizes across healthy nodes while gating stressed nodes.",
            "variable_map": [["carbon_surplus", "high_soc"], ["shaded_seedling", "soc_floor"]],
            "falsifier": "Verify whether gating wear-leveling prevents deep discharge over 20 faults.",
        }
        invalid = {"source_domain": "same", "target_domain": "same", "falsifier": "short"}

        signer = DeterministicTestSigner(
            bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
        )
        cassette = _MemoryCassette()
        runner: HarnessRunner[_CellWorld] = HarnessRunner(
            engine=ShamanicRitualEngine(),
            proposal_port=_StubProposalPort([valid, invalid]),
            gate_port=_StubGatePort(),
            reducer_port=_CellReducer(),
            signer_port=signer,
            cassette_port=cassette,
        )

        r1 = runner.run_turn(
            RitualArcState(),
            _CellWorld(),
            actor_id="seat_6",
            target_actor=None,
            context={},
        )
        self.assertTrue(r1.verdict.admitted)
        self.assertEqual(r1.domain_state.accepted_count, 1)
        self.assertIsNotNone(r1.signed_envelope)
        assert r1.signed_envelope is not None
        self.assertTrue(r1.signed_envelope.verify_signature())

        r2 = runner.run_turn(
            r1.state,
            r1.domain_state,
            actor_id="seat_6",
            target_actor=None,
            context={},
        )
        self.assertFalse(r2.verdict.admitted)
        self.assertEqual(r2.domain_state.accepted_count, 1)
        self.assertEqual(len(cassette.records), 2)

        epoch_rec = seal_and_erode_epoch(
            epoch=1,
            lamport_clock=r2.state.lamport_clock + 1,
            prev_tablet_digest="0" * 64,
            surviving_glyph_digests=(r1.glyph.digest(),) if r1.glyph else (),
            invariant_summary="epoch-1-verified",
            mean_kula_ratio=r2.cue.kula_assessment.ratio,
            mean_ftle=r2.state.ftle,
            trust_graph=r2.state.trust,
            ledger=r2.state.ledger,
            domain_state_digest=r2.domain_state_digest,
            causal_frontier=r2.state.causal_frontier,
            demurrage_bps=250,
        )
        self.assertEqual(epoch_rec.tablet.domain_state_digest, r2.domain_state_digest)


if __name__ == "__main__":
    unittest.main()
