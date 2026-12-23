import unittest

from glyphlang import EventId
from shamanic_engine import (
    MICRO_UNIT,
    BalanceEnvelope,
    FlowLedger,
    OrchestrationPolicy,
    ShamanicOrchestrator,
    TrustGraph,
)


def _seeded_ledger(seed: list[tuple[str, int]]) -> FlowLedger:
    ledger = FlowLedger(
        conserved=False,
        default_envelope=BalanceEnvelope(0, 500 * MICRO_UNIT, gamma=0.5),
    )
    for idx, (aid, units) in enumerate(seed, start=1):
        ledger = ledger.apply_pool_delta(
            actor_id=aid,
            delta_micro=units * MICRO_UNIT,
            event_id=EventId(idx, "__seed__", f"seed_{aid}"),
        ).ledger
    return ledger


class TestShamanicOrchestrator(unittest.TestCase):
    def test_bounded_claims_clip_greedy_overclaims(self) -> None:
        orch = ShamanicOrchestrator()
        claims = {"coop_1": 7.0, "hoarder_1": 18.0}
        plan = orch.plan_extraction(claims=claims, throttle=1.0)
        admitted = dict(plan.admitted_claims)
        self.assertEqual(admitted["coop_1"], 7.0)
        self.assertEqual(admitted["hoarder_1"], 7.0)
        self.assertEqual(plan.admitted_units, 14.0)
        self.assertEqual(plan.clipped_units, 11.0)
        self.assertAlmostEqual(plan.watershed_request, 14.0 * 0.55, places=9)
        self.assertAlmostEqual(plan.forest_request, 14.0 * 0.45, places=9)

        throttled = orch.plan_extraction(claims=claims, throttle=0.45)
        self.assertAlmostEqual(dict(throttled.admitted_claims)["hoarder_1"], 7.0 * 0.45, places=9)

        halted = orch.plan_extraction(claims=claims, throttle=0.0)
        self.assertEqual(halted.admitted_units, 0.0)
        self.assertEqual(halted.watershed_request, 0.0)

    def test_equal_share_harvest_allocation_is_exact_integer(self) -> None:
        orch = ShamanicOrchestrator()
        ledger = _seeded_ledger([("alice", 10), ("bob", 10)])
        alloc = orch.allocate_harvest(
            ledger=ledger,
            lamport_clock=10,
            epoch=3,
            recipients=("bob", "alice"),
            harvest_total_units=30.0,
        )
        self.assertEqual(alloc.recipients, ("alice", "bob"))
        self.assertEqual(alloc.per_peer_micro, 15 * MICRO_UNIT)
        bals = alloc.ledger.balances()
        self.assertEqual(bals["alice"], 25 * MICRO_UNIT)
        self.assertEqual(bals["bob"], 25 * MICRO_UNIT)
        self.assertGreater(alloc.lamport_clock, 10)

        empty = orch.allocate_harvest(
            ledger=ledger,
            lamport_clock=10,
            epoch=4,
            recipients=("alice",),
            harvest_total_units=0.0,
        )
        self.assertEqual(empty.per_peer_micro, 0)
        self.assertEqual(empty.lamport_clock, 10)

    def test_hxaro_pooling_respects_willing_donors_and_mints_prestige(self) -> None:
        orch = ShamanicOrchestrator(OrchestrationPolicy())
        ledger = _seeded_ledger([("alice", 40), ("carol", 5), ("hoarder", 180)])
        trust = TrustGraph.empty()
        out = orch.run_hxaro_pooling(
            ledger=ledger,
            trust=trust,
            lamport_clock=5,
            epoch=1,
            active_peers=("alice", "carol", "hoarder"),
            willing_donors=("alice",),
        )
        self.assertGreaterEqual(out.transfers, 1)
        self.assertGreater(out.prestige_minted, 0.0)
        bals = out.ledger.balances()
        # unwilling donor (hoarder) is never forced to donate
        self.assertEqual(bals["hoarder"], 180 * MICRO_UNIT)
        self.assertGreater(bals["carol"], 5 * MICRO_UNIT)
        self.assertGreater(out.trust_graph.weight("alice", "carol"), 0.0)

        # default willing_donors=None lets every active peer be asked, richest first
        out_all = orch.run_hxaro_pooling(
            ledger=ledger,
            trust=trust,
            lamport_clock=5,
            epoch=1,
            active_peers=("alice", "carol", "hoarder"),
        )
        self.assertLess(out_all.ledger.balances()["hoarder"], 180 * MICRO_UNIT)

    def test_circulation_pressure_breaks_bilateral_clique(self) -> None:
        orch = ShamanicOrchestrator()
        trust = TrustGraph.empty().record_exchange(
            "a", "b", 5.0, event_id=EventId(1, "a", "ab")
        ).record_exchange("b", "a", 5.0, event_id=EventId(2, "b", "ba"))
        out = orch.apply_circulation_pressure(
            trust=trust,
            lamport_clock=2,
            epoch=1,
            peer_ids=("a", "b", "c"),
        )
        self.assertEqual(out.edges_recorded, 3)
        self.assertLess(out.kula_ratio_before, 0.05)
        self.assertGreater(out.kula_ratio_after, 0.5)
        self.assertGreater(out.trust_graph.weight("a", "b"), 0.0)

    def test_renewal_seals_tablet_applies_demurrage_and_compacts(self) -> None:
        orch = ShamanicOrchestrator()
        ledger = _seeded_ledger([("alice", 40), ("bob", 40)])
        trust = TrustGraph.empty().record_exchange(
            "alice", "bob", 2.0, event_id=EventId(1, "alice", "ab")
        )
        before = ledger.balances()

        out = orch.apply_renewal(
            trust=trust,
            ledger=ledger,
            lamport_clock=10,
            epoch=1,
            prev_tablet_digest="0" * 64,
            invariant_summary="renewal-test",
            mean_kula_ratio=0.5,
            mean_ftle=0.5,
            active_peers=("alice", "bob"),
            demurrage_bps=500,
        )
        after = out.ledger.balances()
        self.assertEqual(out.epoch_record.tablet.epoch, 1)
        self.assertEqual(after["alice"], (before["alice"] * 95) // 100)
        self.assertEqual(after["bob"], (before["bob"] * 95) // 100)
        # compaction re-materialises the exact post-decay balances with a fresh op-log
        self.assertEqual(after, out.epoch_record.decayed_ledger.balances())
        self.assertEqual(len(out.ledger.ops), 2)
        self.assertEqual(out.ledger.default_envelope, ledger.default_envelope)
        self.assertGreater(out.trust_graph.weight("alice", "bob"), 0.0)

        no_decay = orch.apply_renewal(
            trust=trust,
            ledger=ledger,
            lamport_clock=10,
            epoch=2,
            prev_tablet_digest="0" * 64,
            invariant_summary="renewal-test",
            mean_kula_ratio=0.5,
            mean_ftle=0.5,
            active_peers=("alice", "bob"),
            demurrage_bps=0,
        )
        self.assertEqual(no_decay.ledger.balances(), before)


if __name__ == "__main__":
    unittest.main()
