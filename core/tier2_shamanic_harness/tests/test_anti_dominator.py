import unittest

from glyphlang import EventId
from shamanic_engine import (
    MICRO_UNIT,
    BalanceEnvelope,
    BrokerCentralityReport,
    FlowLedger,
    TrustGraph,
    detect_broker_monopoly,
    evaluate_prestige_scores,
    rotate_leadership_at_renewal,
)


def _ledger(balances: dict[str, int]) -> FlowLedger:
    ledger = FlowLedger(
        conserved=False,
        default_envelope=BalanceEnvelope(0, 500 * MICRO_UNIT, gamma=0.5),
    )
    for index, (aid, units) in enumerate(sorted(balances.items()), start=1):
        ledger = ledger.apply_pool_delta(
            actor_id=aid,
            delta_micro=units * MICRO_UNIT,
            event_id=EventId(index, "__seed__", f"seed_{aid}"),
        ).ledger
    return ledger


def _star_trust(peers: tuple[str, ...], hub: str) -> TrustGraph:
    trust = TrustGraph.empty()
    lamport = 0
    for other in peers:
        if other == hub:
            continue
        for src, dst in ((other, hub), (hub, other)):
            lamport += 1
            trust = trust.record_exchange(
                src, dst, 1.0, event_id=EventId(lamport, src, f"star_{src}_{dst}")
            )
    return trust


class TestLeadershipRotation(unittest.TestCase):
    def test_rotation_demotes_high_prestige_coordinator(self) -> None:
        peers = ("alice", "bob", "carol", "dave")
        ledger = _ledger({"alice": 60, "bob": 30, "carol": 20, "dave": 10})
        trust = TrustGraph.empty()
        for index, (src, dst) in enumerate(
            (("alice", "bob"), ("alice", "carol"), ("alice", "dave")), start=1
        ):
            trust = trust.record_exchange(
                src, dst, 3.0, event_id=EventId(100 + index, src, f"aid_{dst}")
            )
        scores = evaluate_prestige_scores(trust=trust, ledger=ledger, peer_ids=peers)
        self.assertEqual(max(peers, key=lambda aid: scores[aid]), "alice")

        rotation = rotate_leadership_at_renewal(
            trust=trust,
            ledger=ledger,
            peer_ids=peers,
            renewal_index=1,
        )
        self.assertEqual(rotation.renewal_index, 1)
        self.assertEqual(rotation.previous_coordinator, "alice")
        self.assertNotEqual(rotation.next_coordinator, "alice")
        self.assertTrue(rotation.rotated)
        self.assertEqual(rotation.reason, "seasonal_non_heritable_rotation")
        after = dict(rotation.standing_after)
        before = dict(rotation.standing_before)
        ordered = sorted(before.values())
        median = ordered[len(ordered) // 2]
        self.assertEqual(after["alice"], round(min(before["alice"], median), 6))
        self.assertLessEqual(after["alice"], before["alice"])
        for peer in ("bob", "carol", "dave"):
            self.assertEqual(after[peer], before[peer])
        self.assertEqual(
            [aid for aid, _score in rotation.standing_after], sorted(peers)
        )

    def test_rotation_validation_and_non_heredity(self) -> None:
        peers = ("alice", "bob")
        ledger = _ledger({"alice": 20, "bob": 10})
        trust = TrustGraph.empty()
        with self.assertRaises(ValueError):
            rotate_leadership_at_renewal(
                trust=trust, ledger=ledger, peer_ids=peers, renewal_index=0
            )
        with self.assertRaises(ValueError):
            rotate_leadership_at_renewal(
                trust=trust, ledger=ledger, peer_ids=(), renewal_index=1
            )
        first = rotate_leadership_at_renewal(
            trust=trust, ledger=ledger, peer_ids=peers, renewal_index=1
        )
        second = rotate_leadership_at_renewal(
            trust=trust, ledger=ledger, peer_ids=peers, renewal_index=2
        )
        self.assertTrue(first.rotated)
        self.assertTrue(second.rotated)
        self.assertNotEqual(first.next_coordinator, first.previous_coordinator)
        self.assertEqual(first.rotated, second.rotated)
        single = rotate_leadership_at_renewal(
            trust=trust, ledger=ledger, peer_ids=("alice",), renewal_index=3
        )
        self.assertFalse(single.rotated)
        self.assertEqual(single.next_coordinator, "alice")


class TestBrokerCentrality(unittest.TestCase):
    def test_star_hub_is_flagged_as_monopoly(self) -> None:
        peers = ("hub", "a", "b", "c", "d")
        trust = _star_trust(peers, "hub")
        report = detect_broker_monopoly(trust, peers)
        self.assertIsInstance(report, BrokerCentralityReport)
        self.assertTrue(report.flagged)
        self.assertEqual(report.broker, "hub")
        self.assertEqual(report.betweenness_share, 1.0)
        self.assertEqual(report.monopolized_pairs, 12)
        self.assertEqual(report.score("hub"), 1.0)
        self.assertEqual(report.score("a"), 0.0)
        self.assertEqual(report.score("nobody"), 0.0)
        self.assertEqual([aid for aid, _share in report.scores], sorted(peers))
        self.assertEqual(report, detect_broker_monopoly(trust, peers))

    def test_triangle_and_mesh_are_not_flagged(self) -> None:
        ring_peers = ("a", "b", "c")
        ring = TrustGraph.empty()
        for index, (src, dst) in enumerate(
            (("a", "b"), ("b", "c"), ("c", "a")), start=1
        ):
            ring = ring.record_exchange(
                src, dst, 1.0, event_id=EventId(index, src, f"ring_{src}_{dst}")
            )
        ring_report = detect_broker_monopoly(ring, ring_peers)
        self.assertFalse(ring_report.flagged)
        self.assertIsNone(ring_report.broker)
        self.assertLess(ring_report.monopolized_pairs, 2)

        mesh = TrustGraph.empty()
        lamport = 0
        for src in ring_peers:
            for dst in ring_peers:
                if src == dst:
                    continue
                lamport += 1
                mesh = mesh.record_exchange(
                    src, dst, 1.0, event_id=EventId(lamport, src, f"mesh_{src}_{dst}")
                )
        mesh_report = detect_broker_monopoly(mesh, ring_peers)
        self.assertFalse(mesh_report.flagged)
        self.assertIsNone(mesh_report.broker)
        self.assertEqual(mesh_report.betweenness_share, 0.0)

    def test_small_or_empty_graphs_are_never_flagged(self) -> None:
        empty = detect_broker_monopoly(TrustGraph.empty(), ("a", "b", "c"))
        self.assertFalse(empty.flagged)
        self.assertIsNone(empty.broker)
        self.assertEqual(empty.betweenness_share, 0.0)
        self.assertEqual(empty.monopolized_pairs, 0)
        two = _star_trust(("a", "b"), "a")
        two_report = detect_broker_monopoly(two, ("a", "b"))
        self.assertFalse(two_report.flagged)
        self.assertIsNone(two_report.broker)
        self.assertFalse(detect_broker_monopoly(TrustGraph.empty(), ()).flagged)


if __name__ == "__main__":
    unittest.main()
