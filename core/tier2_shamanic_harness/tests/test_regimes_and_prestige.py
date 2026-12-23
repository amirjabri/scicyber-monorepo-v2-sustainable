import unittest

from glyphlang import EventId
from shamanic_engine import (
    MICRO_UNIT,
    BalanceEnvelope,
    FlowLedger,
    GovernanceRegime,
    TrustGraph,
    apply_hxaro_aid_transfer,
    evaluate_prestige_scores,
    select_governance_regime,
)


class TestRegimesAndPrestige(unittest.TestCase):
    def test_seasonal_regime_switching(self) -> None:
        r_abund = select_governance_regime(
            min_substrate_ratio=0.80,
            any_taboo_active=False,
            kula_flagged=False,
            ftle=0.52,
            epoch_turn=3,
            epoch_max_turns=12,
        )
        self.assertEqual(r_abund.regime, GovernanceRegime.ABUNDANCE_EXPLORE)
        self.assertTrue(r_abund.allow_extraction)

        r_scarcity = select_governance_regime(
            min_substrate_ratio=0.35,
            any_taboo_active=True,
            kula_flagged=False,
            ftle=0.52,
            epoch_turn=4,
            epoch_max_turns=12,
        )
        self.assertEqual(r_scarcity.regime, GovernanceRegime.SCARCITY_POOLING)
        self.assertFalse(r_scarcity.allow_extraction)
        self.assertTrue(r_scarcity.hxaro_aid_required)

        r_unmake = select_governance_regime(
            min_substrate_ratio=0.85,
            any_taboo_active=False,
            kula_flagged=False,
            ftle=0.52,
            epoch_turn=12,
            epoch_max_turns=12,
        )
        self.assertEqual(r_unmake.regime, GovernanceRegime.UNMAKING_RENEWAL)
        self.assertFalse(r_unmake.allow_extraction)

    def test_prestige_rewards_hxaro_circulation_and_damps_hoarders(self) -> None:
        peers = ("alice", "bob", "carol", "hoarder")
        ledger = FlowLedger(
            conserved=False,
            default_envelope=BalanceEnvelope(0, 500 * MICRO_UNIT, gamma=0.5),
        )
        for idx, (aid, amt) in enumerate(
            [("alice", 40), ("bob", 30), ("carol", 5), ("hoarder", 180)], start=1
        ):
            ledger = ledger.apply_pool_delta(
                actor_id=aid,
                delta_micro=amt * MICRO_UNIT,
                event_id=EventId(idx, "__seed__", f"seed_{aid}"),
            ).ledger

        trust = TrustGraph.empty()
        out = apply_hxaro_aid_transfer(
            ledger=ledger,
            trust=trust,
            peer_ids=peers,
            donor_id="alice",
            recipient_id="carol",
            amount_micro=10 * MICRO_UNIT,
            event_id=EventId(10, "alice", "aid_ac"),
        )
        self.assertGreater(out.prestige_minted, 0.0)
        scores = evaluate_prestige_scores(trust=out.trust_graph, ledger=out.ledger_result.ledger, peer_ids=peers)
        self.assertGreater(scores["alice"], scores["hoarder"])
        self.assertEqual(scores["hoarder"], 0.0)


if __name__ == "__main__":
    unittest.main()
