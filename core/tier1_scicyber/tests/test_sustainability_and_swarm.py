import unittest

from glyphlang import ActorReasoningProfile, LatentLoopTelemetry
from scicyber import (
    SubstrateConfig,
    SubstrateState,
    compute_swarm_schedules,
    kuramoto_order_parameter,
    step_signed_kuramoto,
    step_substrate,
)


class TestSubstrateAndSwarmSteering(unittest.TestCase):
    def test_substrate_hysteresis_taboo_prevents_extinction(self) -> None:
        cfg = SubstrateConfig(
            stock_id="watershed",
            carrying_capacity_k=1000.0,
            growth_rate_r=0.22,
            tipping_point_frac=0.15,
            taboo_lock_frac=0.38,
            taboo_release_frac=0.62,
        )
        s_unreg = SubstrateState("watershed", level=450.0)
        for _ in range(10):
            s_unreg = step_substrate(
                s_unreg, cfg, proposed_extraction=150.0, shock_multiplier=0.25, enforce_taboo=False
            ).next_state
        self.assertTrue(s_unreg.extinct)

        s_reg = SubstrateState("watershed", level=360.0)
        res_lock = step_substrate(
            s_reg, cfg, proposed_extraction=200.0, shock_multiplier=0.25, enforce_taboo=True
        )
        self.assertTrue(res_lock.next_state.taboo_active)
        self.assertFalse(res_lock.next_state.extinct)

        cur = res_lock.next_state
        unlocked_at_level = None
        for _ in range(25):
            r = step_substrate(cur, cfg, proposed_extraction=200.0, shock_multiplier=1.0, enforce_taboo=True)
            if cur.taboo_active:
                self.assertEqual(r.admitted_extraction, 0.0)
                if not r.next_state.taboo_active:
                    unlocked_at_level = r.next_state.level
            cur = r.next_state
        self.assertIsNotNone(unlocked_at_level)
        assert unlocked_at_level is not None
        self.assertGreaterEqual(unlocked_at_level, 620.0)
        self.assertFalse(cur.extinct)
        self.assertGreater(cur.level, 380.0)

    def test_conformist_contrarian_kuramoto_and_multi_axis_schedules(self) -> None:
        actors = ("weaver", "executor", "trickster", "auditor")
        profiles = {
            "weaver": ActorReasoningProfile("weaver", (("holistic", 1.0),), 2.0, 1.0, 0.4, 0.2, 2, 4, 8, 20),
            "executor": ActorReasoningProfile("executor", (("concise", 1.0),), 1.5, 1.0, 0.25, 0.1, 1, 2, 8, 20),
            "trickster": ActorReasoningProfile("trickster", (("analogical_iso", 0.7), ("anti_sycophancy", 0.3)), -2.5, 1.2, 0.6, 0.35, 4, 4, 8, 20),
            "auditor": ActorReasoningProfile("auditor", (("adversarial", 1.0),), -2.0, 0.8, 0.5, 0.25, 4, 4, 8, 20),
        }
        phases = (0.0, 0.05, 0.10, 0.15)
        r0 = kuramoto_order_parameter(phases)
        self.assertGreater(r0, 0.95)

        order_r, scheds = compute_swarm_schedules(
            ordered_actors=actors,
            profiles=profiles,
            phases=phases,
            ftle=0.35,
            kula_ratio=0.20,
            parse_failure_rate=0.0,
        )
        self.assertGreater(order_r, 0.95)
        sched_map = dict(scheds)
        self.assertGreater(sched_map["trickster"].loop_alphas[0], 0.6)
        for aid in actors:
            self.assertEqual(sched_map[aid].loop_alphas[2:], (0.0, 0.0))

        unstable_tele = {"auditor": LatentLoopTelemetry((0.10, 0.18, 0.30), 4.0, 1024)}
        _, scheds2 = compute_swarm_schedules(
            ordered_actors=actors,
            profiles=profiles,
            phases=phases,
            ftle=0.52,
            kula_ratio=0.60,
            parse_failure_rate=0.0,
            telemetry_by_actor=unstable_tele,
        )
        s2 = dict(scheds2)
        self.assertLessEqual(s2["auditor"].loop_alphas[0], 0.15)
        self.assertEqual(s2["auditor"].loop_alphas[1], 0.0)
        self.assertGreater(s2["trickster"].loop_alphas[0], 0.4)

        cur_phases = phases
        for _ in range(15):
            cur_phases = step_signed_kuramoto(
                cur_phases,
                [profiles[a].natural_freq for a in actors],
                [profiles[a].coupling_k for a in actors],
                dt=0.2,
            )
        self.assertLess(kuramoto_order_parameter(cur_phases), r0 - 0.1)


if __name__ == "__main__":
    unittest.main()
