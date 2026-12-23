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
    @staticmethod
    def _watershed_config() -> SubstrateConfig:
        return SubstrateConfig(
            stock_id="watershed",
            carrying_capacity_k=1000.0,
            growth_rate_r=0.22,
            tipping_point_frac=0.15,
            cbf_floor_frac=0.22,
            taboo_lock_frac=0.38,
            taboo_release_frac=0.62,
        )

    def test_substrate_hysteresis_taboo_prevents_extinction(self) -> None:
        cfg = self._watershed_config()
        # Unregulated extraction (no DT-CBF floor, no taboo) collapses past tipping.
        s_unreg = SubstrateState("watershed", level=450.0)
        for _ in range(10):
            s_unreg = step_substrate(
                s_unreg,
                cfg,
                proposed_extraction=150.0,
                shock_multiplier=0.25,
                enforce_taboo=False,
                enforce_barrier=False,
            ).next_state
        self.assertTrue(s_unreg.extinct)

        # Hysteresis fallow lock: crossing below 0.38 K locks extraction and releases at >= 0.62 K.
        s_reg = SubstrateState("watershed", level=360.0)
        res_lock = step_substrate(
            s_reg, cfg, proposed_extraction=200.0, shock_multiplier=0.25, enforce_taboo=True
        )
        self.assertTrue(res_lock.next_state.taboo_active)
        self.assertFalse(res_lock.next_state.extinct)
        self.assertGreater(res_lock.admitted_extraction, 0.0)

        cur = res_lock.next_state
        unlocked_at_level = None
        extracted_after_unlock = False
        for _ in range(25):
            r = step_substrate(cur, cfg, proposed_extraction=200.0, shock_multiplier=1.0, enforce_taboo=True)
            if cur.taboo_active:
                self.assertEqual(r.admitted_extraction, 0.0)
                if not r.next_state.taboo_active:
                    unlocked_at_level = r.next_state.level
            elif unlocked_at_level is not None:
                extracted_after_unlock = extracted_after_unlock or r.admitted_extraction > 0.0
            cur = r.next_state
            self.assertFalse(cur.extinct)
        self.assertIsNotNone(unlocked_at_level)
        assert unlocked_at_level is not None
        self.assertGreaterEqual(unlocked_at_level, 620.0)
        self.assertTrue(extracted_after_unlock)
        self.assertGreater(cur.level, 300.0)

    def test_severe_drought_attrition_locks_taboo_until_release(self) -> None:
        cfg = self._watershed_config()
        state = SubstrateState("watershed", level=750.0)  # 0.75 K
        min_level = state.level
        locked = False
        pre_lock_admitted: list[float] = []
        for _ in range(12):
            res = step_substrate(
                state,
                cfg,
                proposed_extraction=200.0,
                shock_multiplier=0.25,
                enforce_taboo=True,
                enforce_barrier=True,
                attrition_loss=12.0,
            )
            if state.taboo_active:
                self.assertEqual(res.admitted_extraction, 0.0)
            elif not res.next_state.taboo_active:
                pre_lock_admitted.append(res.admitted_extraction)
            if res.next_state.taboo_active and not state.taboo_active:
                locked = True
                self.assertLess(res.next_state.ratio(cfg), 0.38)
            state = res.next_state
            min_level = min(min_level, state.level)
            self.assertFalse(state.extinct)
            self.assertGreater(state.level, 150.0)

        # Crossed below 0.38 K, locked extraction to 0.0, never hit 0.15 K
        self.assertTrue(locked)
        self.assertTrue(state.taboo_active)
        self.assertLess(state.ratio(cfg), 0.38)
        self.assertGreater(min_level, 0.15 * cfg.carrying_capacity_k)
        # Before the lock, admitted extraction was DT-CBF clamped below the 200.0 request
        self.assertEqual(len(pre_lock_admitted), 3)
        for admitted in pre_lock_admitted:
            self.assertGreater(admitted, 0.0)
            self.assertLess(admitted, 200.0)

        # Fallow recovery: extraction stays 0.0 while taboo; unlocks only once >= 0.62 K
        unlocked_at_level = None
        for _ in range(30):
            res = step_substrate(
                state,
                cfg,
                proposed_extraction=0.0,
                shock_multiplier=1.0,
                enforce_taboo=True,
                attrition_loss=0.0,
            )
            if state.taboo_active:
                self.assertEqual(res.admitted_extraction, 0.0)
                if not res.next_state.taboo_active:
                    unlocked_at_level = res.next_state.level
            state = res.next_state
            self.assertFalse(state.extinct)
        self.assertIsNotNone(unlocked_at_level)
        assert unlocked_at_level is not None
        self.assertGreaterEqual(unlocked_at_level, 620.0)
        self.assertFalse(state.taboo_active)

        # Once released, extraction is admitted again and the stock stays out of taboo
        regrowth = step_substrate(
            state, cfg, proposed_extraction=200.0, shock_multiplier=1.0, attrition_loss=0.0
        )
        self.assertGreater(regrowth.admitted_extraction, 0.0)
        self.assertFalse(regrowth.next_state.taboo_active)

    def test_barrier_only_and_unregulated_collapse_under_mega_drought_attrition(self) -> None:
        cfg = self._watershed_config()
        # DT-CBF barrier alone (no hysteresis taboo) still collapses under 30-epoch mega-drought.
        barrier_only = SubstrateState("watershed", level=750.0)
        for _ in range(30):
            barrier_only = step_substrate(
                barrier_only,
                cfg,
                proposed_extraction=200.0,
                shock_multiplier=0.10,
                enforce_taboo=False,
                enforce_barrier=True,
                attrition_loss=12.0,
            ).next_state
            self.assertFalse(barrier_only.taboo_active)
            if barrier_only.extinct:
                break
        self.assertTrue(barrier_only.extinct)

        # Neither barrier nor taboo: collapses even faster.
        unregulated = SubstrateState("watershed", level=750.0)
        for _ in range(12):
            unregulated = step_substrate(
                unregulated,
                cfg,
                proposed_extraction=200.0,
                shock_multiplier=0.25,
                enforce_taboo=False,
                enforce_barrier=False,
                attrition_loss=12.0,
            ).next_state
            if unregulated.extinct:
                break
        self.assertTrue(unregulated.extinct)

    def test_config_rejects_unordered_stock_fractions(self) -> None:
        with self.assertRaises(ValueError):
            SubstrateConfig(
                stock_id="watershed",
                tipping_point_frac=0.15,
                cbf_floor_frac=0.40,
                taboo_lock_frac=0.38,
                taboo_release_frac=0.62,
            )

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
