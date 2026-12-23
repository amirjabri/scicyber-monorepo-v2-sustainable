import math
import unittest

from glyphlang.loop_contracts import LatentLoopTelemetry
from scicyber import (
    ConstraintSpec,
    benettin_ftle,
    compute_ouro_schedule,
    evaluate_kula_circulation,
    kula_circulation_ratio,
    kuramoto_order_parameter,
    loop_contraction_log_ratio,
    project_dt_cbf,
    project_dt_cbf_vector,
    step_kuramoto,
    step_rk4_sphere,
)


class TestTier1Scicyber(unittest.TestCase):
    def test_dt_cbf_scalar_and_vector_coupled_conservation(self) -> None:
        res = project_dt_cbf(
            state=0.40,
            proposed_action=-0.30,
            lower_bound=0.35,
            upper_bound=1.00,
            gamma=0.5,
        )
        self.assertFalse(res.admitted)
        self.assertGreaterEqual(0.40 + res.safe_action, 0.375 - 1e-9)

        vec_res = project_dt_cbf_vector(
            [
                ConstraintSpec("donor", state=0.40, proposed_action=-0.30, lower_bound=0.35, upper_bound=1.0, gamma=0.5),
                ConstraintSpec("recipient", state=0.50, proposed_action=0.30, lower_bound=0.0, upper_bound=1.0, gamma=0.5),
            ],
            coupled_scale=True,
        )
        self.assertFalse(vec_res.admitted)
        action_map = dict(vec_res.safe_actions)
        self.assertAlmostEqual(action_map["donor"] + action_map["recipient"], 0.0, places=9)

    def test_hecde_rk4_sphere_and_benettin_ftle(self) -> None:
        def attract_e0(x: tuple[float, ...]) -> tuple[float, ...]:
            return (1.0 - x[0], -x[1], -x[2], -x[3])

        x = (0.5, 0.5, 0.5, 0.5)
        for _ in range(20):
            x = step_rk4_sphere(x, attract_e0, dt=0.05)
        self.assertAlmostEqual(math.sqrt(sum(v * v for v in x)), 1.0, places=10)
        ftle = benettin_ftle((0.5, 0.5, 0.5, 0.5), attract_e0, dt=0.05, steps=30)
        self.assertLess(ftle, 0.0)

    def test_kuramoto_synchronization(self) -> None:
        phases = (0.0, 0.8, 1.6, 2.4)
        freqs = (1.0, 1.0, 1.0, 1.0)
        r0 = kuramoto_order_parameter(phases)
        for _ in range(40):
            phases = step_kuramoto(phases, freqs, coupling_k=2.5, dt=0.05)
        r1 = kuramoto_order_parameter(phases)
        self.assertGreater(r1, r0)

    def test_kula_pure_3cycle_vs_pure_2cycle(self) -> None:
        ring3 = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
        dyad = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        self.assertGreater(kula_circulation_ratio(ring3), 0.999)
        self.assertLess(kula_circulation_ratio(dyad), 1e-6)

        six_edge_dyads = [
            [0, 1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 1, 0],
        ]
        self.assertTrue(evaluate_kula_circulation(six_edge_dyads).clique_flagged)

    def test_ouro_schedule_invariants(self) -> None:
        sched, unmake = compute_ouro_schedule(
            ftle=0.30, kula_ratio=0.10, parse_failure_rate=0.0, last_telemetry=None
        )
        self.assertFalse(unmake)
        self.assertEqual(sched.min_loops, 4)
        self.assertEqual(sched.loop_alphas[2:], (0.0, 0.0))

        unstable = LatentLoopTelemetry((0.10, 0.15, 0.25), 4.0, 3200)
        self.assertGreater(loop_contraction_log_ratio(unstable.mean_loop_deltas), 0.0)
        sched2, unmake2 = compute_ouro_schedule(
            ftle=0.50, kula_ratio=0.50, parse_failure_rate=0.0, last_telemetry=unstable
        )
        self.assertTrue(unmake2)
        self.assertEqual(sched2.loop_alphas, (0.15, 0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
