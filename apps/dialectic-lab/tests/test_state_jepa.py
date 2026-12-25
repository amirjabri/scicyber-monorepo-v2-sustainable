import tempfile
import unittest
from pathlib import Path

from dialectic_lab import AdvisoryStateJEPAScreen, DualRateWorker, RetryContext
from dialectic_lab.dual_rate import FALLBACK_PROPOSAL
from shamanic_engine import ConcernAccumulator, ConcernLevel, LatentGeometryAssessment

try:
    import torch
except ImportError:  # pragma: no cover - environment probe
    torch = None  # type: ignore[assignment]

HAS_TORCH = torch is not None


class _FakeLatentPort:
    """Deterministic pure-stdlib LatentGeometryPort stand-in for advisory tests."""

    def encode_and_score(self, state_vec, action_vec, next_state_vec=None):
        surprise = (
            abs(float(state_vec[0]) - float(next_state_vec[0]))
            if next_state_vec
            else 0.0
        )
        return LatentGeometryAssessment(
            surprise_score=surprise,
            directed_goal_cost=abs(float(state_vec[0]) - 1.0),
            manifold_x=0.0,
            manifold_y=0.0,
            is_anomalous=surprise > 0.5,
            model_digest="fake-digest",
        )

    def score_candidates(self, state_vec, candidate_actions):
        results = []
        for action in candidate_actions:
            cost = abs(float(state_vec[0]) + float(action[0]) - 1.0)
            results.append(
                LatentGeometryAssessment(
                    surprise_score=0.0,
                    directed_goal_cost=cost,
                    manifold_x=0.0,
                    manifold_y=0.0,
                    is_anomalous=False,
                    model_digest="fake-digest",
                )
            )
        return tuple(results)


class TestAdvisoryStateJEPAScreen(unittest.TestCase):
    def test_screen_ranks_candidates_and_updates_concern(self) -> None:
        screen = AdvisoryStateJEPAScreen(_FakeLatentPort(), top_k=2)
        concern = ConcernAccumulator()
        result = screen.screen_candidates(
            (0.4, 1.0), [(-0.4, 0.0), (0.0, 0.0), (0.6, 0.0)], concern
        )
        self.assertEqual(result.best_index, 2)
        self.assertEqual(len(result.ranked), 2)
        self.assertLessEqual(result.ranked[0][1], result.ranked[1][1])
        self.assertEqual(result.concern_level, result.concern.level)

    def test_assess_transition_folds_anomaly_and_surprise(self) -> None:
        screen = AdvisoryStateJEPAScreen(_FakeLatentPort())
        assessment, concern = screen.assess_transition(
            (0.1, 1.0), (0.0, 0.0), (0.9, 1.0), ConcernAccumulator()
        )
        self.assertTrue(assessment.is_anomalous)
        self.assertGreater(concern.value, 0.0)
        self.assertEqual(concern.level, ConcernLevel.NOMINAL)

    def test_worker_run_advisory_keeps_fast_gates(self) -> None:
        screen = AdvisoryStateJEPAScreen(_FakeLatentPort())
        worker = DualRateWorker(max_retries=1)
        seen: list[RetryContext] = []

        def slow(prompt: str, context: RetryContext):
            seen.append(context)
            if len(seen) == 1:
                return {"source_domain": "a", "target_domain": "b"}, None
            return dict(FALLBACK_PROPOSAL), None

        result, screen_result = worker.run_advisory(
            "prompt",
            screen=screen,
            state_vec=(0.4, 1.0),
            candidate_actions=[(-0.4, 0.0), (0.0, 0.0), (0.6, 0.0)],
            concern=ConcernAccumulator(),
            slow_propose=slow,
        )
        self.assertTrue(result.admitted)
        self.assertEqual(result.attempts, 2)
        self.assertEqual(len(result.counterexamples), 1)
        self.assertIsNotNone(screen_result.best_assessment)
        self.assertEqual(result.proposal, dict(FALLBACK_PROPOSAL))

    def test_screen_rejects_non_port_objects(self) -> None:
        with self.assertRaises(TypeError):
            AdvisoryStateJEPAScreen(object())


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestStateJEPAWithTorch(unittest.TestCase):
    def _tiny_model(self, qtype: str = "iqe"):
        from dialectic_lab.state_jepa import StateJEPA, StateJEPAConfig

        config = StateJEPAConfig(
            state_dim=4,
            action_dim=1,
            latent_dim=16,
            hidden_dim=32,
            encoder_blocks=1,
            predictor_blocks=1,
            quasimetric_type=qtype,
            quasimetric_hidden_dim=32,
            iqe_num_components=4,
            iqe_component_size=4,
            sigreg_num_slices=32,
            sigreg_num_knots=9,
        )
        return StateJEPA(config), config

    def test_sigreg_penalizes_collapse_and_quasimetric_axioms(self) -> None:
        from dialectic_lab.state_jepa import EppsPulleySIGReg

        torch.manual_seed(0)
        sigreg = EppsPulleySIGReg(num_slices=64, num_knots=9, t_max=3.0)
        gauss = torch.randn(128, 16)
        collapsed = torch.zeros(128, 16) + 0.01 * torch.randn(128, 16)
        self.assertGreater(float(sigreg(collapsed)), float(sigreg(gauss)) * 10.0)

        for qtype in ("iqe", "mrn"):
            model, _config = self._tiny_model(qtype)
            u = torch.randn(64, 16)
            v = torch.randn(64, 16)
            w = torch.randn(64, 16)
            self.assertLess(float(model.temporal_distance(u, u).abs().max()), 1e-6)
            self.assertGreaterEqual(float(model.temporal_distance(u, v).min()), 0.0)
            tri = float(
                (
                    model.temporal_distance(u, w)
                    - model.temporal_distance(u, v)
                    - model.temporal_distance(v, w)
                ).max()
            )
            self.assertLessEqual(tri, 1e-5)

    def test_loss_forward_and_adapter_round_trip(self) -> None:
        from dialectic_lab.state_jepa import StateJEPAGeometryAdapter, StateJEPALoss

        torch.manual_seed(0)
        model, config = self._tiny_model()
        criterion = StateJEPALoss(config, rollout_horizon=3)
        states = torch.rand(4, 6, 4)
        actions = torch.rand(4, 5, 1)
        out = criterion(model, states, actions, normalize=False)
        self.assertTrue(torch.isfinite(out.total).all())
        self.assertGreaterEqual(float(out.latent_std_mean), 0.0)

        model.set_healthy_goal_from_states(states[:, 0, :])
        adapter = StateJEPAGeometryAdapter(model, device="cpu")
        assessment = adapter.encode_and_score(
            tuple(states[0, 0].tolist()),
            tuple(actions[0, 0].tolist()),
            tuple(states[0, 1].tolist()),
        )
        self.assertIsInstance(assessment.is_anomalous, bool)
        self.assertEqual(len(assessment.model_digest), 16)
        ranked = adapter.pre_screen_candidates(
            tuple(states[0, 0].tolist()),
            [tuple(actions[0, 0].tolist()), tuple(actions[0, 1].tolist())],
            top_k=2,
        )
        self.assertEqual(len(ranked), 2)
        threshold = adapter.calibrate_surprise_threshold(
            states[:, :-1, :].reshape(-1, 4),
            actions.reshape(-1, 1),
            states[:, 1:, :].reshape(-1, 4),
            quantile=0.95,
        )
        self.assertGreaterEqual(threshold, 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            digest = adapter.save_checkpoint(path)
            loaded = StateJEPAGeometryAdapter.load_checkpoint(path, device="cpu")
            self.assertEqual(loaded.model_digest, digest)
            again = loaded.encode_and_score(
                tuple(states[0, 0].tolist()),
                tuple(actions[0, 0].tolist()),
                tuple(states[0, 1].tolist()),
            )
            self.assertAlmostEqual(
                again.directed_goal_cost, assessment.directed_goal_cost, places=4
            )


if __name__ == "__main__":
    unittest.main()
