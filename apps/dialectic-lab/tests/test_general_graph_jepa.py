"""Phase 6A tests: General Graph-JEPA (variable-N, permutation invariance, TC-SIGReg, IQE)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from shamanic_engine import (
    ActorToken,
    CommonsToken,
    CyberneticGraphSnapshot,
    FlowEdgeToken,
    GlobalContextToken,
    LatentGeometryPort,
    OperatorActionToken,
)

try:
    import torch

    from dialectic_lab.general_graph_jepa import (
        AdaLNZeroOperatorPredictor,
        GeneralGraphJEPA,
        GeneralJEPAGeometryAdapter,
        GeneralJEPAConfig,
        GeneralJEPALoss,
        GraphJEPAEncoder,
        batch_snapshots,
    )

    HAS_TORCH = True
except ImportError:  # pragma: no cover - plain stdlib environment
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


def make_snapshot(
    *,
    n_actors: int = 7,
    n_commons: int = 2,
    concern: float = 0.2,
    stock: float = 0.7,
    epoch: int = 0,
    n_edges: int = 6,
    actor_order: tuple[int, ...] | None = None,
    domain_tag: str = "test",
) -> CyberneticGraphSnapshot:
    """Deterministic snapshot fixture with controllable stress level."""
    order = actor_order or tuple(range(n_actors))
    actors = tuple(
        ActorToken(
            actor_id=f"actor-{index:02d}",
            reserve_ratio=round(1.0 - concern * 0.6 + 0.05 * (index % 3), 6),
            extraction_demand=round(0.3 + 0.2 * concern + 0.01 * index, 6),
            compliance_score=round(1.0 - concern, 6),
            local_centrality=round(1.0 / n_actors, 6),
            stress_heat=round(concern, 6),
            cooldown_norm=float(index % 2),
            hoarding_ratio=round(0.1 + 0.4 * concern, 6),
        )
        for index in order
    )
    rank = {old: new for new, old in enumerate(order)}
    edges = tuple(
        FlowEdgeToken(
            src_idx=rank[index % n_actors],
            dst_idx=rank[(index + 1) % n_actors],
            weight=round(0.4 + 0.1 * concern, 6),
            asymmetry=round(0.2 + 0.5 * concern, 6),
            kula_participation=round(1.0 - concern, 6),
            solidity=round(1.0 - 0.5 * concern, 6),
            rupture_flag=round(0.1 + 0.6 * concern, 6),
        )
        for index in range(n_edges)
    )
    commons = tuple(
        CommonsToken(
            commons_id=f"commons-{index}",
            stock_ratio=round(max(0.05, stock - 0.1 * index), 6),
            cbf_margin=round(max(-0.3, stock - 0.38), 6),
            fallow_locked=1.0 if (index == 1 and concern > 0.6) else 0.0,
            regen_rate=0.2,
            shock_intensity=round(concern, 6),
        )
        for index in range(n_commons)
    )
    global_ctx = GlobalContextToken(
        kuramoto_r=round(1.0 - concern, 6),
        kula_ratio=round(1.0 - concern, 6),
        wealth_gini=round(0.05 + 0.4 * concern, 6),
        max_centrality=round(1.0 / n_actors + 0.3 * concern, 6),
        unmaking_phase=round((epoch % 10) / 10.0, 6),
        concern_level=round(concern, 6),
    )
    action = OperatorActionToken(
        operator_kind="extraction",
        target_actor_idx=rank[0],
        target_commons_idx=0,
        magnitude=round(0.2 + concern, 6),
        symmetry_flag=0.0 if concern >= 0.5 else 1.0,
    )
    return CyberneticGraphSnapshot(
        actors=actors,
        edges=edges,
        commons=commons,
        global_ctx=global_ctx,
        action=action,
        domain_tag=domain_tag,
        epoch=epoch,
    )


@unittest.skipUnless(HAS_TORCH, "torch not installed in this interpreter")
class GeneralGraphJEPATests(unittest.TestCase):
    def test_variable_n_forward_pass(self):
        config = GeneralJEPAConfig()
        model = GeneralGraphJEPA(config).eval()
        self.assertIsInstance(model.encoder, GraphJEPAEncoder)
        self.assertIsInstance(model.predictor, AdaLNZeroOperatorPredictor)
        for n_actors in (4, 7, 12):
            with self.subTest(n_actors=n_actors):
                batch = batch_snapshots(
                    [
                        make_snapshot(n_actors=n_actors, concern=0.1),
                        make_snapshot(n_actors=n_actors, concern=0.8),
                    ]
                )
                encoding = model.encode(batch)
                self.assertEqual(
                    tuple(encoding.global_latent.shape), (2, config.latent_dim)
                )
                self.assertEqual(
                    tuple(encoding.node_latents.shape),
                    (2, n_actors, config.latent_dim),
                )
                self.assertEqual(len(encoding.layer_taps), config.num_layers - 1)
                self.assertTrue(torch.isfinite(encoding.global_latent).all())

    def test_global_latent_is_permutation_invariant(self):
        torch.manual_seed(0)
        model = GeneralGraphJEPA(GeneralJEPAConfig()).eval()
        base = model.encode(batch_snapshots([make_snapshot(n_actors=9)])).global_latent
        permuted_snapshot = make_snapshot(
            n_actors=9, actor_order=(3, 7, 1, 8, 0, 5, 2, 6, 4)
        )
        permuted = model.encode(batch_snapshots([permuted_snapshot])).global_latent
        self.assertTrue(
            torch.allclose(base, permuted, atol=1e-4),
            f"permutation drift {float((base - permuted).abs().max())}",
        )

    def test_tc_sigreg_residuals_do_not_collapse(self):
        torch.manual_seed(0)
        config = GeneralJEPAConfig()
        model = GeneralGraphJEPA(config)
        loss_fn = GeneralJEPALoss(config)
        swings = [
            make_snapshot(concern=min(0.95, 0.1 + 0.1 * step), epoch=step)
            for step in range(6)
        ]
        start = batch_snapshots([swings[0]])
        targets = [batch_snapshots([swings[1 + index]]) for index in range(4)]
        far = batch_snapshots([swings[-1]])
        output = loss_fn(model, start, targets, far_batch=far)
        self.assertTrue(torch.isfinite(output.total))
        self.assertGreater(float(output.sigreg.item()), 0.0)
        latents = model.encode(
            batch_snapshots(swings)
        ).global_latent.reshape(-1, config.latent_dim)
        residual_std = float((latents - latents.mean(dim=0)).std(dim=0).mean())
        self.assertGreater(residual_std, 0.0)

    def test_iqe_axioms_and_asymmetry_ratio(self):
        torch.manual_seed(0)
        config = GeneralJEPAConfig()
        model = GeneralGraphJEPA(config)
        adapter = GeneralJEPAGeometryAdapter(model)
        healthy = [make_snapshot(concern=0.05 + 0.02 * i, stock=0.8) for i in range(3)]
        crashed = [make_snapshot(concern=0.85 + 0.05 * i, stock=0.1) for i in range(3)]
        adapter.calibrate_anchors(healthy, crashed)
        loss_fn = GeneralJEPALoss(config)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
        model.train()
        for step in range(60):
            start = batch_snapshots([healthy[0], crashed[0]])
            targets = [
                batch_snapshots([healthy[1], crashed[1]]) for _ in config.horizons
            ]
            far = batch_snapshots([healthy[2], crashed[2]])
            output = loss_fn(model, start, targets, far_batch=far)
            optimizer.zero_grad(set_to_none=True)
            output.total.backward()
            optimizer.step()
            if step % 15 == 0:
                adapter.calibrate_anchors(healthy, crashed)
        model.eval()
        goal = model.healthy_goal_z.unsqueeze(0)
        collapsed = model.crash_anchor_z.unsqueeze(0)
        self.assertLess(float(model.temporal_distance(collapsed, collapsed).item()), 1e-6)
        self.assertGreaterEqual(float(model.temporal_distance(collapsed, goal).item()), 0.0)
        self.assertGreaterEqual(float(model.temporal_distance(goal, collapsed).item()), 0.0)
        self.assertGreater(adapter.asymmetry_ratio(), 1.5)

    def test_adapter_satisfies_latent_geometry_port(self):
        torch.manual_seed(0)
        adapter = GeneralJEPAGeometryAdapter(GeneralGraphJEPA(GeneralJEPAConfig()).eval())
        self.assertIsInstance(adapter, LatentGeometryPort)
        snapshot = make_snapshot(n_actors=6, concern=0.2)
        next_snapshot = make_snapshot(n_actors=6, concern=0.5)
        assessment = adapter.encode_and_score(snapshot, None, next_snapshot)
        self.assertEqual(assessment.model_digest, adapter.model_digest)
        self.assertGreaterEqual(assessment.surprise_score, 0.0)
        again = adapter.encode_graph_and_score(snapshot, next_snapshot)
        self.assertAlmostEqual(assessment.surprise_score, again.surprise_score, places=6)
        candidates = adapter.score_candidates(
            snapshot,
            [
                OperatorActionToken("extraction", 0, 0, 0.2, 0.0),
                OperatorActionToken("kula_redistribution", 0, 0, 0.4, 1.0),
            ],
        )
        self.assertEqual(len(candidates), 2)
        with self.assertRaises(TypeError):
            adapter.encode_and_score((0.1, 0.2))  # type: ignore[arg-type]

    def test_node_surprises_attribution_is_sorted_and_bounded(self):
        torch.manual_seed(0)
        adapter = GeneralJEPAGeometryAdapter(GeneralGraphJEPA(GeneralJEPAConfig()).eval())
        snapshot = make_snapshot(n_actors=6, concern=0.2)
        next_snapshot = make_snapshot(n_actors=6, concern=0.5)
        assessment = adapter.assess_snapshot(snapshot, next_snapshot)
        self.assertEqual(len(assessment.node_surprises), 6)
        ids = [node_id for node_id, _value in assessment.node_surprises]
        self.assertEqual(ids, sorted(ids))
        for _node_id, value in assessment.node_surprises:
            self.assertGreaterEqual(value, 0.0)

    def test_inspect_cli_smoke(self):
        import importlib.util

        root = Path(__file__).resolve().parents[3]
        spec = importlib.util.spec_from_file_location(
            "inspect_jepa_manifold", root / "tools" / "inspect_jepa_manifold.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        torch.manual_seed(0)
        adapter = GeneralJEPAGeometryAdapter(GeneralGraphJEPA(GeneralJEPAConfig()).eval())
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "mini.pt"
            adapter.save_checkpoint(checkpoint)
            out = Path(tmp) / "manifold.json"
            svg = Path(tmp) / "manifold.svg"
            rc = module.main(
                [
                    "--checkpoint",
                    str(checkpoint),
                    "--out",
                    str(out),
                    "--svg",
                    str(svg),
                ]
            )
            self.assertEqual(rc, 0)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["backend"], "general_graph_jepa")
            self.assertGreater(len(payload["trajectory"]), 0)
            self.assertEqual(
                payload["eigenvalue_spectrum"]["n_dimensions"],
                GeneralJEPAConfig().latent_dim,
            )
            self.assertEqual(len(payload["asymmetry_field"]["delta_asym"]), 9)
            self.assertEqual(
                len(payload["action_energy_landscape"]["four_step_energy"]), 16
            )
            self.assertTrue(svg.exists())


if __name__ == "__main__":
    unittest.main()
