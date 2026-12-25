"""Phase 6 tests: General Graph-JEPA (variable-N forward, SIGReg, asymmetry, node_surprises)."""

from __future__ import annotations

import unittest

from shamanic_engine import (
    ActorToken,
    CommonsToken,
    CyberneticGraphSnapshot,
    FlowEdgeToken,
    GlobalContextToken,
    OperatorActionToken,
)

try:
    import torch

    from dialectic_lab.general_graph_jepa import (
        GeneralGraphJEPA,
        GeneralJEPAGeometryAdapter,
        GeneralJEPAConfig,
        GeneralJEPALoss,
        batch_snapshots,
    )
    from dialectic_lab.state_jepa import EppsPulleySIGReg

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
) -> CyberneticGraphSnapshot:
    """Deterministic snapshot fixture with controllable stress level."""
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
        for index in range(n_actors)
    )
    edges = tuple(
        FlowEdgeToken(
            src_idx=index % n_actors,
            dst_idx=(index + 1) % n_actors,
            weight=round(0.4 + 0.1 * concern, 6),
            asymmetry=round(0.2 + 0.5 * concern, 6),
            kula_participation=round(1.0 - concern, 6),
            solidity=round(1.0 - 0.5 * concern, 6),
            rupture_flag=bool(concern > 0.6 and index % 2 == 0),
        )
        for index in range(n_edges)
    )
    commons = tuple(
        CommonsToken(
            commons_id=f"commons-{index}",
            stock_ratio=round(max(0.05, stock - 0.1 * index), 6),
            cbf_margin=round(max(-0.3, stock - 0.38), 6),
            fallow_locked=bool(index == 1 and concern > 0.6),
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
        target_actor_idx=0,
        target_commons_idx=0,
        magnitude=round(0.2 + concern, 6),
        symmetry_flag=bool(concern < 0.5),
    )
    return CyberneticGraphSnapshot(
        actors=actors,
        edges=edges,
        commons=commons,
        global_ctx=global_ctx,
        action=action,
    )


@unittest.skipUnless(HAS_TORCH, "torch not installed in this interpreter")
class GeneralGraphJEPATests(unittest.TestCase):
    def test_variable_n_forward_pass(self):
        config = GeneralJEPAConfig()
        model = GeneralGraphJEPA(config).eval()
        for n_actors in (5, 9, 12):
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
                self.assertTrue(torch.isfinite(encoding.global_latent).all())

    def test_sigreg_penalizes_collapse(self):
        sigreg = EppsPulleySIGReg(num_slices=256, num_knots=17, t_max=3.0)
        generator = torch.Generator().manual_seed(0)
        gaussian = torch.randn(256, 64, generator=generator)
        collapsed = torch.zeros(256, 64) + 0.01 * torch.randn(
            256, 64, generator=generator
        )
        loss_gaussian = float(sigreg(gaussian, generator=generator).item())
        loss_collapsed = float(sigreg(collapsed, generator=generator).item())
        self.assertGreater(loss_collapsed, loss_gaussian)

    def test_asymmetry_ratio_exceeds_target_after_training(self):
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
            output = loss_fn(model, start, targets)
            optimizer.zero_grad(set_to_none=True)
            output.total.backward()
            optimizer.step()
            if step % 15 == 0:
                adapter.calibrate_anchors(healthy, crashed)
        model.eval()
        self.assertGreater(adapter.asymmetry_ratio(), 1.5)

    def test_node_surprises_are_populated_and_sorted(self):
        torch.manual_seed(0)
        model = GeneralGraphJEPA(GeneralJEPAConfig()).eval()
        adapter = GeneralJEPAGeometryAdapter(model)
        snapshot = make_snapshot(n_actors=6, concern=0.2)
        next_snapshot = make_snapshot(n_actors=6, concern=0.5)
        assessment = adapter.assess_snapshot(snapshot, next_snapshot)
        self.assertEqual(len(assessment.node_surprises), 6)
        ids = [node_id for node_id, _value in assessment.node_surprises]
        self.assertEqual(ids, sorted(ids))
        for _node_id, value in assessment.node_surprises:
            self.assertGreaterEqual(value, 0.0)
        self.assertGreaterEqual(assessment.surprise_score, 0.0)

    def test_port_methods_require_graph_snapshots(self):
        model = GeneralGraphJEPA(GeneralJEPAConfig()).eval()
        adapter = GeneralJEPAGeometryAdapter(model)
        with self.assertRaises(TypeError):
            adapter.encode_and_score((0.1, 0.2))  # type: ignore[arg-type]
        snapshot = make_snapshot(n_actors=5)
        ranked = adapter.pre_screen_candidates(
            snapshot,
            [
                OperatorActionToken("extraction", 0, 0, 0.2, False),
                OperatorActionToken("kula_redistribution", 0, 0, 0.4, True),
            ],
            top_k=1,
        )
        self.assertEqual(len(ranked), 1)


if __name__ == "__main__":
    unittest.main()
