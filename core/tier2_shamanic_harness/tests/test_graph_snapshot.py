"""Phase 6A tests: universal dimensionless graph schema (pure stdlib)."""

from __future__ import annotations

import unittest

from shamanic_engine import (
    ACTOR_FEATURE_DIM,
    COMMONS_FEATURE_DIM,
    EDGE_FEATURE_DIM,
    GLOBAL_FEATURE_DIM,
    MAX_ACTORS,
    MIN_ACTORS,
    ActorToken,
    CommonsToken,
    CyberneticGraphSnapshot,
    FlowEdgeToken,
    GlobalContextToken,
    LatentGeometryAssessment,
    OperatorActionToken,
)

#: Canonical digest of ``_snapshot()``; must be stable across PYTHONHASHSEED.
EXPECTED_DIGEST = "723558768c9e5ffd0ca8be471bef2eb53883d0d1d7770b6bb8088f7c373ef1ae"


def _actor(actor_id: str, level: float) -> ActorToken:
    return ActorToken(
        actor_id=actor_id,
        reserve_ratio=level,
        extraction_demand=0.4,
        compliance_score=0.7,
        local_centrality=0.2,
        stress_heat=0.1,
        cooldown_norm=0.0,
        hoarding_ratio=0.05,
    )


def _snapshot(
    order: tuple[int, ...] = (0, 1, 2),
    *,
    domain_tag: str = "generic",
    epoch: int = 0,
) -> CyberneticGraphSnapshot:
    actors = tuple(_actor(f"a{i}", 0.3 + 0.1 * i) for i in order)
    index = {old: new for new, old in enumerate(order)}
    edges = tuple(
        FlowEdgeToken(
            src_idx=index[src],
            dst_idx=index[dst],
            weight=0.5,
            asymmetry=0.2,
            kula_participation=0.8,
            solidity=0.9,
            rupture_flag=0.1,
        )
        for src, dst in ((0, 1), (1, 2), (2, 0))
    )
    commons = (
        CommonsToken(
            commons_id="watershed",
            stock_ratio=0.6,
            cbf_margin=0.22,
            fallow_locked=0.0,
            regen_rate=0.2,
            shock_intensity=0.1,
        ),
    )
    ctx = GlobalContextToken(
        kuramoto_r=0.8,
        kula_ratio=0.9,
        wealth_gini=0.1,
        max_centrality=0.2,
        unmaking_phase=0.0,
        concern_level=0.2,
    )
    action = OperatorActionToken(
        operator_kind="extraction",
        target_actor_idx=index[0],
        target_commons_idx=0,
        magnitude=0.4,
        symmetry_flag=0.0,
    )
    return CyberneticGraphSnapshot(
        actors=actors,
        edges=edges,
        commons=commons,
        global_ctx=ctx,
        action=action,
        domain_tag=domain_tag,
        epoch=epoch,
    )


class GraphSnapshotTests(unittest.TestCase):
    def test_canonical_digest_is_permutation_invariant(self):
        base = _snapshot().canonical_digest()
        self.assertEqual(base, _snapshot((2, 0, 1)).canonical_digest())
        self.assertEqual(base, _snapshot((1, 2, 0)).canonical_digest())
        self.assertEqual(len(base), 64)

    def test_canonical_digest_is_stable_across_hash_seeds(self):
        # Hard-coded literal: proves the digest does not depend on PYTHONHASHSEED.
        self.assertEqual(_snapshot().canonical_digest(), EXPECTED_DIGEST)

    def test_domain_tag_and_epoch_enter_the_canonical_dict(self):
        payload = _snapshot(
            domain_tag="polycentric_commons", epoch=7
        ).to_canonical_dict()
        self.assertEqual(payload["domain_tag"], "polycentric_commons")
        self.assertEqual(payload["epoch"], 7)
        self.assertEqual(payload["schema_version"], 1)
        self.assertNotEqual(
            _snapshot(epoch=0).canonical_digest(), _snapshot(epoch=1).canonical_digest()
        )

    def test_feature_dims_match_tokens(self):
        self.assertEqual(len(_actor("a0", 0.4).features()), ACTOR_FEATURE_DIM)
        self.assertEqual(len(_snapshot().commons[0].features()), COMMONS_FEATURE_DIM)
        self.assertEqual(len(_snapshot().edges[0].features()), EDGE_FEATURE_DIM)
        self.assertEqual(len(_snapshot().global_ctx.features()), GLOBAL_FEATURE_DIM)

    def test_actor_count_bounds_are_enforced(self):
        actors = tuple(_actor(f"a{i}", 0.5) for i in range(MIN_ACTORS - 1))
        with self.assertRaises(ValueError):
            CyberneticGraphSnapshot(
                actors=actors,
                edges=(),
                commons=_snapshot().commons,
                global_ctx=_snapshot().global_ctx,
            )
        too_many = tuple(_actor(f"a{i}", 0.5) for i in range(MAX_ACTORS + 1))
        with self.assertRaises(ValueError):
            CyberneticGraphSnapshot(
                actors=too_many,
                edges=(),
                commons=_snapshot().commons,
                global_ctx=_snapshot().global_ctx,
            )

    def test_non_finite_tokens_are_rejected(self):
        with self.assertRaises(ValueError):
            ActorToken(
                actor_id="a0",
                reserve_ratio=float("nan"),
                extraction_demand=0.4,
                compliance_score=0.7,
                local_centrality=0.2,
                stress_heat=0.1,
                cooldown_norm=0.0,
                hoarding_ratio=0.05,
            )
        with self.assertRaises(ValueError):
            FlowEdgeToken(
                src_idx=0,
                dst_idx=1,
                weight=float("inf"),
                asymmetry=0.1,
                kula_participation=0.5,
                solidity=0.5,
                rupture_flag=0.0,
            )
        with self.assertRaises(TypeError):
            ActorToken(
                actor_id="a0",
                reserve_ratio="0.4",  # type: ignore[arg-type]
                extraction_demand=0.4,
                compliance_score=0.7,
                local_centrality=0.2,
                stress_heat=0.1,
                cooldown_norm=0.0,
                hoarding_ratio=0.05,
            )

    def test_edge_indices_must_address_existing_actors(self):
        actors = tuple(_actor(f"a{i}", 0.5) for i in range(3))
        with self.assertRaises(ValueError):
            CyberneticGraphSnapshot(
                actors=actors,
                edges=(
                    FlowEdgeToken(
                        src_idx=0,
                        dst_idx=7,
                        weight=0.5,
                        asymmetry=0.1,
                        kula_participation=0.5,
                        solidity=0.5,
                        rupture_flag=0.0,
                    ),
                ),
                commons=_snapshot().commons,
                global_ctx=_snapshot().global_ctx,
            )

    def test_duplicate_actor_ids_and_negative_epoch_are_rejected(self):
        actors = (_actor("dup", 0.5), _actor("dup", 0.6), _actor("b", 0.4))
        with self.assertRaises(ValueError):
            CyberneticGraphSnapshot(
                actors=actors,
                edges=(),
                commons=_snapshot().commons,
                global_ctx=_snapshot().global_ctx,
            )
        with self.assertRaises(ValueError):
            _snapshot(epoch=-1)


class NodeSurpriseTests(unittest.TestCase):
    def test_default_node_surprises_is_empty_and_backward_compatible(self):
        assessment = LatentGeometryAssessment(
            surprise_score=0.1,
            directed_goal_cost=0.2,
            manifold_x=0.0,
            manifold_y=0.0,
            is_anomalous=False,
            model_digest="abc",
        )
        self.assertEqual(assessment.node_surprises, ())

    def test_node_surprises_accept_and_validate_pairs(self):
        assessment = LatentGeometryAssessment(
            surprise_score=0.1,
            directed_goal_cost=0.2,
            manifold_x=0.0,
            manifold_y=0.0,
            is_anomalous=False,
            model_digest="abc",
            node_surprises=(("a0", 0.25), ("a1", 0.5)),
        )
        self.assertEqual(assessment.node_surprises[1], ("a1", 0.5))
        with self.assertRaises(ValueError):
            LatentGeometryAssessment(
                surprise_score=0.1,
                directed_goal_cost=0.2,
                manifold_x=0.0,
                manifold_y=0.0,
                is_anomalous=False,
                model_digest="abc",
                node_surprises=(("a0", float("inf")),),
            )
        with self.assertRaises(ValueError):
            LatentGeometryAssessment(
                surprise_score=0.1,
                directed_goal_cost=0.2,
                manifold_x=0.0,
                manifold_y=0.0,
                is_anomalous=False,
                model_digest="abc",
                node_surprises=(("a0", -0.5),),
            )
        with self.assertRaises(TypeError):
            LatentGeometryAssessment(
                surprise_score=0.1,
                directed_goal_cost=0.2,
                manifold_x=0.0,
                manifold_y=0.0,
                is_anomalous=False,
                model_digest="abc",
                node_surprises=[("a0", 0.1)],  # type: ignore[arg-type]
            )


if __name__ == "__main__":
    unittest.main()
