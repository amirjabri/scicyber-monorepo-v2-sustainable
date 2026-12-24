import math
import unittest

from glyphlang import AnalogicalGlyph, ClayTablet, canonical_sha256
from shamanic_engine import (
    BRIDGE_FALSIFIER_BOUND,
    BRIDGE_FLAG_CLAMPED,
    BRIDGE_FLAG_KINTSUGI_GOLD,
    BRIDGE_FLAG_STEERED_L12,
    BRIDGE_ISOMORPHISM,
    BRIDGE_KULA_REPAIR,
    BRIDGE_RUPTURE_REJECT,
    DOMAIN_FALSIFIER,
    DOMAIN_SOURCE,
    DOMAIN_TARGET,
    GLYPH_FLAG_ANCHOR,
    GLYPH_FLAG_CONTESTED,
    GLYPH_FLAG_FALSIFIED,
    MAX_BRIDGES,
    MAX_GLYPHS,
    MAX_MYTHS,
    VERDICT_BAD_MAP,
    VERDICT_DIVERGENT,
    VERDICT_PASS,
    AnalogyVerdict,
    BridgeEdgeSpec,
    GlyphNodeSpec,
    LexiconProjection,
    MythEnvelopeSpec,
    epistemic_solidity,
    project_analogical_lexicon,
    unit_hash,
)


def _analogy(source: str, target: str, suffix: str = "") -> AnalogicalGlyph:
    falsifier = (
        "if plaque deposition fails to track bed load in flume trials the map is void"
    )
    if suffix:
        falsifier = f"{falsifier} ({suffix})"
    return AnalogicalGlyph(
        source_domain=source,
        target_domain=target,
        shared_invariant="branching transport conserves flux",
        variable_map=(
            ("bed_load", "plaque_deposition"),
            ("bank_erosion", "vessel_wall_shear"),
        ),
        falsifier=falsifier,
    )


def _tablet(
    epoch: int,
    digests: tuple[str, ...] = (),
    *,
    kula: float = 0.8,
    ftle: float = 0.05,
) -> ClayTablet:
    return ClayTablet(
        epoch=epoch,
        prev_tablet_digest=f"prev-{epoch}",
        surviving_glyph_digests=digests,
        invariant_summary="flux",
        mean_kula_ratio=kula,
        mean_ftle=ftle,
    )


class TestLexiconProjectionScalars(unittest.TestCase):
    def test_unit_hash_is_canonical_and_bounded(self) -> None:
        for tag, key in (
            ("pos", "source:river"),
            ("glyph_seed", "target:artery"),
            ("arc", "a->b"),
        ):
            value = unit_hash(tag, key)
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)
            self.assertEqual(value, unit_hash(tag, key))
            expected = (
                int(canonical_sha256({"tag": tag, "key": key})[:8], 16) / 0xFFFFFFFF
            )
            self.assertEqual(value, expected)
        self.assertNotEqual(unit_hash("a", "b"), unit_hash("b", "a"))
        self.assertNotEqual(unit_hash("a", "b"), unit_hash("a", "c"))
        self.assertNotEqual(unit_hash("pos", "x"), unit_hash("seat_phase", "x"))

    def test_epistemic_solidity_contract_points(self) -> None:
        self.assertEqual(epistemic_solidity(-0.60, True), (1.0, 0.0))
        self.assertEqual(epistemic_solidity(-0.70, True), (1.0, 0.0))
        self.assertEqual(epistemic_solidity(-9.0, True), (1.0, 0.0))
        solidity, jitter = epistemic_solidity(0.0, True)
        self.assertAlmostEqual(solidity, 0.25 / 0.85, places=12)
        self.assertAlmostEqual(jitter, 1.0 - 0.25 / 0.85, places=12)
        self.assertEqual(epistemic_solidity(0.25, True), (0.0, 1.0))
        self.assertEqual(epistemic_solidity(4.0, True), (0.0, 1.0))

    def test_epistemic_solidity_fail_caps_solidity(self) -> None:
        for rho in (-9.0, -0.60, 0.0, 0.25, 2.5):
            solidity, jitter = epistemic_solidity(rho, False)
            self.assertLessEqual(solidity, 0.25, rho)
            self.assertGreaterEqual(solidity, 0.0)
            self.assertEqual(jitter, 1.0, rho)
        self.assertEqual(epistemic_solidity(-0.70, False), (0.25, 1.0))

    def test_epistemic_solidity_non_finite_coerces_safely(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            for honest in (True, False):
                self.assertEqual(epistemic_solidity(bad, honest), (0.0, 1.0))
        self.assertEqual(
            epistemic_solidity("not-a-number", True), (0.0, 1.0)  # type: ignore[arg-type]
        )


class TestLexiconProjectionCapsAndValidation(unittest.TestCase):
    def test_default_projection_is_empty_and_monolinear(self) -> None:
        projection = LexiconProjection()
        self.assertEqual(
            (projection.n_glyphs, projection.n_bridges, projection.n_myths), (0, 0, 0)
        )
        self.assertTrue(projection.mirror_curve.is_monolinear)
        self.assertEqual(projection.mirror_curve.component_count, 1)
        self.assertEqual(projection.global_jitter, 1.0)
        self.assertEqual(projection.mean_depth_norm, 0.0)

    def test_caps_reject_overflowing_slots(self) -> None:
        self.assertEqual((MAX_GLYPHS, MAX_BRIDGES, MAX_MYTHS), (16, 32, 8))
        glyph = GlyphNodeSpec(
            canonical_name="source:x",
            domain_kind=DOMAIN_SOURCE,
            pos_xy=(0.0, 0.0),
            radius=0.085,
            solidity=1.0,
            epistemic_heat=0.0,
            seat_phase_rad=0.0,
            glyph_seed=0.5,
            honest_passed=True,
            depth_norm=1.0,
            lineage_persistence=0.0,
        )
        with self.assertRaises(ValueError):
            LexiconProjection(glyphs=(glyph,) * (MAX_GLYPHS + 1))
        with self.assertRaises(ValueError):
            LexiconProjection(myths=(MythEnvelopeSpec(),) * (MAX_MYTHS + 1))
        bridge = BridgeEdgeSpec(
            src_name="a",
            dst_name="b",
            src_slot=0,
            dst_slot=1,
            weight=0.5,
            bridge_kind=BRIDGE_ISOMORPHISM,
            solidity=1.0,
            contraction_norm=0.0,
            steering_alpha=0.0,
            arc_curvature=0.0,
            kula_cycle_member=True,
            verdict_code=VERDICT_PASS,
            jitter_amp=0.0,
        )
        with self.assertRaises(ValueError):
            LexiconProjection(bridges=(bridge,) * (MAX_BRIDGES + 1))
        # Caps are inclusive.
        self.assertEqual(
            len(LexiconProjection(glyphs=(glyph,) * MAX_GLYPHS).glyphs), MAX_GLYPHS
        )
        self.assertEqual(
            len(LexiconProjection(myths=(MythEnvelopeSpec(),) * MAX_MYTHS).myths),
            MAX_MYTHS,
        )

    def test_non_finite_scalars_and_specs_are_rejected(self) -> None:
        for value in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                LexiconProjection(honest_pass_ratio=value)
            with self.assertRaises(ValueError):
                LexiconProjection(mean_depth_norm=value)
        bad_glyph = GlyphNodeSpec(
            canonical_name="source:nan",
            domain_kind=DOMAIN_SOURCE,
            pos_xy=(math.nan, 0.0),
            radius=0.085,
            solidity=1.0,
            epistemic_heat=0.0,
            seat_phase_rad=0.0,
            glyph_seed=0.5,
            honest_passed=True,
            depth_norm=1.0,
            lineage_persistence=0.0,
        )
        with self.assertRaises(ValueError):
            LexiconProjection(glyphs=(bad_glyph,))
        with self.assertRaises(TypeError):
            LexiconProjection(mirror_curve="not-a-topology")  # type: ignore[arg-type]

    def test_project_argument_validation(self) -> None:
        analogy = _analogy("river_meander", "arterial_flow")
        with self.assertRaises(ValueError):
            project_analogical_lexicon((analogy,), verdicts=())
        with self.assertRaises(TypeError):
            project_analogical_lexicon(("not-an-analogy",))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            project_analogical_lexicon((analogy,), tablets=("nope",))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            project_analogical_lexicon((analogy,), rows=2, cols=4)


class TestLexiconProjectionGeometryAndBridges(unittest.TestCase):
    def test_arcs_and_pole_band_placement(self) -> None:
        analogies = (
            _analogy("river_meander", "arterial_flow"),
            _analogy("firebreak", "immune_checkpoint"),
            _analogy("mycelium", "market_pricing"),
        )
        projection = project_analogical_lexicon(
            analogies, kula_circulation_ratio=0.8, seed_digest="geo"
        )
        self.assertEqual(projection.n_glyphs, 9)
        seen_kinds = set()
        for glyph in projection.glyphs:
            seen_kinds.add(glyph.domain_kind)
            self.assertEqual(len(glyph.pos_xy), 2)
            radius = math.hypot(glyph.pos_xy[0], glyph.pos_xy[1])
            angle = math.atan2(glyph.pos_xy[1], glyph.pos_xy[0])
            if glyph.domain_kind == DOMAIN_SOURCE:
                self.assertAlmostEqual(radius, 0.56, places=4)
                # atan2 wraps (pi, 11*pi/8] to negative; normalise to [0, 2*pi).
                west = angle if angle >= 0.0 else angle + 2.0 * math.pi
                self.assertGreaterEqual(west, 5.0 * math.pi / 8.0 - 1.0e-4)
                self.assertLessEqual(west, 11.0 * math.pi / 8.0 + 1.0e-4)
                self.assertEqual(glyph.radius, 0.085)
                self.assertFalse(glyph.is_anchor)
            elif glyph.domain_kind == DOMAIN_TARGET:
                self.assertAlmostEqual(radius, 0.56, places=4)
                self.assertGreaterEqual(angle, -3.0 * math.pi / 8.0 - 1.0e-4)
                self.assertLessEqual(angle, 3.0 * math.pi / 8.0 + 1.0e-4)
                self.assertEqual(glyph.radius, 0.085)
            else:
                self.assertEqual(glyph.domain_kind, DOMAIN_FALSIFIER)
                self.assertAlmostEqual(radius, 0.28, places=4)
                self.assertEqual(glyph.radius, 0.07)
                self.assertTrue(glyph.is_anchor)
                self.assertEqual(glyph.flags & GLYPH_FLAG_ANCHOR, GLYPH_FLAG_ANCHOR)
                pole = 0.5 * math.pi if angle >= 0.0 else -0.5 * math.pi
                self.assertLessEqual(abs(angle - pole), 0.35 + 1.0e-4)
        self.assertEqual(
            seen_kinds, {DOMAIN_SOURCE, DOMAIN_TARGET, DOMAIN_FALSIFIER}
        )

    def test_bridge_kinds_for_verified_and_rejected_analogies(self) -> None:
        analogy = _analogy("river_meander", "arterial_flow")
        verified = project_analogical_lexicon(
            (analogy,),
            verdicts=(
                AnalogyVerdict(
                    honest_passed=True,
                    loop_contraction=-0.72,
                    verdict_code=VERDICT_PASS,
                ),
            ),
            kula_circulation_ratio=0.82,
            seed_digest="bridge-a",
            steering_alpha_l1=0.25,
            steering_alpha_l2=0.5,
        )
        self.assertEqual(
            sorted(b.bridge_kind for b in verified.bridges),
            [BRIDGE_ISOMORPHISM, BRIDGE_FALSIFIER_BOUND],
        )
        for bridge in verified.bridges:
            self.assertEqual(bridge.verdict_code, VERDICT_PASS)
            self.assertEqual(bridge.solidity, 1.0)
            self.assertEqual(bridge.jitter_amp, 0.0)
            self.assertEqual(bridge.contraction_norm, 0.72)
            self.assertTrue(bridge.kula_cycle_member)
            self.assertTrue(bridge.honest_passed)
            self.assertEqual(bridge.flags, 0)
            self.assertTrue(0.0 <= bridge.arc_curvature <= 1.0)
            self.assertLess(bridge.src_slot, verified.n_glyphs)
            self.assertLess(bridge.dst_slot, verified.n_glyphs)
        iso = next(b for b in verified.bridges if b.bridge_kind == BRIDGE_ISOMORPHISM)
        self.assertEqual(
            (iso.src_name, iso.dst_name),
            ("source:river_meander", "target:arterial_flow"),
        )
        self.assertEqual(iso.steering_alpha, 0.25)
        bound = next(
            b for b in verified.bridges if b.bridge_kind == BRIDGE_FALSIFIER_BOUND
        )
        self.assertEqual(bound.src_name, f"falsifier:{analogy.digest()[:8]}")
        self.assertEqual(bound.dst_name, "target:arterial_flow")
        self.assertAlmostEqual(bound.weight, 0.9, places=6)

        rejected = project_analogical_lexicon(
            (analogy,),
            verdicts=(
                AnalogyVerdict(
                    honest_passed=False,
                    loop_contraction=0.42,
                    verdict_code=VERDICT_DIVERGENT,
                ),
            ),
            kula_circulation_ratio=0.31,
            seed_digest="bridge-b",
        )
        self.assertEqual(
            sorted(b.bridge_kind for b in rejected.bridges),
            [
                BRIDGE_ISOMORPHISM,
                BRIDGE_FALSIFIER_BOUND,
                BRIDGE_RUPTURE_REJECT,
                BRIDGE_KULA_REPAIR,
            ],
        )
        rupture = next(
            b for b in rejected.bridges if b.bridge_kind == BRIDGE_RUPTURE_REJECT
        )
        self.assertEqual(rupture.verdict_code, VERDICT_DIVERGENT)
        self.assertEqual(rupture.jitter_amp, 1.0)
        self.assertLessEqual(rupture.solidity, 0.25)
        self.assertFalse(rupture.honest_passed)
        repair = next(b for b in rejected.bridges if b.bridge_kind == BRIDGE_KULA_REPAIR)
        self.assertEqual(repair.verdict_code, 0)
        self.assertEqual(
            (repair.src_name, repair.dst_name),
            ("target:arterial_flow", "source:river_meander"),
        )
        for bridge in rejected.bridges:
            self.assertFalse(bridge.kula_cycle_member)
        target = next(
            g for g in rejected.glyphs if g.canonical_name == "target:arterial_flow"
        )
        self.assertTrue(target.falsified)
        self.assertTrue(target.contested)
        self.assertEqual(target.flags, GLYPH_FLAG_FALSIFIED | GLYPH_FLAG_CONTESTED)
        self.assertFalse(target.honest_passed)
        source = next(
            g for g in rejected.glyphs if g.canonical_name == "source:river_meander"
        )
        self.assertFalse(source.falsified)
        self.assertTrue(source.contested)

    def test_kula_repair_bridges_form_a_cycle(self) -> None:
        first = _analogy("river_meander", "arterial_flow")
        second = _analogy("firebreak", "immune_checkpoint")
        projection = project_analogical_lexicon(
            (first, second),
            kula_circulation_ratio=0.3,
            rupture_count=1,
            seed_digest="cycle",
        )
        repairs = {
            (b.src_name, b.dst_name)
            for b in projection.bridges
            if b.bridge_kind == BRIDGE_KULA_REPAIR
        }
        self.assertEqual(
            repairs,
            {
                ("target:arterial_flow", "source:firebreak"),
                ("target:immune_checkpoint", "source:river_meander"),
            },
        )
        self.assertFalse(projection.mirror_curve.is_monolinear)
        self.assertGreater(projection.mirror_curve.component_count, 1)

    def test_verdict_flags_map_onto_bridge_flags(self) -> None:
        analogy = _analogy("river_meander", "arterial_flow")
        projection = project_analogical_lexicon(
            (analogy,),
            verdicts=(
                AnalogyVerdict(
                    honest_passed=True,
                    loop_contraction=-0.7,
                    verdict_code=VERDICT_PASS,
                    kintsugi_gold=True,
                    steered_l12=True,
                    clamped=True,
                ),
            ),
            kula_circulation_ratio=0.8,
        )
        expected = (
            BRIDGE_FLAG_KINTSUGI_GOLD | BRIDGE_FLAG_STEERED_L12 | BRIDGE_FLAG_CLAMPED
        )
        self.assertTrue(projection.bridges)
        for bridge in projection.bridges:
            self.assertEqual(bridge.flags, expected)
            self.assertTrue(bridge.kintsugi_gold)
            self.assertTrue(bridge.steered_l12)
            self.assertTrue(bridge.clamped)

    def test_contested_bad_map_verdict_marks_contested_without_falsified(self) -> None:
        analogy = _analogy("river_meander", "arterial_flow")
        projection = project_analogical_lexicon(
            (analogy,),
            verdicts=(
                AnalogyVerdict(
                    honest_passed=True,
                    loop_contraction=-0.2,
                    verdict_code=VERDICT_BAD_MAP,
                ),
            ),
            kula_circulation_ratio=0.8,
        )
        target = next(
            g for g in projection.glyphs if g.canonical_name == "target:arterial_flow"
        )
        self.assertTrue(target.contested)
        self.assertFalse(target.falsified)
        self.assertIn(
            BRIDGE_RUPTURE_REJECT, [b.bridge_kind for b in projection.bridges]
        )


class TestLexiconProjectionNodesAndEviction(unittest.TestCase):
    def test_shared_domains_merge_into_one_node_with_degree(self) -> None:
        first = _analogy("river_meander", "arterial_flow")
        second = _analogy("river_meander", "immune_checkpoint")
        projection = project_analogical_lexicon(
            (first, second),
            verdicts=(
                AnalogyVerdict(
                    honest_passed=True,
                    loop_contraction=-0.7,
                    verdict_code=VERDICT_PASS,
                ),
                AnalogyVerdict(
                    honest_passed=True,
                    loop_contraction=-0.1,
                    verdict_code=VERDICT_PASS,
                ),
            ),
            kula_circulation_ratio=0.8,
            seed_digest="merge",
        )
        nodes = {g.canonical_name: g for g in projection.glyphs}
        self.assertEqual(len(nodes), 5)
        shared = nodes["source:river_meander"]
        self.assertEqual(shared.degree, 2)
        self.assertEqual(shared.honest_incident_count, 2)
        self.assertEqual(shared.depth_norm, 1.0)
        self.assertTrue(shared.honest_passed)
        expected = round((1.0 + (0.25 + 0.1) / 0.85) / 2.0, 6)
        self.assertEqual(shared.solidity, expected)
        self.assertEqual(shared.epistemic_heat, round(1.0 - expected, 6))
        names = [g.canonical_name for g in projection.glyphs]
        self.assertEqual(names, sorted(names))
        for bridge in projection.bridges:
            self.assertEqual(
                projection.glyphs[bridge.src_slot].canonical_name, bridge.src_name
            )
            self.assertEqual(
                projection.glyphs[bridge.dst_slot].canonical_name, bridge.dst_name
            )

    def test_glyph_eviction_prioritises_anchors_then_honest_incidents(self) -> None:
        analogies: list[AnalogicalGlyph] = []
        verdicts: list[AnalogyVerdict] = []
        for index in range(10):
            analogies.append(
                _analogy(f"src_{index:02d}", "shared_target", suffix=f"a{index}")
            )
            verdicts.append(AnalogyVerdict(honest_passed=True, loop_contraction=-0.7))
        for index in range(10):
            analogies.append(
                _analogy(
                    f"failing_src_{index:02d}",
                    f"failing_dst_{index:02d}",
                    suffix=f"b{index}",
                )
            )
            verdicts.append(
                AnalogyVerdict(
                    honest_passed=False,
                    loop_contraction=0.4,
                    verdict_code=VERDICT_DIVERGENT,
                )
            )
        projection = project_analogical_lexicon(
            tuple(analogies),
            verdicts=tuple(verdicts),
            kula_circulation_ratio=0.8,
            seed_digest="evict-glyph",
        )
        self.assertEqual(projection.n_glyphs, MAX_GLYPHS)
        kept = {g.canonical_name: g for g in projection.glyphs}
        self.assertEqual(len(kept), MAX_GLYPHS)
        # Anchors rank ahead of higher-degree non-anchors.
        self.assertTrue(all(g.is_anchor for g in projection.glyphs))
        self.assertNotIn("target:shared_target", kept)
        honest_anchors = [g for g in projection.glyphs if g.honest_incident_count == 1]
        failed_anchors = [g for g in projection.glyphs if g.honest_incident_count == 0]
        self.assertEqual(len(honest_anchors), 10)
        self.assertEqual(len(failed_anchors), 6)
        expected_names = sorted(a.digest()[:8] for a in analogies[:10])
        self.assertEqual(
            sorted(g.canonical_name for g in honest_anchors),
            [f"falsifier:{digest}" for digest in expected_names],
        )
        names = [g.canonical_name for g in projection.glyphs]
        self.assertEqual(names, sorted(names))

    def test_bridge_eviction_prioritises_active_ruptures_and_verified(self) -> None:
        analogies = []
        verdicts = []
        for index in range(14):
            analogies.append(
                _analogy("shared_source", "shared_target", suffix=f"n{index}")
            )
            if index % 2 == 0:
                verdicts.append(
                    AnalogyVerdict(
                        honest_passed=True,
                        loop_contraction=-0.7,
                        verdict_code=VERDICT_PASS,
                    )
                )
            else:
                verdicts.append(
                    AnalogyVerdict(
                        honest_passed=False,
                        loop_contraction=0.45,
                        verdict_code=VERDICT_DIVERGENT,
                    )
                )
        projection = project_analogical_lexicon(
            tuple(analogies),
            verdicts=tuple(verdicts),
            kula_circulation_ratio=0.8,
            seed_digest="evict-bridge",
        )
        self.assertEqual(projection.n_glyphs, 16)
        self.assertEqual(projection.n_bridges, MAX_BRIDGES)
        kinds = [b.bridge_kind for b in projection.bridges]
        self.assertEqual(kinds[:7], [BRIDGE_RUPTURE_REJECT] * 7)
        ruptures = projection.bridges[:7]
        self.assertTrue(all(not b.honest_passed for b in ruptures))
        self.assertTrue(all(b.jitter_amp == 1.0 for b in ruptures))
        self.assertTrue(all(b.verdict_code == VERDICT_DIVERGENT for b in ruptures))
        verified = projection.bridges[7:21]
        self.assertEqual(len(verified), 14)
        self.assertTrue(all(b.honest_passed for b in verified))
        self.assertTrue(all(b.bridge_kind != BRIDGE_RUPTURE_REJECT for b in verified))
        tail = projection.bridges[21:]
        self.assertEqual(len(tail), 11)
        self.assertTrue(all(not b.honest_passed for b in tail))
        keys = [b.eviction_key() for b in projection.bridges]
        self.assertEqual(keys, sorted(keys))


class TestLexiconProjectionMythsAndDeterminism(unittest.TestCase):
    def test_active_envelope_carries_mirror_unity_and_mask_split(self) -> None:
        analogies = tuple(
            _analogy(f"src{index}", f"dst{index}", suffix=str(index))
            for index in range(4)
        )
        health = tuple(
            AnalogyVerdict(honest_passed=True, loop_contraction=-0.7)
            for _ in analogies
        )
        healthy = project_analogical_lexicon(
            analogies,
            verdicts=health,
            kula_circulation_ratio=0.8,
            seed_digest="myth-a",
            taboo_hush_active=True,
            epoch_progress=0.4,
            ritual_phase_id=3.0,
            governance_regime_id=1.0,
        )
        self.assertEqual(healthy.n_glyphs, 12)
        envelope = healthy.myths[0]
        self.assertTrue(envelope.is_active_envelope)
        self.assertEqual(envelope.epoch, 0)
        self.assertGreater(envelope.outer_radius, envelope.inner_radius)
        self.assertEqual(
            envelope.seal_seed_a, float(healthy.mirror_curve.component_count)
        )
        self.assertEqual(envelope.seal_seed_a, 1.0)
        self.assertEqual(envelope.survival_score, 1.0)
        self.assertEqual(envelope.kula_ratio, 0.8)
        self.assertTrue(envelope.taboo_locked)
        self.assertEqual(envelope.epoch_age_norm, 0.4)
        self.assertEqual(envelope.phase_code, 3.0)
        self.assertEqual(envelope.regime_code, 1.0)
        self.assertEqual(envelope.glyph_mask(), (1 << healthy.n_glyphs) - 1)
        self.assertEqual((envelope.glyph_mask_lo, envelope.glyph_mask_hi), (0xFF, 0x0F))
        self.assertTrue(0 <= envelope.glyph_mask_lo <= 255)
        self.assertTrue(0 <= envelope.glyph_mask_hi <= 255)
        self.assertGreaterEqual(envelope.seal_seed_b, 0.0)
        self.assertLessEqual(envelope.seal_seed_b, 1.0)
        self.assertEqual(envelope.flatten()[12], 255.0)
        self.assertEqual(envelope.flatten()[13], 15.0)

        split = project_analogical_lexicon(
            analogies,
            verdicts=health,
            kula_circulation_ratio=0.3,
            rupture_count=2,
            seed_digest="myth-b",
        )
        self.assertFalse(split.mirror_curve.is_monolinear)
        self.assertGreater(split.myths[0].seal_seed_a, 1.0)
        self.assertEqual(
            split.myths[0].seal_seed_a, float(split.mirror_curve.component_count)
        )

    def test_envelope_mask_halves_cover_all_sixteen_glyph_slots(self) -> None:
        analogies = tuple(
            _analogy(f"s{index:02d}", f"t{index:02d}", suffix=str(index))
            for index in range(20)
        )
        projection = project_analogical_lexicon(
            analogies, kula_circulation_ratio=0.8, seed_digest="mask16"
        )
        self.assertEqual(projection.n_glyphs, MAX_GLYPHS)
        envelope = projection.myths[0]
        self.assertEqual((envelope.glyph_mask_lo, envelope.glyph_mask_hi), (0xFF, 0xFF))
        self.assertEqual(envelope.glyph_mask(), 0xFFFF)

    def test_tablet_epochs_fill_slots_one_to_seven_oldest_evicted(self) -> None:
        analogy = _analogy("river_meander", "arterial_flow")
        source_digest = canonical_sha256({"domain_node": "source:river_meander"})
        tablets = tuple(
            _tablet(
                epoch,
                digests=((analogy.digest(), source_digest) if epoch == 5 else ()),
                kula=0.5 + 0.04 * epoch,
                ftle=0.01 * epoch,
            )
            for epoch in range(1, 10)
        )
        projection = project_analogical_lexicon(
            (analogy,),
            tablets=tablets,
            kula_circulation_ratio=0.8,
            seed_digest="tablets",
        )
        self.assertEqual(projection.n_myths, 1 + 7)
        self.assertTrue(projection.myths[0].is_active_envelope)
        self.assertEqual([m.epoch for m in projection.myths[1:]], [3, 4, 5, 6, 7, 8, 9])
        self.assertTrue(
            all(not myth.is_active_envelope for myth in projection.myths[1:])
        )
        self.assertEqual(projection.myths[-1].epoch_age_norm, 1.0)
        self.assertLess(
            projection.myths[1].epoch_age_norm, projection.myths[-1].epoch_age_norm
        )
        epoch_five = next(m for m in projection.myths if m.epoch == 5)
        self.assertEqual(epoch_five.kula_ratio, round(0.5 + 0.04 * 5, 6))
        self.assertEqual(epoch_five.survival_score, round(0.5 + 0.04 * 5, 6))
        self.assertEqual(epoch_five.mean_contraction, round(0.01 * 5, 6))
        self.assertEqual(epoch_five.glyph_mask(), 0b011)
        self.assertEqual((epoch_five.glyph_mask_lo, epoch_five.glyph_mask_hi), (3, 0))
        other_epoch = next(m for m in projection.myths if m.epoch == 6)
        self.assertEqual(other_epoch.glyph_mask(), 0)
        self.assertGreaterEqual(epoch_five.seal_seed_a, 0.0)
        self.assertLessEqual(epoch_five.seal_seed_a, 1.0)
        nodes = {g.canonical_name: g for g in projection.glyphs}
        self.assertEqual(
            nodes[f"falsifier:{analogy.digest()[:8]}"].lineage_persistence,
            round(1 / 9, 6),
        )
        self.assertEqual(
            nodes["source:river_meander"].lineage_persistence, round(1 / 9, 6)
        )
        self.assertEqual(nodes["target:arterial_flow"].lineage_persistence, 0.0)

    def test_aggregates_and_dual_seed_determinism(self) -> None:
        first = _analogy("river_meander", "arterial_flow")
        second = _analogy("firebreak", "immune_checkpoint")
        verdicts = (
            AnalogyVerdict(
                honest_passed=True, loop_contraction=-0.72, verdict_code=VERDICT_PASS
            ),
            AnalogyVerdict(
                honest_passed=False,
                loop_contraction=0.42,
                verdict_code=VERDICT_DIVERGENT,
            ),
        )
        kwargs = {
            "verdicts": verdicts,
            "tablets": (_tablet(1), _tablet(2)),
            "kula_circulation_ratio": 0.82,
            "rupture_count": 0,
            "steering_alpha_l1": 1.7,
            "steering_alpha_l2": -0.3,
            "kuramoto_order_r": 0.9,
            "ritual_phase_id": 2.0,
            "governance_regime_id": 0.0,
            "taboo_hush_active": False,
            "epoch_progress": 1.6,
        }
        for seed in ("seed-a", "seed-\u00e9", ""):
            left = project_analogical_lexicon((first, second), seed_digest=seed, **kwargs)
            right = project_analogical_lexicon((first, second), seed_digest=seed, **kwargs)
            self.assertEqual(left, right)
            self.assertEqual(left.seed_digest, right.seed_digest)
            if not seed:
                self.assertNotEqual(left.seed_digest, "")
                self.assertEqual(
                    left.seed_digest,
                    canonical_sha256(
                        {"analogies": sorted([first.digest(), second.digest()])}
                    ),
                )
        projection = project_analogical_lexicon(
            (first, second), seed_digest="agg", **kwargs
        )
        self.assertEqual(projection.honest_pass_ratio, 0.5)
        self.assertEqual(
            projection.mean_solidity,
            round(sum(g.solidity for g in projection.glyphs) / projection.n_glyphs, 6),
        )
        self.assertEqual(
            projection.mean_depth_norm,
            round(sum(g.depth_norm for g in projection.glyphs) / projection.n_glyphs, 6),
        )
        self.assertEqual(projection.mean_contraction_norm, round((0.72 + 0.42) / 2, 6))
        self.assertEqual(
            projection.global_jitter,
            round(
                sum(
                    epistemic_solidity(v.loop_contraction, v.honest_passed)[1]
                    for v in verdicts
                )
                / 2,
                6,
            ),
        )
        self.assertEqual(projection.steering_alpha_l1, 1.0)
        self.assertEqual(projection.steering_alpha_l2, 0.0)
        self.assertEqual(projection.kuramoto_order_r, 0.9)
        self.assertEqual(projection.epoch_progress, 1.0)
        self.assertEqual(projection.ritual_phase_id, 2.0)
        self.assertEqual(projection.rupture_count, 0)
        self.assertEqual(projection.mirror_curve.component_count, 1)
        for spec in projection.glyphs + projection.bridges + projection.myths:
            self.assertTrue(all(math.isfinite(value) for value in spec.flatten()))

    def test_empty_projection_aggregates(self) -> None:
        projection = project_analogical_lexicon(seed_digest="empty")
        self.assertEqual(
            (projection.n_glyphs, projection.n_bridges, projection.n_myths), (0, 0, 1)
        )
        self.assertEqual(projection.honest_pass_ratio, 0.0)
        self.assertEqual(projection.mean_solidity, 0.0)
        self.assertEqual(projection.mean_contraction_norm, 0.0)
        self.assertEqual(projection.mean_depth_norm, 0.0)
        self.assertEqual(projection.global_jitter, 1.0)
        self.assertTrue(projection.myths[0].is_active_envelope)
        self.assertEqual(projection.myths[0].glyph_mask(), 0)
        self.assertEqual(projection.myths[0].seal_seed_a, 1.0)

    def test_public_exports(self) -> None:
        import shamanic_engine
        from shamanic_engine import lexicon_projection, mirror_curve

        for name in (
            "MirrorCurveTopology",
            "kula_to_mirror_curve",
            "trace_mirror_curves",
            "AnalogyVerdict",
            "BridgeEdgeSpec",
            "GlyphNodeSpec",
            "LexiconProjection",
            "MythEnvelopeSpec",
            "epistemic_solidity",
            "project_analogical_lexicon",
            "unit_hash",
            "MAX_GLYPHS",
            "MAX_BRIDGES",
            "MAX_MYTHS",
            "BRIDGE_ISOMORPHISM",
            "BRIDGE_FALSIFIER_BOUND",
            "BRIDGE_RUPTURE_REJECT",
            "BRIDGE_KULA_REPAIR",
            "DOMAIN_SOURCE",
            "DOMAIN_TARGET",
            "DOMAIN_FALSIFIER",
            "VERDICT_PASS",
            "VERDICT_DIVERGENT",
        ):
            self.assertIn(name, shamanic_engine.__all__, name)
            self.assertTrue(hasattr(shamanic_engine, name), name)
        self.assertIs(
            shamanic_engine.LexiconProjection, lexicon_projection.LexiconProjection
        )
        self.assertIs(
            shamanic_engine.MirrorCurveTopology, mirror_curve.MirrorCurveTopology
        )
        for module in (lexicon_projection, mirror_curve):
            for name in module.__all__:
                self.assertTrue(hasattr(module, name), f"{module.__name__}.{name}")


if __name__ == "__main__":
    unittest.main()
