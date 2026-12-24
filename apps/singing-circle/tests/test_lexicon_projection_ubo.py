"""Phase 1: LexiconProjection 2,880-byte UBO packer, WGSL SDF pass, 3-phase demo."""

from __future__ import annotations

import json
import math
import shutil
import struct
import unittest
from pathlib import Path

from _testkit import capture_output, make_tmp_path

from glyphlang import AnalogicalGlyph
from shamanic_engine import (
    VERDICT_DIVERGENT,
    VERDICT_PASS,
    AnalogyVerdict,
    project_analogical_lexicon,
)
from singing_circle._engine.tribe import DownwardCue
from singing_circle.stage import glass_box, lexicon_renderer
from singing_circle.stage.lexicon_uniforms import (
    BRIDGES_OFFSET,
    BRIDGE_SLOT_BYTES,
    FLAG_PROJECTION_MODE,
    FLAG_TABOO_HUSH,
    GLOBALS_OFFSET,
    GLYPHS_OFFSET,
    GLYPH_SLOT_BYTES,
    MAX_BRIDGES,
    MAX_GLYPHS,
    MAX_MYTHS,
    MYTHS_OFFSET,
    MYTH_SLOT_BYTES,
    PROJECTION_GLOBAL_BINDINGS,
    UBO_TOTAL_BYTES,
    pack_lexicon_ubo,
    pack_projection_ubo,
    unpack_lexicon_ubo,
)
from singing_circle.stage.shaders import load_glyph_lexicon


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


def _sample_projection(
    *,
    failing: bool = False,
    taboo: bool = False,
    kintsugi: bool = False,
    kula: float = 0.82,
    ruptures: int = 0,
):
    analogies = (
        _analogy("river_meander", "arterial_flow"),
        _analogy("firebreak", "immune_checkpoint"),
    )
    if failing:
        verdicts = (
            AnalogyVerdict(
                honest_passed=False,
                loop_contraction=0.42,
                verdict_code=VERDICT_DIVERGENT,
            ),
            AnalogyVerdict(
                honest_passed=False,
                loop_contraction=0.31,
                verdict_code=VERDICT_DIVERGENT,
            ),
        )
    else:
        verdicts = (
            AnalogyVerdict(
                honest_passed=True,
                loop_contraction=-0.72,
                verdict_code=VERDICT_PASS,
                kintsugi_gold=kintsugi,
            ),
            AnalogyVerdict(
                honest_passed=True,
                loop_contraction=-0.64,
                verdict_code=VERDICT_PASS,
            ),
        )
    return project_analogical_lexicon(
        analogies,
        verdicts=verdicts,
        kula_circulation_ratio=kula,
        rupture_count=ruptures,
        seed_digest="ubo-test",
        steering_alpha_l1=0.25,
        steering_alpha_l2=0.5,
        kuramoto_order_r=0.9,
        ritual_phase_id=2.0,
        governance_regime_id=1.0,
        taboo_hush_active=taboo,
        epoch_progress=0.5,
    )


class TestLexiconProjectionUbo(unittest.TestCase):
    def test_ubo_is_2880_bytes_all_finite_and_deterministic(self) -> None:
        projection = _sample_projection()
        first = pack_projection_ubo(projection, time_s=3.5)
        second = pack_projection_ubo(projection, time_s=3.5)
        self.assertEqual(UBO_TOTAL_BYTES, 2880)
        self.assertEqual(len(first), UBO_TOTAL_BYTES)
        self.assertEqual(first, second)
        words = struct.unpack("<720f", first)
        self.assertEqual(len(words), 720)
        self.assertTrue(all(math.isfinite(word) for word in words))
        with self.assertRaises(TypeError):
            pack_projection_ubo(object())  # type: ignore[arg-type]
        decoded = unpack_lexicon_ubo(first)
        self.assertEqual(decoded.globals.n_glyphs, projection.n_glyphs)
        self.assertEqual(decoded.globals.n_bridges, projection.n_bridges)
        self.assertEqual(decoded.globals.n_myths, projection.n_myths)

        # V1 packer untouched: still 2,880 bytes and never sets the mode bit.
        v1 = pack_lexicon_ubo(DownwardCue())
        self.assertEqual(len(v1), UBO_TOTAL_BYTES)
        self.assertEqual(v1, pack_lexicon_ubo(DownwardCue()))
        v1_flags = struct.unpack_from("<4f", v1, GLOBALS_OFFSET + 32)[3]
        self.assertEqual(int(v1_flags) & FLAG_PROJECTION_MODE, 0)
        self.assertEqual(int(v1_flags) & FLAG_TABOO_HUSH, 0)
        self.assertLess(int(v1_flags), FLAG_PROJECTION_MODE)
        proj_flags = struct.unpack_from("<4f", first, GLOBALS_OFFSET + 32)[3]
        self.assertEqual(int(proj_flags) & FLAG_PROJECTION_MODE, FLAG_PROJECTION_MODE)

    def test_globals_words_follow_the_projection_binding_table(self) -> None:
        self.assertEqual(len(PROJECTION_GLOBAL_BINDINGS), 16)
        channels = [channel for _slot, channel in PROJECTION_GLOBAL_BINDINGS]
        self.assertEqual(len(set(channels)), 16)
        self.assertNotIn("mean_depth_norm", channels)
        self.assertEqual(PROJECTION_GLOBAL_BINDINGS[11], ("counts.w", "flags"))

        projection = _sample_projection(taboo=True)
        raw = pack_projection_ubo(projection, time_s=4.25)
        words = struct.unpack_from("<16f", raw, GLOBALS_OFFSET)
        expected = {
            "timing.x": 4.25,
            "timing.y": projection.mean_solidity,
            "timing.z": projection.global_jitter,
            "timing.w": projection.honest_pass_ratio,
            "dynamics.x": projection.mean_contraction_norm,
            "dynamics.y": projection.kula_circulation_ratio,
            "dynamics.z": projection.epoch_progress,
            "dynamics.w": projection.steering_alpha_l1,
            "counts.x": float(projection.n_glyphs),
            "counts.y": float(projection.n_bridges),
            "counts.z": float(projection.n_myths),
            "counts.w": float(FLAG_PROJECTION_MODE | FLAG_TABOO_HUSH),
            "phase_swap.x": projection.ritual_phase_id,
            "phase_swap.y": projection.governance_regime_id,
            "phase_swap.z": projection.kuramoto_order_r,
            "phase_swap.w": projection.steering_alpha_l2,
        }
        for index, (slot, channel) in enumerate(PROJECTION_GLOBAL_BINDINGS):
            self.assertAlmostEqual(
                words[index], expected[slot], places=5, msg=(index, slot, channel)
            )
        quiet = _sample_projection(taboo=False)
        quiet_words = struct.unpack_from(
            "<16f", pack_projection_ubo(quiet), GLOBALS_OFFSET
        )
        self.assertEqual(int(quiet_words[11]), FLAG_PROJECTION_MODE)
        self.assertEqual(quiet_words[0], 0.0)
        self.assertAlmostEqual(quiet_words[12], 2.0, places=6)
        self.assertAlmostEqual(quiet_words[13], 1.0, places=6)

    def test_slot_words_follow_spec_order_and_inactive_slots_stay_zero(self) -> None:
        projection = _sample_projection(kintsugi=True)
        raw = pack_projection_ubo(projection)
        self.assertEqual(projection.n_glyphs, 6)
        self.assertEqual(projection.n_myths, 1)
        for slot, spec in enumerate(projection.glyphs):
            words = struct.unpack_from(
                "<12f", raw, GLYPHS_OFFSET + slot * GLYPH_SLOT_BYTES
            )
            for got, want in zip(words, spec.flatten()):
                self.assertAlmostEqual(got, want, places=5)
        for slot in range(projection.n_glyphs, MAX_GLYPHS):
            words = struct.unpack_from(
                "<12f", raw, GLYPHS_OFFSET + slot * GLYPH_SLOT_BYTES
            )
            self.assertEqual(words, (0.0,) * 12)
        for slot, spec in enumerate(projection.bridges):
            words = struct.unpack_from(
                "<12f", raw, BRIDGES_OFFSET + slot * BRIDGE_SLOT_BYTES
            )
            for got, want in zip(words, spec.flatten()):
                self.assertAlmostEqual(got, want, places=5)
        for slot in range(projection.n_bridges, MAX_BRIDGES):
            words = struct.unpack_from(
                "<12f", raw, BRIDGES_OFFSET + slot * BRIDGE_SLOT_BYTES
            )
            self.assertEqual(words, (0.0,) * 12)
        for slot, spec in enumerate(projection.myths):
            words = struct.unpack_from(
                "<16f", raw, MYTHS_OFFSET + slot * MYTH_SLOT_BYTES
            )
            for got, want in zip(words, spec.flatten()):
                self.assertAlmostEqual(got, want, places=5)
        for slot in range(projection.n_myths, MAX_MYTHS):
            words = struct.unpack_from(
                "<16f", raw, MYTHS_OFFSET + slot * MYTH_SLOT_BYTES
            )
            self.assertEqual(words, (0.0,) * 16)
        envelope = struct.unpack_from("<16f", raw, MYTHS_OFFSET)
        self.assertEqual(envelope[12], float(projection.myths[0].glyph_mask_lo))
        self.assertEqual(envelope[13], float(projection.myths[0].glyph_mask_hi))
        self.assertEqual(envelope[14], 1.0)  # monolinear weave component count
        self.assertAlmostEqual(envelope[3], 0.28, places=5)  # inner pole radius
        bridge_flags = [
            struct.unpack_from(
                "<12f", raw, BRIDGES_OFFSET + slot * BRIDGE_SLOT_BYTES
            )[11]
            for slot in range(projection.n_bridges)
        ]
        self.assertTrue(any(int(round(flag)) & 1 for flag in bridge_flags))

    def test_failed_verdict_caps_packed_solidity_and_raises_jitter(self) -> None:
        projection = _sample_projection(failing=True, kula=0.31, ruptures=2)
        raw = pack_projection_ubo(projection)
        self.assertEqual(projection.n_glyphs, 6)
        self.assertEqual(projection.n_bridges, 8)
        for slot in range(projection.n_glyphs):
            words = struct.unpack_from(
                "<12f", raw, GLYPHS_OFFSET + slot * GLYPH_SLOT_BYTES
            )
            self.assertGreaterEqual(words[4], 0.0)
            self.assertLessEqual(words[4], 0.25)
            self.assertEqual(words[9], 0.0)  # depth_norm: no verified incident
        jitters = []
        for slot in range(projection.n_bridges):
            words = struct.unpack_from(
                "<12f", raw, BRIDGES_OFFSET + slot * BRIDGE_SLOT_BYTES
            )
            self.assertLessEqual(words[4], 0.25)
            jitters.append(words[10])
        self.assertTrue(any(jitter >= 1.0 - 1.0e-6 for jitter in jitters))
        envelope = struct.unpack_from("<16f", raw, MYTHS_OFFSET)
        self.assertEqual(envelope[0], 0.0)
        self.assertAlmostEqual(envelope[6], 0.0, places=6)  # survival_score
        self.assertGreater(envelope[14], 1.0)  # split mirror weave
        self.assertAlmostEqual(
            envelope[14], float(projection.mirror_curve.component_count), places=5
        )
        self.assertAlmostEqual(envelope[11], 0.5, places=6)  # epoch_progress


class TestLexiconProjectionShaderAndDemo(unittest.TestCase):
    def test_wgsl_contains_projection_helpers_and_keeps_v1_body(self) -> None:
        source = load_glyph_lexicon()
        for pattern in (
            r"fn\s+sd_segment\s*\(",
            r"fn\s+sd_dot\s*\(",
            r"fn\s+sd_cross\s*\(",
            r"fn\s+sd_chevron\s*\(",
            r"fn\s+sd_arc\s*\(",
            r"fn\s+sd_composed_glyph\s*\(",
            r"fn\s+epistemic_stroke_alpha\s*\(",
            r"fn\s+mirror_weave_ring_alpha\s*\(",
            r"fn\s+render_projection\s*\(",
            r"flag_set\(proj_flags,\s*32u\)",
            r"@vertex\s+fn\s+vs_main\s*\(",
            r"@fragment\s+fn\s+fs_main\s*\(",
            r"fn\s+sd_tier3_myth\s*\(",
            r"fn\s+sd_tier2_braid\s*\(",
            r"fn\s+sd_tier1_glyph\s*\(",
            r"fn\s+eval_unmaking_spores\s*\(",
            r"var\s+color\s*=\s*atmosphere\(",
        ):
            self.assertRegex(source, pattern)
        for array_pattern in (
            r"glyphs\s*:\s*array<Tier1GlyphGpu,\s*16>",
            r"bridges\s*:\s*array<Tier2BridgeGpu,\s*32>",
            r"myths\s*:\s*array<Tier3MythGpu,\s*8>",
        ):
            self.assertRegex(source, array_pattern)
        # `active` is a WGSL reserved keyword (naga): the field is spelled
        # `active_q` at the same offset; Python `Tier3MythGpu.active` is intact.
        self.assertRegex(source, r"\bactive_q:\s*f32")
        self.assertNotRegex(source, r"\bactive:\s*f32")

    def test_projection_shader_compiles_when_gpu_available(self) -> None:
        try:
            import wgpu
        except ImportError:
            self.skipTest("wgpu (stage extra) not installed")
        try:
            adapter = wgpu.gpu.request_adapter_sync(
                power_preference="low-power", force_fallback_adapter=True
            )
        except Exception as exc:  # noqa: BLE001 - environment probe
            self.skipTest(f"no wgpu adapter: {exc}")
        if adapter is None:
            self.skipTest("no wgpu adapter")
        try:
            device = adapter.request_device_sync()
        except Exception as exc:  # noqa: BLE001 - environment probe
            self.skipTest(f"no wgpu device: {exc}")
        module = lexicon_renderer.compile_lexicon_shader(device)
        self.assertIsNotNone(module)
        pipeline = lexicon_renderer.build_lexicon_pipeline(device, "rgba16float")
        self.assertIsNotNone(pipeline["pipeline"])

    def test_glass_box_lexicon_projection_demo_three_phases(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        path_a = Path(tmp_path / "projection_a.trace.jsonl")
        path_b = Path(tmp_path / "projection_b.trace.jsonl")
        records_a = glass_box.run_lexicon_projection_demo(trace_path=path_a)
        records_b = glass_box.run_lexicon_projection_demo(trace_path=path_b)
        self.assertEqual(len(records_a), 3)
        self.assertEqual(records_a, records_b)
        self.assertEqual(path_a.read_bytes(), path_b.read_bytes())
        self.assertEqual(
            path_a.read_bytes(),
            b"".join(glass_box.canonical_trace_line(r) for r in records_a),
        )
        self.assertEqual(glass_box.read_trace_jsonl(path_a), records_a)
        for record in records_a:
            self.assertEqual(
                tuple(record.keys()), glass_box.LEXICON_PROJECTION_RECORD_FIELDS
            )
            self.assertEqual(record["ubo_bytes"], UBO_TOTAL_BYTES)
            self.assertEqual(len(record["ubo_sha256"]), 64)
            self.assertEqual((record["n_glyphs"], record["n_myths"]), (6, 3))
        self.assertEqual(
            [record["phase_label"] for record in records_a],
            ["a_verified_contraction", "b_rejected_divergence", "c_kintsugi_repair"],
        )
        first, second, third = records_a
        self.assertTrue(first["honest_passed"])
        self.assertEqual(first["verdict_code"], VERDICT_PASS)
        self.assertAlmostEqual(first["solidity"], 1.0, places=6)
        self.assertAlmostEqual(first["jitter_amp"], 0.0, places=6)
        self.assertTrue(first["mirror_monolinear"])
        self.assertEqual(first["mirror_component_count"], 1)
        self.assertFalse(first["kintsugi_gold"])
        self.assertEqual(first["n_bridges"], 4)
        self.assertFalse(second["honest_passed"])
        self.assertEqual(second["verdict_code"], VERDICT_DIVERGENT)
        self.assertLessEqual(second["solidity"], 0.25)
        self.assertAlmostEqual(second["jitter_amp"], 1.0, places=6)
        self.assertFalse(second["mirror_monolinear"])
        self.assertGreater(second["mirror_component_count"], 1)
        self.assertEqual(second["n_bridges"], 8)
        self.assertTrue(third["honest_passed"])
        self.assertEqual(third["verdict_code"], VERDICT_PASS)
        self.assertAlmostEqual(third["solidity"], 1.0, places=6)
        self.assertTrue(third["kintsugi_gold"])
        self.assertTrue(third["mirror_monolinear"])
        self.assertEqual(third["mirror_component_count"], 1)
        self.assertEqual(third["n_bridges"], 4)
        self.assertEqual(len({r["ubo_sha256"] for r in records_a}), 3)

    def test_glass_box_cli_lexicon_projection_flag(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with capture_output() as capsys:
            path = Path(tmp_path / "cli_projection.trace.jsonl")
            self.assertEqual(
                glass_box.main(["--lexicon-projection", "--trace", str(path)]), 0
            )
            printed = json.loads(capsys.readouterr().out)
            self.assertEqual(printed["n_phases"], 3)
            self.assertEqual(printed["phase_labels"][0], "a_verified_contraction")
            self.assertEqual(printed["ubo_bytes"], [2880, 2880, 2880])
            self.assertEqual(len(glass_box.read_trace_jsonl(path)), 3)
            positional = Path(tmp_path / "cli_projection_pos.trace.jsonl")
            self.assertEqual(
                glass_box.main(["lexicon_projection", str(positional)]), 0
            )
            self.assertEqual(len(glass_box.read_trace_jsonl(positional)), 3)
            capsys.readouterr()
            hocket_path = Path(tmp_path / "cli_hocket.trace.jsonl")
            self.assertEqual(
                glass_box.main(
                    [
                        "--scenario",
                        "hocket",
                        "--steps",
                        "3",
                        "--dt",
                        "0.25",
                        "--trace",
                        str(hocket_path),
                    ]
                ),
                0,
            )
            summary = json.loads(capsys.readouterr().out)
            self.assertEqual(summary["n_steps"], 3)
        parser = glass_box.build_parser()
        self.assertTrue(parser.parse_args(["--lexicon-projection"]).lexicon_projection)
        self.assertFalse(parser.parse_args(["hocket"]).lexicon_projection)


if __name__ == "__main__":
    unittest.main()
