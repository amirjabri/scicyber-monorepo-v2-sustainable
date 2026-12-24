"""Phase 4: 2,880-byte Glyph Lexicon UBO, WGSL SDF parity, Glass-Box traces."""

from __future__ import annotations

import unittest
import shutil
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import json
import math
import random
import re
from dataclasses import replace
from pathlib import Path
from singing_circle.stage import glass_box, lexicon_renderer
from singing_circle.stage.glass_box import (
    PHASE_NAMES,
    TRACE_RECORD_FIELDS,
    TraceWriter,
    cue_to_trace_record,
    main,
    read_trace_jsonl,
    run_synthetic_scenario,
    summarize_trace,
)
from singing_circle.stage.lexicon_uniforms import (
    BRIDGE_SLOT_BYTES,
    BRIDGES_OFFSET,
    FLAG_CBF_INTERVENED,
    FLAG_HONEST_GATE_PASSED,
    FLAG_LINEAGE_BLOOM_ACTIVE,
    FLAG_TRICKSTER_ACTIVE,
    FLAG_UNBLOCKED,
    GLOBALS_BYTES,
    GLOBALS_OFFSET,
    GLYPH_SLOT_BYTES,
    GLYPHS_OFFSET,
    MAX_BRIDGES,
    MAX_GLYPHS,
    MAX_MYTHS,
    MYTH_SLOT_BYTES,
    MYTHS_OFFSET,
    PHASE_CODES,
    SLOT_BYTES,
    SLOT_COUNTS,
    SLOT_OFFSETS,
    UBO_TOTAL_BYTES,
    LexiconGlobals,
    Tier1GlyphGpu,
    Tier2BridgeGpu,
    Tier3MythGpu,
    pack_lexicon_ubo,
    unpack_lexicon_ubo,
)
from singing_circle.stage.shaders import (
    OPTIONAL_SHADER_NAMES,
    SHADER_NAMES,
    load,
    load_all,
    load_glyph_lexicon,
    load_optional,
)
from singing_circle._engine.tribe import (
    DownwardCue,
    GlyphGrammarFrame,
    HecdeTelemetry,
    RitualPhase,
    Tier1Glyph,
    Tier2Bridge,
    Tier3Myth,
)

def _manual_cue() -> DownwardCue:
    grammar = GlyphGrammarFrame(
        glyphs=(
            Tier1Glyph(
                "g0",
                basin_index=0,
                pos_xy=(0.1, 0.2),
                base_radius=0.3,
                fold_p=0.25,
                chirality=-1,
                radial_freq=2.5,
                prosody_curve=(0.4, 0.5),
                crystallinity=0.6,
                env_filigree=0.1,
                vitality_q=0.8,
                generation=2,
                anchor_seat=1,
            ),
            Tier1Glyph(
                "g1",
                basin_index=1,
                pos_xy=(-0.2, 0.4),
                base_radius=0.4,
                fold_p=0.5,
                chirality=1,
                radial_freq=1.5,
                prosody_curve=(0.7,),
                crystallinity=0.7,
                env_filigree=0.2,
                vitality_q=0.9,
                generation=1,
                anchor_seat=2,
            ),
            Tier1Glyph(
                "g2",
                basin_index=2,
                pos_xy=(0.3, -0.1),
                base_radius=0.35,
                fold_p=0.75,
                chirality=1,
                radial_freq=1.0,
                prosody_curve=(),
                crystallinity=0.5,
                env_filigree=0.0,
                vitality_q=0.75,
                generation=0,
                anchor_seat=3,
            ),
        ),
        bridges=(
            Tier2Bridge(
                "g0",
                "g1",
                weight=0.8,
                strand_count=3,
                echo_lag_s=0.25,
                twist_rate=0.4,
                contracted_factor=0.82,
                generations_reinforced=2,
            ),
            Tier2Bridge(
                "g1",
                "g2",
                weight=0.45,
                strand_count=2,
                echo_lag_s=0.5,
                twist_rate=-0.2,
                contracted_factor=1.0,
                generations_reinforced=0,
            ),
        ),
        myths=(
            Tier3Myth(
                cycle_ids=("g0", "g1", "g2"),
                winding_q=2,
                generation=1,
                parent_hash="parent",
                seal_sha256="f" * 64,
                cohesion_lambda2=0.7,
                entropy_h=0.5,
                crystallinity=0.6,
                active=True,
            ),
        ),
        lineage_bloom_active=True,
        distill_generation=3,
    )
    telemetry = HecdeTelemetry(
        ftle=0.125,
        b_param=0.31,
        cbf_min_slack=-0.25,
        cbf_intervened=True,
        susceptibility_gain=1.4,
        attractor_xyz=(0.1, 0.2, 0.3),
        tangent_xyz=(0.0, 0.0, 1.0),
    )
    return DownwardCue(
        phase=RitualPhase.LIMINAL_SWAP,
        unblocked=False,
        trickster_active=True,
        ember_dim_factor=0.62,
        perceptual_gain=1.15,
        mandala_erosion=0.33,
        swap_pair=(1, 4),
        honest_gate_passed=True,
        lineage_bloom_active=True,
        hecde=telemetry,
        glyph_grammar=grammar,
    )

def _split_wgsl_members(body: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for index, char in enumerate(body):
        if char in "<([":
            depth += 1
        elif char in ">)]":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(body[start:index])
            start = index + 1
    parts.append(body[start:])
    return parts

def _wgsl_struct_fields(source: str, name: str) -> list[tuple[str, str]]:
    match = re.search(rf"struct\s+{re.escape(name)}\s*\{{(.*?)\}};", source, re.DOTALL)
    assert match is not None, name
    body = re.sub(r"//[^\n]*", "", match.group(1))
    fields: list[tuple[str, str]] = []
    for part in _split_wgsl_members(body):
        part = part.strip()
        if not part or ":" not in part:
            continue
        field_name, field_type = part.split(":", 1)
        fields.append((field_name.strip(), field_type.strip()))
    return fields

def _wgsl_layouts(source: str) -> dict[str, tuple[int, int, dict[str, int]]]:
    cache: dict[str, tuple[int, int, dict[str, int]]] = {}

    def type_info(type_name: str) -> tuple[int, int]:
        normal = re.sub(r"\s+", " ", type_name.strip())
        if normal == "f32":
            return (4, 4)
        if normal == "vec2<f32>":
            return (8, 8)
        if normal == "vec4<f32>":
            return (16, 16)
        array_match = re.match(r"array<(.+),\s*(\d+)>$", normal)
        if array_match:
            element_size, element_align = type_info(array_match.group(1))
            stride = (
                (element_size + element_align - 1) // element_align
            ) * element_align
            return (stride * int(array_match.group(2)), element_align)
        size, align, _offsets = layout(normal)
        return (size, align)

    def layout(name: str) -> tuple[int, int, dict[str, int]]:
        if name in cache:
            return cache[name]
        offset = 0
        max_align = 1
        offsets: dict[str, int] = {}
        for field_name, field_type in _wgsl_struct_fields(source, name):
            size, align = type_info(field_type)
            offset = ((offset + align - 1) // align) * align
            offsets[field_name] = offset
            offset += size
            max_align = max(max_align, align)
        total = ((offset + max_align - 1) // max_align) * max_align
        cache[name] = (total, max_align, offsets)
        return cache[name]

    for struct_name in (
        "LexiconGlobals",
        "Tier1GlyphGpu",
        "Tier2BridgeGpu",
        "Tier3MythGpu",
        "LexiconUniforms",
    ):
        layout(struct_name)
    return cache

class TestPortedDaykeeperLexiconAndGlassBoxPy(unittest.TestCase):
    def test_ubo_layout_is_exactly_2880_bytes_and_16_byte_aligned(self) -> None:
        assert UBO_TOTAL_BYTES == 2880
        assert GLOBALS_BYTES == 64
        assert (MAX_GLYPHS, MAX_BRIDGES, MAX_MYTHS) == (16, 32, 8)
        assert (GLYPH_SLOT_BYTES, BRIDGE_SLOT_BYTES, MYTH_SLOT_BYTES) == (48, 48, 64)
        assert GLOBALS_OFFSET == 0
        assert GLYPHS_OFFSET == 64
        assert BRIDGES_OFFSET == 832
        assert MYTHS_OFFSET == 2368
        assert GLYPHS_OFFSET == GLOBALS_OFFSET + GLOBALS_BYTES
        assert BRIDGES_OFFSET == GLYPHS_OFFSET + MAX_GLYPHS * GLYPH_SLOT_BYTES
        assert MYTHS_OFFSET == BRIDGES_OFFSET + MAX_BRIDGES * BRIDGE_SLOT_BYTES
        assert MYTHS_OFFSET + MAX_MYTHS * MYTH_SLOT_BYTES == UBO_TOTAL_BYTES
        for name in ("globals", "glyphs", "bridges", "myths"):
            assert SLOT_OFFSETS[name] % 16 == 0
            assert SLOT_BYTES[name] % 16 == 0
        assert SLOT_COUNTS == {"glyphs": 16, "bridges": 32, "myths": 8}
        assert len(LexiconGlobals().pack()) == GLOBALS_BYTES
        assert len(Tier1GlyphGpu().pack()) == GLYPH_SLOT_BYTES
        assert len(Tier2BridgeGpu().pack()) == BRIDGE_SLOT_BYTES
        assert len(Tier3MythGpu().pack()) == MYTH_SLOT_BYTES

    def test_max_slot_truncation_keeps_first_gpu_slots(self) -> None:
        glyphs = tuple(
            Tier1Glyph(f"g{index}", pos_xy=(0.01 * index, 0.0), base_radius=float(index))
            for index in range(20)
        )
        bridges = tuple(
            Tier2Bridge(f"g{index % 20}", f"g{(index + 1) % 20}", weight=float(index + 1))
            for index in range(40)
        )
        myths = tuple(
            Tier3Myth(
                cycle_ids=(
                    f"g{index % 20}",
                    f"g{(index + 1) % 20}",
                    f"g{(index + 2) % 20}",
                ),
                generation=index,
            )
            for index in range(12)
        )
        frame = GlyphGrammarFrame(glyphs=glyphs, bridges=bridges, myths=myths)
        raw = pack_lexicon_ubo(DownwardCue(glyph_grammar=frame))
        decoded = unpack_lexicon_ubo(raw)
        assert decoded.globals.n_glyphs == MAX_GLYPHS == 16
        assert decoded.globals.n_bridges == MAX_BRIDGES == 32
        assert decoded.globals.n_myths == MAX_MYTHS == 8
        assert decoded.glyphs[0].base_radius == approx(0.0)
        assert decoded.glyphs[15].base_radius == approx(15.0)
        assert decoded.bridges[31].weight == approx(32.0)
        assert decoded.myths[7].generation == approx(7.0)

    def test_pack_unpack_round_trip_and_none_fallbacks(self) -> None:
        cue = _manual_cue()
        raw = pack_lexicon_ubo(cue, time_s=12.5, disc_radius=0.8)
        assert len(raw) == UBO_TOTAL_BYTES == 2880
        assert raw == pack_lexicon_ubo(cue, time_s=12.5, disc_radius=0.8)
        decoded = unpack_lexicon_ubo(raw)
        assert len(decoded.glyphs) == MAX_GLYPHS
        assert len(decoded.bridges) == MAX_BRIDGES
        assert len(decoded.myths) == MAX_MYTHS
        globals_block = decoded.globals
        assert globals_block.time_s == approx(12.5)
        assert globals_block.disc_radius == approx(0.8)
        assert globals_block.ember_dim_factor == approx(0.62)
        assert globals_block.perceptual_gain == approx(1.15)
        assert globals_block.mandala_erosion == approx(0.33)
        assert globals_block.cbf_min_slack == approx(-0.25)
        assert globals_block.ftle == approx(0.125)
        assert globals_block.b_param == approx(0.31)
        assert (
            globals_block.n_glyphs,
            globals_block.n_bridges,
            globals_block.n_myths,
        ) == (3, 2, 1)
        expected_flags = (
            FLAG_CBF_INTERVENED
            | FLAG_HONEST_GATE_PASSED
            | FLAG_LINEAGE_BLOOM_ACTIVE
            | FLAG_TRICKSTER_ACTIVE
        )
        assert globals_block.flags == expected_flags
        assert not (globals_block.flags & FLAG_UNBLOCKED)
        assert globals_block.phase == PHASE_CODES["liminal_swap"]
        assert (globals_block.swap_from, globals_block.swap_to) == (1.0, 4.0)
        assert globals_block.distill_generation == 3

        glyph = decoded.glyphs[0]
        assert glyph.pos_xy == approx((0.1, 0.2))
        assert glyph.base_radius == approx(0.3)
        assert glyph.fold_p == approx(0.25)
        assert glyph.chirality == approx(-1.0)
        assert glyph.radial_freq == approx(2.5)
        assert glyph.prosody_curve == approx(0.4)
        assert glyph.crystallinity == approx(0.6)
        assert glyph.env_filigree == approx(0.1)
        assert glyph.vitality_q == approx(0.8)
        assert glyph.generation == approx(2.0)
        assert glyph.anchor_seat == approx(1.0)
        bridge = decoded.bridges[0]
        assert bridge.src_xy == approx((0.1, 0.2))
        assert bridge.dst_xy == approx((-0.2, 0.4))
        assert bridge.weight == approx(0.8)
        assert bridge.strand_count == approx(3.0)
        assert bridge.echo_lag_s == approx(0.25)
        assert bridge.twist_rate == approx(0.4)
        assert bridge.contracted_factor == approx(0.82)
        assert bridge.generations_reinforced == approx(2.0)
        assert (bridge._pad0, bridge._pad1) == (0.0, 0.0)
        myth = decoded.myths[0]
        assert myth.vertex_count == approx(3.0)
        assert myth.winding_q == approx(2.0)
        assert myth.generation == approx(1.0)
        assert myth.cohesion_lambda2 == approx(0.7)
        assert myth.crystallinity == approx(0.6)
        assert myth.active == approx(1.0)
        assert myth.entropy_h == approx(0.5)
        assert myth.radius > 0.0
        assert decoded.glyphs[3].flatten() == (0.0,) * 12
        assert decoded.bridges[2].flatten() == (0.0,) * 12
        assert decoded.myths[1].flatten() == (0.0,) * 16

        rebuilt = (
            decoded.globals.pack()
            + b"".join(item.pack() for item in decoded.glyphs)
            + b"".join(item.pack() for item in decoded.bridges)
            + b"".join(item.pack() for item in decoded.myths)
        )
        assert rebuilt == raw

        fallback = unpack_lexicon_ubo(
            pack_lexicon_ubo(DownwardCue(), time_s=math.nan, disc_radius=math.inf)
        )
        assert fallback.globals.time_s == 0.0
        assert fallback.globals.disc_radius == 1.0
        assert fallback.globals.n_glyphs == 0
        assert fallback.globals.n_bridges == 0
        assert fallback.globals.n_myths == 0
        assert fallback.globals.ftle == 0.0
        assert fallback.globals.b_param == 0.0
        assert fallback.globals.cbf_min_slack == 0.0
        assert fallback.globals.swap_from == -1.0
        assert fallback.globals.swap_to == -1.0
        assert all(math.isfinite(value) for value in fallback.globals.flatten())
        for slot in fallback.glyphs + fallback.bridges + fallback.myths:
            assert all(math.isfinite(value) for value in slot.flatten())
        with self.assertRaises(ValueError):
            unpack_lexicon_ubo(b"short")

    def test_wgsl_layout_parity_and_optional_loader(self) -> None:
        source = load_glyph_lexicon()
        assert SHADER_NAMES == (
            "kene_sim",
            "fractal",
            "ritual_overlay",
            "bloom_tonemap",
        )
        assert OPTIONAL_SHADER_NAMES == ("glyph_lexicon",)
        assert set(load_all()) == set(SHADER_NAMES)
        assert load_optional("glyph_lexicon") == source
        with self.assertRaises(KeyError):
            load("glyph_lexicon")
        for struct_name in (
            "LexiconGlobals",
            "Tier1GlyphGpu",
            "Tier2BridgeGpu",
            "Tier3MythGpu",
            "LexiconUniforms",
        ):
            assert re.search(rf"struct\s+{struct_name}\s*\{{", source)
        globals_fields = _wgsl_struct_fields(source, "LexiconGlobals")
        assert [name for name, _type in globals_fields] == [
            "timing",
            "dynamics",
            "counts",
            "phase_swap",
        ]
        assert sum(1 for _name, ftype in globals_fields if ftype == "vec4<f32>") == 4
        assert re.search(r"glyphs\s*:\s*array<Tier1GlyphGpu,\s*16>", source)
        assert re.search(r"bridges\s*:\s*array<Tier2BridgeGpu,\s*32>", source)
        assert re.search(r"myths\s*:\s*array<Tier3MythGpu,\s*8>", source)
        assert re.search(
            r"@group\(0\)\s*@binding\(0\)\s*var<uniform>\s*lexicon\s*:\s*LexiconUniforms",
            source,
        )
        for field_name in (
            "pos_xy", "base_radius", "fold_p", "chirality", "radial_freq",
            "prosody_curve", "crystallinity", "env_filigree", "vitality_q",
            "generation", "anchor_seat",
        ):
            assert field_name in dict(_wgsl_struct_fields(source, "Tier1GlyphGpu"))
        bridge_fields = dict(_wgsl_struct_fields(source, "Tier2BridgeGpu"))
        for field_name in (
            "src_xy", "dst_xy", "weight", "strand_count", "echo_lag_s",
            "twist_rate", "contracted_factor", "generations_reinforced",
            "_pad0", "_pad1",
        ):
            assert field_name in bridge_fields
        myth_fields = dict(_wgsl_struct_fields(source, "Tier3MythGpu"))
        for field_name in (
            "centroid_xy", "radius", "vertex_count", "winding_q", "generation",
            "cohesion_lambda2", "crystallinity", "active_q",
        ):
            assert field_name in myth_fields
        for pattern in (
            r"@vertex\s+fn\s+vs_main\s*\(",
            r"@fragment\s+fn\s+fs_main\s*\(",
            r"fn\s+sd_tier3_myth\s*\(",
            r"fn\s+sd_tier2_braid\s*\(",
            r"fn\s+sd_tier1_glyph\s*\(",
            r"fn\s+eval_unmaking_spores\s*\(",
        ):
            assert re.search(pattern, source), pattern

        layouts = _wgsl_layouts(source)
        globals_size, _align, globals_offsets = layouts["LexiconGlobals"]
        assert globals_size == GLOBALS_BYTES
        assert globals_offsets == {
            "timing": 0,
            "dynamics": 16,
            "counts": 32,
            "phase_swap": 48,
        }
        glyph_size, _align, glyph_offsets = layouts["Tier1GlyphGpu"]
        assert glyph_size == GLYPH_SLOT_BYTES
        assert glyph_offsets == {
            "pos_xy": 0, "base_radius": 8, "fold_p": 12, "chirality": 16,
            "radial_freq": 20, "prosody_curve": 24, "crystallinity": 28,
            "env_filigree": 32, "vitality_q": 36, "generation": 40,
            "anchor_seat": 44,
        }
        bridge_size, _align, bridge_offsets = layouts["Tier2BridgeGpu"]
        assert bridge_size == BRIDGE_SLOT_BYTES
        assert bridge_offsets == {
            "src_xy": 0, "dst_xy": 8, "weight": 16, "strand_count": 20,
            "echo_lag_s": 24, "twist_rate": 28, "contracted_factor": 32,
            "generations_reinforced": 36, "_pad0": 40, "_pad1": 44,
        }
        myth_size, _align, myth_offsets = layouts["Tier3MythGpu"]
        assert myth_size == MYTH_SLOT_BYTES
        assert myth_offsets == {
            "centroid_xy": 0, "radius": 8, "vertex_count": 12, "winding_q": 16,
            "generation": 20, "cohesion_lambda2": 24, "crystallinity": 28,
            # `active` is a WGSL reserved keyword (naga), hence `active_q` here;
            # the byte offset (32) and the Python field `Tier3MythGpu.active`
            # are unchanged.
            "active_q": 32, "entropy_h": 36, "_pad0": 40, "_pad1": 44,
            "reserved": 48,
        }
        uniform_size, _align, uniform_offsets = layouts["LexiconUniforms"]
        assert uniform_size == UBO_TOTAL_BYTES
        assert uniform_offsets == {
            "globals": GLOBALS_OFFSET,
            "glyphs": GLYPHS_OFFSET,
            "bridges": BRIDGES_OFFSET,
            "myths": MYTHS_OFFSET,
        }

    def test_optional_glyph_lexicon_shader_compiles_when_gpu_available(self) -> None:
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
        assert module is not None
        pipeline = lexicon_renderer.build_lexicon_pipeline(device, "rgba16float")
        assert pipeline["pipeline"] is not None

    def test_trace_record_schema_and_canonical_jsonl(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        cue = _manual_cue()
        record = cue_to_trace_record(cue, step=7, t_s=1.75)
        assert tuple(record.keys()) == TRACE_RECORD_FIELDS
        assert record["step"] == 7
        assert record["t_s"] == approx(1.75)
        assert record["phase"] == "liminal_swap"
        assert record["unblocked"] is False
        assert record["trickster_active"] is True
        assert record["honest_gate_passed"] is True
        assert record["lineage_bloom_active"] is True
        assert record["ember_dim_factor"] == approx(0.62)
        assert record["perceptual_gain"] == approx(1.15)
        assert record["mandala_erosion"] == approx(0.33)
        assert record["ftle"] == approx(0.125)
        assert record["b_param"] == approx(0.31)
        assert record["cbf_min_slack"] == approx(-0.25)
        assert record["cbf_intervened"] is True
        assert record["susceptibility_gain"] == approx(1.4)
        assert record["attractor_xyz"] == approx([0.1, 0.2, 0.3])
        assert (record["n_glyphs"], record["n_bridges"], record["n_myths"]) == (3, 2, 1)
        assert record["sealed_myth_hashes"] == ["f" * 64]

        empty = cue_to_trace_record(DownwardCue(), step=0)
        assert set(empty) == set(TRACE_RECORD_FIELDS)
        assert empty["n_glyphs"] == empty["n_bridges"] == empty["n_myths"] == 0
        assert empty["sealed_myth_hashes"] == []
        assert math.isfinite(empty["ftle"]) and math.isfinite(empty["b_param"])

        path = Path(tmp_path / "glass.trace.jsonl")
        with TraceWriter(path) as writer:
            first = writer.write(cue, step=0, t_s=0.0)
            second = writer.write(
                replace(cue, phase=RitualPhase.EMBER_STILLNESS), t_s=0.25
            )
            assert writer.records == [first, second]
        raw = path.read_bytes()
        assert raw == (
            glass_box.canonical_trace_line(first)
            + glass_box.canonical_trace_line(second)
        )
        for line in raw.splitlines():
            parsed = json.loads(line)
            assert line == glass_box.canonical_trace_line(parsed).rstrip(b"\n")
        assert read_trace_jsonl(path) == [first, second]

        bad = Path(tmp_path / "bad.trace.jsonl")
        bad.write_text("{not-json}\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            read_trace_jsonl(bad)

    def test_summarize_trace_returns_structured_diagnostics(self) -> None:
        records = [
            {
                "phase": "emergence",
                "ftle": 0.01,
                "cbf_intervened": False,
                "cbf_min_slack": 0.5,
                "trickster_active": True,
                "n_glyphs": 3,
                "n_bridges": 2,
                "n_myths": 1,
                "sealed_myth_hashes": ["b", "a"],
            },
            {
                "phase": "liminal_swap",
                "ftle": -0.5,
                "cbf_intervened": True,
                "cbf_min_slack": -0.2,
                "trickster_active": False,
                "n_glyphs": 5,
                "n_bridges": 4,
                "n_myths": 2,
                "sealed_myth_hashes": ["a", "c"],
            },
            {
                "phase": "liminal_swap",
                "ftle": 0.2,
                "cbf_intervened": True,
                "cbf_min_slack": -0.1,
                "trickster_active": True,
                "n_glyphs": 4,
                "n_bridges": 6,
                "n_myths": 1,
                "sealed_myth_hashes": ["c"],
            },
        ]
        summary = summarize_trace(records)
        assert summary["n_steps"] == summary["steps"] == 3
        assert summary["phase_dwell_fractions"]["emergence"] == approx(1 / 3)
        assert summary["phase_dwell_fractions"]["liminal_swap"] == approx(2 / 3)
        assert set(PHASE_NAMES) <= set(summary["phase_dwell_fractions"])
        assert sum(summary["phase_dwell_fractions"].values()) == approx(1.0)
        assert summary["ftle_min"] == approx(-0.5)
        assert summary["ftle_max"] == approx(0.2)
        assert summary["ftle_mean"] == approx((0.01 - 0.5 + 0.2) / 3)
        assert summary["ftle_fraction_in_critical_band"] == approx(1 / 3)
        assert summary["ftle"]["fraction_in_critical_band"] == approx(1 / 3)
        assert summary["cbf_intervention_count"] == 2
        assert summary["cbf_min_slack"] == approx(-0.2)
        assert summary["cbf"]["intervention_count"] == 2
        assert summary["trickster_activation_count"] == 2
        assert (summary["peak_glyphs"], summary["peak_bridges"], summary["peak_myths"]) == (
            5,
            6,
            2,
        )
        assert summary["unique_sealed_myth_hashes"] == ["a", "b", "c"]
        empty = summarize_trace([])
        assert empty["n_steps"] == 0
        assert all(value == 0.0 for value in empty["phase_dwell_fractions"].values())
        assert empty["unique_sealed_myth_hashes"] == []
        assert empty["ftle_min"] == 0.0
        assert empty["cbf_intervention_count"] == 0

    def test_glass_box_scenarios_are_deterministic_and_read_only(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        before = random.getstate()
        cases = (
            ("autopilot", 200),
            ("soloist", 8),
            ("hocket", 8),
            ("drought", 8),
        )
        summaries: dict[str, dict[str, object]] = {}
        records_by_name: dict[str, list[dict[str, object]]] = {}
        for name, steps in cases:
            path_a = Path(tmp_path / f"{name}_a.trace.jsonl")
            path_b = Path(tmp_path / f"{name}_b.trace.jsonl")
            records_a = run_synthetic_scenario(
                name, steps=steps, dt=0.25, trace_path=path_a
            )
            records_b = run_synthetic_scenario(
                name, steps=steps, dt=0.25, trace_path=path_b
            )
            assert len(records_a) == len(records_b) == steps
            assert records_a == records_b
            assert path_a.read_bytes() == path_b.read_bytes()
            assert path_a.read_bytes() == b"".join(
                glass_box.canonical_trace_line(record) for record in records_a
            )
            assert read_trace_jsonl(path_a) == records_a
            assert all(
                set(record) == set(TRACE_RECORD_FIELDS) for record in records_a
            )
            summaries[name] = summarize_trace(records_a)
            records_by_name[name] = records_a
        assert random.getstate() == before

        autopilot = summaries["autopilot"]
        assert autopilot["phase_dwell_fractions"]["emergence"] == approx(1.0)
        assert autopilot["trickster_activation_count"] == 200
        assert autopilot["peak_myths"] == 0
        assert autopilot["peak_bridges"] == 0
        assert autopilot["ftle_min"] < 0.0
        assert records_by_name["autopilot"][-1]["ftle"] < 0.0

        soloist = summaries["soloist"]
        assert soloist["phase_dwell_fractions"]["liminal_swap"] > 0.5
        assert soloist["peak_myths"] == 0
        assert soloist["unique_sealed_myth_hashes"] == []
        assert any(
            record["phase"] == "liminal_swap" and record["unblocked"] is False
            for record in records_by_name["soloist"]
        )

        hocket = summaries["hocket"]
        assert hocket["phase_dwell_fractions"]["emergence"] == approx(1.0)
        assert hocket["peak_bridges"] >= 1
        assert hocket["peak_myths"] >= 1
        assert hocket["cbf_intervention_count"] == 0
        assert set(hocket["unique_sealed_myth_hashes"])
        assert all(record["honest_gate_passed"] for record in records_by_name["hocket"])

        drought = summaries["drought"]
        assert drought["cbf_intervention_count"] == 8
        assert drought["cbf_min_slack"] < 0.0
        assert drought["peak_myths"] == 0
        assert drought["unique_sealed_myth_hashes"] == []
        assert all(
            record["cbf_intervened"] is True
            and record["honest_gate_passed"] is False
            and record["unblocked"] is False
            for record in records_by_name["drought"]
        )

    def test_glass_box_cli_entry_point(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        with capture_output() as capsys:
            path = Path(tmp_path / "cli.trace.jsonl")
            code = main(
                [
                    "--scenario",
                    "hocket",
                    "--steps",
                    "4",
                    "--dt",
                    "0.25",
                    "--trace",
                    str(path),
                ]
            )
            assert code == 0
            assert len(read_trace_jsonl(path)) == 4
            printed = json.loads(capsys.readouterr().out)
            assert printed["n_steps"] == 4
            assert printed["peak_glyphs"] == 7
            bad = main(
                [
                    "--scenario",
                    "not-a-scenario",
                    "--steps",
                    "1",
                    "--dt",
                    "0.25",
                    "--trace",
                    str(tmp_path / "bad.trace.jsonl"),
                ]
            )
            assert bad == 2
            parser = glass_box.build_parser()
            args = parser.parse_args(["hocket", str(tmp_path / "positional.trace.jsonl")])
            assert args.scenario_pos == "hocket"
            assert args.trace_pos == str(tmp_path / "positional.trace.jsonl")


if __name__ == "__main__":
    unittest.main()
