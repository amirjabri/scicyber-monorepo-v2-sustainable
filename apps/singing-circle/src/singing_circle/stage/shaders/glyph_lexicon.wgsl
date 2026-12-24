// Phase 4: analytic Glyph Lexicon SDF pass (2,880-byte lexicon UBO).
// Layout parity: LexiconGlobals 64 B; Tier1GlyphGpu[16] 768 B;
// Tier2BridgeGpu[32] 1,536 B; Tier3MythGpu[8] 512 B.
struct LexiconGlobals {
    // time_s, disc_radius, ember_dim_factor, perceptual_gain
    timing: vec4<f32>,
    // mandala_erosion, cbf_min_slack, ftle, b_param
    dynamics: vec4<f32>,
    // n_glyphs, n_bridges, n_myths, flags bitmask
    counts: vec4<f32>,
    // phase, swap_from, swap_to, distill_generation
    phase_swap: vec4<f32>,
};

struct Tier1GlyphGpu {
    pos_xy: vec2<f32>,
    base_radius: f32,
    fold_p: f32,
    chirality: f32,
    radial_freq: f32,
    prosody_curve: f32,
    crystallinity: f32,
    env_filigree: f32,
    vitality_q: f32,
    generation: f32,
    anchor_seat: f32,
};

struct Tier2BridgeGpu {
    src_xy: vec2<f32>,
    dst_xy: vec2<f32>,
    weight: f32,
    strand_count: f32,
    echo_lag_s: f32,
    twist_rate: f32,
    contracted_factor: f32,
    generations_reinforced: f32,
    _pad0: f32,
    _pad1: f32,
};

struct Tier3MythGpu {
    centroid_xy: vec2<f32>,
    radius: f32,
    vertex_count: f32,
    winding_q: f32,
    generation: f32,
    cohesion_lambda2: f32,
    crystallinity: f32,
    // NOTE: `active` is a WGSL reserved keyword (naga rejects it as an
    // identifier), so the field is spelled `active_q` here.  Same offset
    // (byte 32) and same f32 value as the Python `Tier3MythGpu.active`.
    active_q: f32,
    entropy_h: f32,
    _pad0: f32,
    _pad1: f32,
    reserved: vec4<f32>,
};

struct LexiconUniforms {
    globals: LexiconGlobals,
    glyphs: array<Tier1GlyphGpu, 16>,
    bridges: array<Tier2BridgeGpu, 32>,
    myths: array<Tier3MythGpu, 8>,
};

@group(0) @binding(0) var<uniform> lexicon: LexiconUniforms;

const TAU: f32 = 6.28318530718;

fn flag_set(flags: u32, bit: u32) -> bool {
    return (flags & bit) != 0u;
}

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 345.45));
    let r = q + dot(q, q + vec2<f32>(34.345, 34.345));
    return fract(r.x * r.y);
}

fn seat_point(seat: f32) -> vec2<f32> {
    let angle = -1.5707963 + seat * 0.8976;
    return vec2<f32>(cos(angle), sin(angle)) * 0.78;
}

fn phase_seat_color(seat: f32) -> vec3<f32> {
    let h = fract(seat * 0.19 + 0.08);
    return 0.45 + 0.55 * vec3<f32>(
        cos(TAU * h),
        cos(TAU * (h + 0.333)),
        cos(TAU * (h + 0.666))
    );
}

// Tier 3: star-polygon myth halo with concentric generational rings and a dim
// ancestral lineage_bloom_active glow.
fn sd_tier3_myth(p: vec2<f32>, myth: Tier3MythGpu) -> f32 {
    if (myth.active_q < 0.5) {
        return 8.0;
    }
    let local = p - myth.centroid_xy;
    let radius = length(local);
    let angle = atan2(local.y, local.x);
    let vertices = max(3.0, myth.vertex_count);
    let winding = max(1.0, myth.winding_q);
    let base = max(1.0e-3, myth.radius);
    let star = 1.0 + 0.24 * cos(angle * vertices * winding + myth.generation * 0.47);
    let boundary = abs(radius - base * star);
    let ring_phase = radius * (8.0 + 2.0 * fract(myth.generation * 0.17))
        - myth.generation * 0.31;
    let ring = abs(fract(ring_phase) - 0.5) / (8.0 + 2.0 * fract(myth.generation * 0.17));
    let lineage = select(0.0, 0.035, flag_set(
        u32(lexicon.globals.counts.w + 0.5), 8u
    ));
    let crisp = clamp(myth.crystallinity, 0.0, 1.0);
    let line = boundary - (0.008 + 0.012 * (1.0 - crisp));
    return min(line, ring * 0.55 - 0.004) - lineage;
}

// Tier 2: multi-strand hocketing helices with directional echo pulses gliding
// along echo_lag_s.
fn sd_tier2_braid(p: vec2<f32>, bridge: Tier2BridgeGpu) -> f32 {
    if (bridge.weight <= 1.0e-5) {
        return 8.0;
    }
    let a = bridge.src_xy;
    let b = bridge.dst_xy;
    let ab = b - a;
    let span = max(length(ab), 1.0e-4);
    let dir = ab / span;
    let normal = vec2<f32>(-dir.y, dir.x);
    let rel = p - a;
    let along = clamp(dot(rel, dir) / span, 0.0, 1.0);
    let base = a + dir * span * along;
    let across = dot(p - base, normal);
    let strands = clamp(bridge.strand_count, 1.0, 4.0);
    let time_s = lexicon.globals.timing.x;
    var distance: f32 = 1.0e6;
    for (var strand = 0u; strand < 4u; strand = strand + 1u) {
        let fi = f32(strand);
        if (fi < strands) {
            let spread = (fi - 0.5 * (strands - 1.0)) * 0.085 / max(1.0, strands);
            let wave = sin(
                along * span * 8.0 + time_s * bridge.twist_rate * 1.7
                + fi * 1.5707963
            ) * 0.028 / max(1.0, strands);
            distance = min(distance, abs(across - (spread + wave)));
        }
    }
    let pulse_coord = fract(along - time_s * 0.31 - bridge.echo_lag_s * 0.27 + 1.0);
    let pulse = 1.0 - smoothstep(0.0, 0.12, min(pulse_coord, 1.0 - pulse_coord));
    let width = 0.007 + 0.011 * bridge.weight;
    let contraction = clamp(bridge.contracted_factor, 0.5, 1.0);
    let generation = clamp(bridge.generations_reinforced * 0.02, 0.0, 0.08);
    return distance - width * (0.75 + 0.25 * contraction) - pulse * 0.012 - generation;
}

// Tier 1: polar morpheme rosette driven by fold_p, chirality, radial_freq,
// prosody_curve, env_filigree serrations, and crystallinity.
fn sd_tier1_glyph(p: vec2<f32>, glyph: Tier1GlyphGpu) -> f32 {
    let local = p - glyph.pos_xy;
    let radius = length(local);
    let angle = atan2(local.y, local.x);
    let folds = max(1.0, glyph.radial_freq);
    let chirality = select(-1.0, 1.0, glyph.chirality >= 0.0);
    let prosody = glyph.prosody_curve;
    let fold = 1.0 + 0.18 * sin(
        angle * folds * (2.0 + 1.5 * abs(prosody))
        + glyph.fold_p * TAU
        + chirality * 0.65
    );
    let serration = 1.0 + glyph.env_filigree * 0.09 * sin(
        angle * 29.0 + glyph.fold_p * 19.0
    );
    let vitality = clamp(glyph.vitality_q, 0.0, 1.0);
    let rose = glyph.base_radius * fold * serration * (0.72 + 0.28 * vitality);
    let crystal = clamp(glyph.crystallinity, 0.0, 1.0);
    let crisp = mix(0.042, 0.007, crystal);
    let liquid = (1.0 - crystal) * 0.022 * sin(
        angle * 3.0 + lexicon.globals.timing.x * 1.3 + glyph.anchor_seat
    );
    let body = radius - rose + liquid;
    let rim = abs(body) - crisp;
    let inner = abs(radius - rose * 0.52) - crisp * 0.85;
    return min(rim, inner) + (1.0 - crystal) * 0.012;
}

// Sacred Unmaking: spore dissolve driven by mandala_erosion.
fn eval_unmaking_spores(p: vec2<f32>, erosion: f32) -> f32 {
    let eroded = clamp(erosion, 0.0, 1.0);
    if (eroded <= 1.0e-4) {
        return 0.0;
    }
    let grid = p * 24.0;
    let cell = floor(grid);
    let jitter = vec2<f32>(
        hash21(cell),
        hash21(cell + vec2<f32>(17.0, 31.0))
    );
    let local = fract(grid) - jitter;
    let seed = hash21(cell + vec2<f32>(3.0, 7.0));
    let dissolve = smoothstep(eroded * 0.85, eroded * 0.85 + 0.35, seed);
    let spore = 1.0 - smoothstep(0.035, 0.17, length(local));
    let drift = 0.65 + 0.35 * sin(
        lexicon.globals.timing.x * 1.1 + seed * TAU
    );
    return spore * dissolve * eroded * drift;
}

fn atmosphere(p: vec2<f32>, phase: f32, flags: u32, ember: f32, gain: f32, time_s: f32) -> vec3<f32> {
    let base = vec3<f32>(0.015, 0.022, 0.038);
    var color = base * (0.65 + 0.45 * clamp(gain, 0.0, 2.0));
    // EMBER_STILLNESS (phase code 4): volcanic dimming and low ember glow.
    let stillness = select(0.0, 1.0, (abs(phase - 4.0) < 0.5));
    let ember_glow = vec3<f32>(0.24, 0.08, 0.035) * (
        0.55 + 0.45 * sin(time_s * 0.9 + length(p) * 3.0)
    );
    color = mix(color, color * vec3<f32>(0.38, 0.29, 0.25) + ember_glow * 0.22, stillness * (0.45 + 0.55 * ember));
    // LIMINAL_SWAP (phase code 2): handoff arc between swapped seats.
    let swap_from = lexicon.globals.phase_swap.y;
    let swap_to = lexicon.globals.phase_swap.z;
    let liminal = select(0.0, 1.0, (abs(phase - 2.0) < 0.5));
    if (swap_from >= 0.0 && swap_to >= 0.0 && liminal > 0.5) {
        let a = seat_point(swap_from);
        let b = seat_point(swap_to);
        let mid = (a + b) * 0.5 + vec2<f32>(-(b.y - a.y), b.x - a.x) * 0.26;
        var arc: f32 = 9.0;
        for (var index = 0; index < 8; index = index + 1) {
            let t = f32(index) / 7.0;
            let q = mix(mix(a, mid, t), mix(mid, b, t), t);
            arc = min(arc, length(p - q));
        }
        let arc_glow = 1.0 - smoothstep(0.0, 0.018, arc);
        color = color + vec3<f32>(0.86, 0.58, 0.21) * arc_glow * (0.55 + 0.25 * sin(time_s * 2.0));
    }
    // DT-CBF rim: crimson-amber pulse on intervention or low slack.
    let slack = lexicon.globals.dynamics.y;
    let cbf_alert = select(0.0, 1.0, (flag_set(flags, 1u) || slack < 0.02));
    if (cbf_alert > 0.5) {
        let rim = abs(length(p) - 1.02);
        let pulse = 0.65 + 0.35 * sin(time_s * 5.0);
        let rim_color = mix(vec3<f32>(0.95, 0.12, 0.06), vec3<f32>(1.0, 0.62, 0.15), 0.35 + 0.25 * sin(time_s));
        color = color + rim_color * (1.0 - smoothstep(0.0, 0.045, rim)) * pulse * 0.85;
    }
    return color;
}

// ---------------------------------------------------------------------------
// Phase 1: 5-stroke procedural SDF vocabulary + epistemic honesty modulation
// + mirror-curve unity ring.  These helpers are reached only from
// `render_projection`, i.e. when FLAG_PROJECTION_MODE (bit 32) is set in
// `counts.w`; V1 Daykeeper cues never set that bit, so the V1 path below is
// untouched.
// ---------------------------------------------------------------------------

fn sd_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}

fn sd_dot(p: vec2<f32>, r: f32) -> f32 {
    return length(p) - r;
}

fn sd_cross(p: vec2<f32>, arm: f32) -> f32 {
    let d1 = sd_segment(p, vec2<f32>(-arm, 0.0), vec2<f32>(arm, 0.0));
    let d2 = sd_segment(p, vec2<f32>(0.0, -arm), vec2<f32>(0.0, arm));
    return min(d1, d2);
}

fn sd_chevron(p: vec2<f32>, w: f32, h: f32) -> f32 {
    let q = vec2<f32>(abs(p.x), p.y);
    return sd_segment(q, vec2<f32>(0.0, h), vec2<f32>(w, -h));
}

fn sd_arc(p: vec2<f32>, sc: vec2<f32>, ra: f32) -> f32 {
    // sc = vec2(sin(aperture), cos(aperture)), symmetric about +Y.
    let q = vec2<f32>(abs(p.x), p.y);
    if (sc.y * q.x > sc.x * q.y) {
        return length(q - sc * ra);
    }
    return abs(length(q) - ra);
}

// Base glyph (5-bit recipe from the canonical glyph_seed) + fusion
// determinatives. domain_kind: 1 = source (west crescent), 2 = target (east
// crescent), 3 = falsifier (diamond); flags: 1 = anchor, 2 = contested
// satellite dot, 4 = falsified slash.
fn sd_composed_glyph(
    p: vec2<f32>,
    radius: f32,
    seed: f32,
    domain_kind: f32,
    flags: f32,
) -> f32 {
    let q = p / max(radius, 1e-4);
    let bit_code = u32(floor(clamp(seed, 0.0, 0.9999) * 31.0)) + 1u;
    var d = 1e5;

    if ((bit_code & 1u) != 0u) {
        d = min(d, sd_segment(q, vec2<f32>(0.0, -0.75), vec2<f32>(0.0, 0.75)));
    }
    if ((bit_code & 2u) != 0u) {
        d = min(d, sd_cross(q, 0.55));
    }
    if ((bit_code & 4u) != 0u) {
        d = min(d, sd_chevron(q, 0.62, 0.45));
    }
    if ((bit_code & 8u) != 0u) {
        d = min(d, sd_dot(q, 0.18));
    }
    if ((bit_code & 16u) != 0u) {
        d = min(d, sd_arc(q, vec2<f32>(0.866, 0.5), 0.72));
    }

    let dk = u32(round(domain_kind));
    if (dk == 1u) {
        d = min(d, sd_arc(vec2<f32>(q.y, -q.x), vec2<f32>(0.7071, 0.7071), 0.98));
    } else if (dk == 2u) {
        d = min(d, sd_arc(vec2<f32>(q.y, q.x), vec2<f32>(0.7071, 0.7071), 0.98));
    } else if (dk == 3u) {
        let m = abs(q.x) + abs(q.y);
        d = min(d, abs(m - 1.05) * 0.7071);
    }

    let fl = u32(round(flags));
    if ((fl & 4u) != 0u) {
        d = min(d, sd_segment(q, vec2<f32>(-0.95, -0.95), vec2<f32>(0.95, 0.95)));
    }
    if ((fl & 2u) != 0u) {
        d = min(d, sd_dot(q - vec2<f32>(0.0, 1.15), 0.14));
    }
    return d * radius;
}

// Epistemic honesty fragment mask: high solidity -> unbroken crisp stroke;
// GL-HONEST-06 FAIL (solidity <= 0.25, jitter ~ 1.0) -> dim translucent dashed
// wireframe.
fn epistemic_stroke_alpha(
    dist: f32,
    stroke_w: f32,
    local_p: vec2<f32>,
    solidity: f32,
    jitter_amp: f32,
) -> f32 {
    let edge = 1.0 - smoothstep(stroke_w * 0.6, stroke_w * 1.4, abs(dist));
    let theta = atan2(local_p.y, local_p.x);
    let dash_gate = step(jitter_amp * 0.62, fract(theta * 2.8648 + 0.5));
    let continuity = mix(1.0, dash_gate, smoothstep(0.15, 0.85, jitter_amp));
    return edge * continuity * clamp(solidity, 0.12, 1.0);
}

// Lightweight mirror-curve unity ring: component_count <= 1.0 -> single
// unbroken weave ring; > 1.0 -> physically segmented arcs.
fn mirror_weave_ring_alpha(
    p: vec2<f32>,
    ring_r: f32,
    component_count: f32,
    phase_rad: f32,
) -> f32 {
    let rad_dist = abs(length(p) - ring_r);
    let band = 1.0 - smoothstep(0.004, 0.012, rad_dist);
    if (component_count <= 1.01) {
        return band;
    }
    let segs = clamp(round(component_count), 2.0, 8.0);
    let ang = atan2(p.y, p.x) + phase_rad;
    let frac = fract((ang / 6.2831853 + 1.0) * segs);
    let gap = smoothstep(0.08, 0.14, frac) * (1.0 - smoothstep(0.86, 0.92, frac));
    return band * gap;
}

// Phase-1 projection renderer (reached only when counts.w has bit 32 set).
// Globals bindings live in `lexicon_uniforms.py::PROJECTION_GLOBAL_BINDINGS`;
// per-slot words follow docs/LEXICON_UBO_SPEC.md: glyph/bridge v0..v2 in the
// existing 12-float slots, myth v0..v3 in the existing 16-float slots.  All
// runtime indices/counts are clamped to the struct array bounds.
fn render_projection(p: vec2<f32>) -> vec3<f32> {
    let globals = lexicon.globals;
    let time_s = globals.timing.x;
    let mean_solidity = clamp(globals.timing.y, 0.0, 1.0);
    let global_jitter = clamp(globals.timing.z, 0.0, 1.0);
    let honest_ratio = clamp(globals.timing.w, 0.0, 1.0);
    let mean_contraction = clamp(globals.dynamics.x, 0.0, 1.0);
    let kula_ratio = clamp(globals.dynamics.y, 0.0, 1.0);
    let epoch_progress = clamp(globals.dynamics.z, 0.0, 1.0);
    let steering_l1 = clamp(globals.dynamics.w, 0.0, 1.0);
    let glyph_count = min(u32(clamp(globals.counts.x, 0.0, 16.0)), 16u);
    let bridge_count = min(u32(clamp(globals.counts.y, 0.0, 32.0)), 32u);
    let myth_count = min(u32(clamp(globals.counts.z, 0.0, 8.0)), 8u);
    let flags = u32(globals.counts.w + 0.5);
    let ritual_phase = globals.phase_swap.x;
    let regime = globals.phase_swap.y;
    let kuramoto = clamp(globals.phase_swap.z, 0.0, 1.0);
    let steering_l2 = clamp(globals.phase_swap.w, 0.0, 1.0);

    var color = vec3<f32>(0.016, 0.024, 0.040) * (0.70 + 0.35 * honest_ratio);
    let hush = select(0.0, 1.0, flag_set(flags, 64u));
    color = mix(color, color * vec3<f32>(0.55, 0.52, 0.62), 0.45 * hush);

    // Myth slot 0: active envelope -> mirror-curve unity ring (v0.z = outer
    // radius, v3.z = mirror component count).
    if (myth_count > 0u) {
        let envelope = lexicon.myths[0];
        let ring_r = max(envelope.radius, 1.0e-3);
        let weave_components = max(envelope.reserved.z, 0.0);
        let unity = mirror_weave_ring_alpha(
            p, ring_r, weave_components, ritual_phase * 0.35 + time_s * 0.05
        );
        let unity_palette = mix(
            vec3<f32>(0.72, 0.30, 0.22),
            vec3<f32>(0.30, 0.62, 0.92),
            kula_ratio
        );
        color = color + unity_palette * unity * (0.35 + 0.45 * kula_ratio);
    }

    // Myth slots 1..7: surviving ClayTablet lineage rings.
    for (var m = 1u; m < 8u; m = m + 1u) {
        if (m < myth_count) {
            let epoch = lexicon.myths[m];
            let radial = length(p - epoch.centroid_xy);
            let outer = max(epoch.radius, 1.0e-3);
            let inner = max(epoch.vertex_count, 1.0e-4);
            let shell_out = 1.0 - smoothstep(0.0, 0.012, abs(radial - outer));
            let shell_in = 1.0 - smoothstep(0.0, 0.010, abs(radial - inner));
            let survival = clamp(epoch.cohesion_lambda2, 0.0, 1.0);
            let erosion = clamp(epoch.crystallinity, 0.0, 1.0);
            let age = clamp(epoch._pad1, 0.0, 1.0);
            let palette = mix(
                vec3<f32>(0.42, 0.30, 0.62),
                vec3<f32>(0.66, 0.52, 0.30),
                age
            );
            color = color + palette * (shell_out * 0.55 + shell_in * 0.30)
                * (0.30 + 0.60 * survival) * (1.0 - 0.45 * erosion);
        }
    }

    // Typed directed bridges (v0.x/v0.y = src/dst slot, v0.z = weight,
    // v0.w = kind; v1.x = solidity; v2.z = jitter, v2.w = bridge flags).
    for (var b = 0u; b < 32u; b = b + 1u) {
        if (b < bridge_count) {
            let bridge = lexicon.bridges[b];
            let src_slot = min(u32(round(clamp(bridge.src_xy.x, 0.0, 15.0))), 15u);
            let dst_slot = min(u32(round(clamp(bridge.src_xy.y, 0.0, 15.0))), 15u);
            let weight = clamp(bridge.dst_xy.x, 0.0, 1.0);
            let kind = min(u32(round(clamp(bridge.dst_xy.y, 0.0, 4.0))), 4u);
            let solidity = clamp(bridge.weight, 0.0, 1.0);
            let jitter = clamp(bridge._pad0, 0.0, 1.0);
            let bridge_flags = u32(round(clamp(bridge._pad1, 0.0, 15.0)));
            let curvature = clamp(bridge.twist_rate, -1.0, 1.0);
            if (src_slot < glyph_count && dst_slot < glyph_count) {
                let a = lexicon.glyphs[src_slot].pos_xy;
                let c = lexicon.glyphs[dst_slot].pos_xy;
                let bend = (a + c) * 0.5
                    + vec2<f32>(-(c.y - a.y), c.x - a.x) * (0.18 * curvature);
                let dist = min(sd_segment(p, a, bend), sd_segment(p, bend, c));
                let alpha = epistemic_stroke_alpha(
                    dist, 0.014 + 0.010 * weight, p - (a + c) * 0.5, solidity, jitter
                );
                var palette = vec3<f32>(0.24, 0.70, 0.78);
                if (kind == 2u) {
                    palette = vec3<f32>(0.62, 0.72, 0.92);
                } else if (kind == 3u) {
                    palette = vec3<f32>(0.95, 0.28, 0.18);
                } else if (kind == 4u) {
                    palette = vec3<f32>(0.86, 0.66, 0.28);
                }
                if (flag_set(bridge_flags, 1u)) {
                    palette = vec3<f32>(1.0, 0.80, 0.30);
                }
                color = color + palette * alpha * (0.25 + 0.75 * weight);
            }
        }
    }

    // 5-stroke composed glyphs (v0.z = radius, v0.w = domain kind, v1.x =
    // solidity, v1.w = glyph seed, v2.x = honest_passed, v2.y = depth_norm,
    // v2.w = flags) with epistemic honesty fragmentation.
    for (var g = 0u; g < 16u; g = g + 1u) {
        if (g < glyph_count) {
            let glyph = lexicon.glyphs[g];
            let local = p - glyph.pos_xy;
            let radius = max(glyph.base_radius, 1.0e-3);
            let domain_kind = glyph.fold_p;
            let solidity = clamp(glyph.chirality, 0.0, 1.0);
            let jitter = clamp(1.0 - solidity, 0.0, 1.0);
            let glyph_flags = u32(round(clamp(glyph.anchor_seat, 0.0, 15.0)));
            let d = sd_composed_glyph(
                local, radius, glyph.crystallinity, domain_kind, glyph.anchor_seat
            );
            let alpha = epistemic_stroke_alpha(d, 0.013, local, solidity, jitter);
            var palette = vec3<f32>(0.86, 0.58, 0.30);
            if (domain_kind > 1.5 && domain_kind < 2.5) {
                palette = vec3<f32>(0.34, 0.68, 0.88);
            } else if (domain_kind > 2.5) {
                palette = vec3<f32>(0.72, 0.52, 0.95);
            }
            if (flag_set(glyph_flags, 4u)) {
                palette = vec3<f32>(0.92, 0.30, 0.26);
            }
            let depth = clamp(glyph.vitality_q, 0.0, 1.0);
            color = color + palette * alpha * (0.55 + 0.45 * depth);
        }
    }

    // Sacred Unmaking dust drifts with epoch progress.
    let spores = eval_unmaking_spores(p, clamp(0.35 * epoch_progress, 0.0, 1.0));
    color = color + vec3<f32>(0.28, 0.44, 0.20) * spores
        * (0.55 + 0.35 * sin(time_s * 1.7));

    // Global epistemic dimming: solidity brightens, jitter/contraction dim.
    color = color * (0.72 + 0.28 * mean_solidity) * (1.0 - 0.18 * global_jitter);
    color = color * (0.85 + 0.15 * kuramoto) * (1.0 - 0.10 * steering_l1)
        * (1.0 - 0.08 * steering_l2) * (1.0 - 0.06 * mean_contraction);
    color = color * (0.90 + 0.10 * cos(regime * 1.7));
    return max(vec3<f32>(0.0), color);
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    var corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0)
    );
    return vec4<f32>(corners[index], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let globals = lexicon.globals;
    let time_s = globals.timing.x;
    let disc_radius = max(abs(globals.timing.y), 1.0e-4);
    let ember = clamp(globals.timing.z, 0.0, 1.0);
    let gain = max(0.0, globals.timing.w);
    let erosion = clamp(globals.dynamics.x, 0.0, 1.0);
    let phase = globals.phase_swap.x;
    let flags = u32(globals.counts.w + 0.5);
    let aspect = 16.0 / 9.0;
    let uv = (frag.xy - vec2<f32>(640.0, 360.0)) / vec2<f32>(360.0, 360.0);
    let p = vec2<f32>(uv.x * aspect, uv.y) / disc_radius;

    // Phase-1 projection path: same centred, aspect-corrected disc coordinate
    // at unit disc radius.  Bit 32 of counts.w is never set by the V1
    // `pack_lexicon_ubo`, so the V1 Daykeeper render below is untouched.
    let proj_flags = u32(globals.counts.w + 0.5);
    if (flag_set(proj_flags, 32u)) {
        let p_proj = vec2<f32>(uv.x * aspect, uv.y);
        let proj_vignette = clamp(1.0 - 0.28 * dot(uv, uv), 0.35, 1.0);
        return vec4<f32>(
            max(vec3<f32>(0.0), render_projection(p_proj) * proj_vignette), 1.0
        );
    }

    var color = atmosphere(p, phase, flags, ember, gain, time_s);

    // Back-to-front: Tier-3 myth halos, Tier-2 braids, Tier-1 rosettes, spores.
    let myth_count = u32(clamp(globals.counts.z, 0.0, 8.0));
    for (var myth_index = 0u; myth_index < 8u; myth_index = myth_index + 1u) {
        if (myth_index < myth_count) {
            let myth = lexicon.myths[myth_index];
            let d = sd_tier3_myth(p, myth);
            let crisp = clamp(myth.crystallinity, 0.0, 1.0);
            let glow = 1.0 - smoothstep(0.0, 0.028 + 0.015 * (1.0 - crisp), abs(d));
            let halo = 1.0 - smoothstep(0.0, 0.12, abs(d));
            let palette = vec3<f32>(0.55, 0.34, 0.92)
                + vec3<f32>(0.30, 0.10, 0.15) * fract(myth.generation * 0.2);
            let strength = 0.25 + 0.45 * clamp(myth.cohesion_lambda2, 0.0, 1.0)
                + 0.20 * clamp(myth.entropy_h, 0.0, 1.0);
            color = color + palette * (glow * 0.8 + halo * 0.22)
                * strength * max(0.0, myth.active_q);
            if (flag_set(flags, 8u)) {
                color = color + vec3<f32>(0.14, 0.09, 0.22) * halo * 0.28;
            }
        }
    }
    let bridge_count = u32(clamp(globals.counts.y, 0.0, 32.0));
    for (var bridge_index = 0u; bridge_index < 32u; bridge_index = bridge_index + 1u) {
        if (bridge_index < bridge_count) {
            let bridge = lexicon.bridges[bridge_index];
            let d = sd_tier2_braid(p, bridge);
            let core = 1.0 - smoothstep(0.0, 0.010 + 0.020 * bridge.weight, abs(d));
            let halo = 1.0 - smoothstep(0.0, 0.075, abs(d));
            let pulse = 0.65 + 0.35 * sin(time_s * 2.0 - bridge.echo_lag_s * 3.0);
            let braid_color = vec3<f32>(0.22, 0.70, 0.76) * (0.55 + 0.45 * pulse);
            color = color + braid_color * (core * 0.72 + halo * 0.18)
                * (0.35 + 0.65 * bridge.weight);
        }
    }
    let glyph_count = u32(clamp(globals.counts.x, 0.0, 16.0));
    for (var glyph_index = 0u; glyph_index < 16u; glyph_index = glyph_index + 1u) {
        if (glyph_index < glyph_count) {
            let glyph = lexicon.glyphs[glyph_index];
            let d = sd_tier1_glyph(p, glyph);
            let crisp = clamp(glyph.crystallinity, 0.0, 1.0);
            let rim_width = mix(0.038, 0.010, crisp);
            let rim = 1.0 - smoothstep(0.0, rim_width, abs(d));
            let fill = 1.0 - smoothstep(0.0, rim_width * 2.4, d);
            let palette = phase_seat_color(glyph.anchor_seat);
            let sheen = 0.42 + 0.58 * clamp(glyph.vitality_q, 0.0, 1.0);
            color = color + palette * (rim * 0.72 + fill * 0.16) * sheen;
        }
    }
    let spores = eval_unmaking_spores(p, erosion);
    color = color + vec3<f32>(0.28, 0.44, 0.20) * spores
        * (0.65 + 0.35 * sin(time_s * 1.7));

    let stillness = select(0.0, 1.0, (abs(phase - 4.0) < 0.5));
    let ember_blend = clamp(ember * (0.22 + 0.48 * stillness), 0.0, 1.0);
    color = mix(color, color * vec3<f32>(0.72, 0.58, 0.46), ember_blend);
    color = color * (0.78 + 0.22 * clamp(gain, 0.0, 2.0));
    let vignette = clamp(1.0 - 0.28 * dot(uv, uv), 0.35, 1.0);
    color = max(vec3<f32>(0.0), color * vignette);
    return vec4<f32>(color, 1.0);
}


