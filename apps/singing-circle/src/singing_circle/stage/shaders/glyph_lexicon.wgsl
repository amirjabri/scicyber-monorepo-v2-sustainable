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
    active: f32,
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
    if (myth.active < 0.5) {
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
                * strength * max(0.0, myth.active);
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


