// Pass 3: additive HDR spores, horizon ring, seat orbs, Trickster and weakest cut.
struct U {
    u0: vec4<f32>, u1: vec4<f32>, u2: vec4<f32>, u3: vec4<f32>,
    u4: vec4<f32>, u5: vec4<f32>, u6: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> seats: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> score_steps: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> spores: array<vec4<f32>>;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec3<f32>,
};

fn palette(id: f32) -> vec3<f32> {
    if (id < 0.5) { return vec3<f32>(0.88, 0.44, 0.29); }
    if (id < 1.5) { return vec3<f32>(0.33, 0.84, 0.83); }
    return vec3<f32>(0.86, 0.65, 0.26);
}

@vertex
fn spore_vs(
    @builtin(vertex_index) vertex: u32,
    @builtin(instance_index) instance: u32,
) -> VOut {
    let sp = spores[instance];
    let seat = instance % 7u;
    let palette_id = seats[seat].y;
    let stretch = 1.0 + 2.0 * clamp(length(sp.zw) * 40.0, 0.0, 1.0);
    var offsets = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0)
    );
    let aspect = u.u0.z / max(1.0, u.u0.w);
    let center = vec2<f32>(sp.x * 2.0 - 1.0, sp.y * 2.0 - 1.0) * vec2<f32>(aspect, 1.0);
    let size = 0.004 + 0.002 * sp.w;
    let offset = offsets[vertex] * vec2<f32>(size, size * stretch);
    var out: VOut;
    out.pos = vec4<f32>(center + offset, 0.0, 1.0);
    out.color = palette(palette_id) * (0.5 + 0.5 * sp.w);
    return out;
}

@fragment
fn spore_fs(in: VOut) -> @location(0) vec4<f32> {
    let glow = in.color * 0.6 * (1.0 + u.u4.w);
    return vec4<f32>(glow, 1.0);
}

@vertex
fn full_vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    var corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0)
    );
    return vec4<f32>(corners[index], 0.0, 1.0);
}

fn orb(uv: vec2<f32>, center: vec2<f32>, radius: f32) -> f32 {
    return 1.0 - smoothstep(radius * 0.4, radius, distance(uv, center));
}

fn seat_point(index: f32) -> vec2<f32> {
    let angle = -1.5707963 + index * 0.8976 + u.u0.x * 0.02;
    return vec2<f32>(cos(angle), sin(angle)) * 0.78;
}

@fragment
fn full_fs(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let hdr_dims = max(u.u0.zw * u.u6.w, vec2<f32>(1.0, 1.0));
    let uv = vec2<f32>(frag.x / hdr_dims.x, frag.y / hdr_dims.y) * 2.0 - 1.0;
    let aspect = u.u0.z / max(1.0, u.u0.w);
    let p = uv * vec2<f32>(aspect, 1.0);
    var color = vec3<f32>(0.0);
    let ring = abs(length(p) - 0.78);
    color = color + vec3<f32>(0.16, 0.22, 0.3) * (1.0 - smoothstep(0.0, 0.01, ring));
    for (var seat = 0; seat < 7; seat = seat + 1) {
        let center = seat_point(f32(seat));
        let palette_id = seats[seat].y;
        let connected = seats[seat].x;
        color = color + palette(palette_id) * orb(p, center, 0.035) * (0.25 + 0.5 * connected);
    }
    let trickster = vec2<f32>(cos(0.5), sin(0.5)) * 0.78;
    let diamond = abs(p.x - trickster.x) + abs(p.y - trickster.y);
    color = color + vec3<f32>(0.66, 0.46, 1.0) * (1.0 - smoothstep(0.0, 0.05, diamond)) * (0.4 + u.u6.x);
    let valid = step(0.0, seats[7].x) * step(0.0, seats[7].y);
    let a = seat_point(seats[7].x);
    let b = seat_point(seats[7].y);
    let mid = (a + b) * 0.5 + vec2<f32>(-(b.y - a.y), b.x - a.x) * 0.22;
    var arc = 9.0;
    for (var step_index = 0; step_index < 8; step_index = step_index + 1) {
        let t = f32(step_index) / 7.0;
        let q = mix(mix(a, mid, t), mix(mid, b, t), t);
        arc = min(arc, distance(p, q));
    }
    color = color + vec3<f32>(0.8, 0.55, 0.2) * (1.0 - smoothstep(0.0, 0.02, arc)) * seats[7].z * valid;
    return vec4<f32>(color, 1.0);
}
