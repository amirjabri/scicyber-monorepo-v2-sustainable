// Pass 2: HDR 3D KIFS raymarcher with live kené corridors and ancestor ROM.
struct U {
    u0: vec4<f32>, u1: vec4<f32>, u2: vec4<f32>, u3: vec4<f32>,
    u4: vec4<f32>, u5: vec4<f32>, u6: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var ancestor: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> seats: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> score_steps: array<vec4<f32>>;
@group(0) @binding(4) var kene_tex: texture_2d<f32>;
@group(0) @binding(5) var kene_sampler: sampler;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VOut {
    var corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0)
    );
    var out: VOut;
    out.pos = vec4<f32>(corners[index], 0.0, 1.0);
    out.uv = corners[index] * 0.5 + 0.5;
    return out;
}

fn rot(a: f32) -> mat2x2<f32> {
    let s = sin(a);
    let c = cos(a);
    return mat2x2<f32>(c, -s, s, c);
}

fn fold_dihedral(z_in: vec3<f32>, folds: f32) -> vec3<f32> {
    // WGSL function parameters are immutable and swizzles are not assignable,
    // so fold a local copy component-by-component (identical math).
    var z = z_in;
    if (folds < 3.0) {
        z.x = abs(z.x);
    } else if (folds < 5.0) {
        z.x = abs(z.x);
        z.y = abs(z.y);
    } else if (folds < 9.0) {
        z.x = abs(z.x);
        z.y = abs(z.y);
        let rxz = rot(0.785398) * vec2<f32>(z.x, z.z);
        z.x = rxz.x;
        z.z = rxz.y;
    } else {
        z = abs(z);
        let rxz = rot(0.523599) * vec2<f32>(z.x, z.z);
        z.x = rxz.x;
        z.z = rxz.y;
    }
    return z;
}

fn distance_estimate(p: vec3<f32>, folds: f32, depth: f32) -> f32 {
    var z = p;
    var scale = 1.0;
    let rot_even = rot(u.u1.x * 0.6 + 0.4);
    let rot_odd = rot(u.u1.x * 0.35 + 0.9);
    for (var i = 0; i < 6; i = i + 1) {
        z = fold_dihedral(z, folds);
        z = z - vec3<f32>(1.0, 0.6, 0.4);
        if (i % 2 == 0) {
            let rxz = rot_even * vec2<f32>(z.x, z.z);
            z.x = rxz.x;
            z.z = rxz.y;
        } else {
            let rxy = rot_odd * vec2<f32>(z.x, z.y);
            z.x = rxy.x;
            z.y = rxy.y;
        }
        scale = scale * 1.35;
    }
    return (length(z) - 0.08 * depth) / scale;
}

@fragment
fn fs_main(in: VOut) -> @location(0) vec4<f32> {
    let aspect = u.u0.z / max(1.0, u.u0.w);
    var uv = in.uv * 2.0 - 1.0;
    uv.x = uv.x * aspect;
    let time = u.u0.x;
    let regime = u.u1.w;
    let plunge = select(0.0, 1.0, regime > 1.5);
    let stall = select(1.0, 0.25, regime < 0.5);
    let twist = 0.3 * u.u1.x;
    let angle = time * (0.05 + 0.15 * plunge) * stall;
    let eye = vec3<f32>(
        cos(angle) * (3.0 - plunge * 1.2),
        1.1 + sin(time * 0.21) * 0.25 - plunge * 0.7,
        sin(angle) * (3.0 - plunge * 1.2)
    );
    let forward = normalize(vec3<f32>(0.0, 0.0, 0.0) - eye);
    let right = normalize(cross(forward, vec3<f32>(0.0, 1.0, 0.0)));
    let up = cross(right, forward);
    let ray = normalize(forward + right * uv.x + up * uv.y);
    let depth = clamp(u.u1.y / 1.5, 1.0, 4.0);
    let folds = u.u1.z;
    var t = 0.2;
    var hit = 0.0;
    for (var step = 0; step < 64; step = step + 1) {
        let p = eye + ray * t;
        let d = distance_estimate(p, folds, depth);
        if (d < 0.002) { hit = 1.0; break; }
        t = t + max(0.002, d * 0.85);
        if (t > 8.0) { break; }
    }
    let kene_uv = fract(in.uv * (1.0 + 0.1 * folds) + vec2<f32>(u.u3.y, -u.u3.y));
    let split = u.u2.x * 0.03;
    let corridor_a = textureSampleLevel(kene_tex, kene_sampler, kene_uv + vec2<f32>(split, 0.0), 0.0).g;
    let corridor_b = textureSampleLevel(kene_tex, kene_sampler, kene_uv - vec2<f32>(split, 0.0), 0.0).g;
    let prism = vec3<f32>(corridor_a, (corridor_a + corridor_b) * 0.5, corridor_b);
    let ancestor_scaled = clamp(in.uv * 16.0, vec2<f32>(0.0), vec2<f32>(15.99));
    let ancestor_uv = vec2<i32>(i32(ancestor_scaled.x), i32(ancestor_scaled.y));
    let ancestor_byte = u32(round(textureLoad(ancestor, ancestor_uv, 0).r * 255.0));
    let ancestor_lit = select(0.0, 0.25, u.u3.w > 0.5 && (ancestor_byte % 3u) == 0u);
    let base = vec3<f32>(0.03, 0.05, 0.08);
    let wall = vec3<f32>(0.35, 0.22, 0.18) * (0.4 + corridor_a) + prism * 0.5;
    let haze = vec3<f32>(0.12, 0.16, 0.32) * clamp(t / 8.0, 0.0, 1.0);
    var color = base + wall * hit + haze + vec3<f32>(ancestor_lit);
    color = color * (1.0 + twist * 0.1);
    return vec4<f32>(color, 1.0);
}
