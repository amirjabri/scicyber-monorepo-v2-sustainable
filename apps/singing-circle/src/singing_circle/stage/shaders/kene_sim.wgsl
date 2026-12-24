// Pass 1: anisotropic dihedral Gray-Scott kené + spore advection.
struct U {
    u0: vec4<f32>, u1: vec4<f32>, u2: vec4<f32>, u3: vec4<f32>,
    u4: vec4<f32>, u5: vec4<f32>, u6: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> score_steps: array<vec4<f32>>;
@group(0) @binding(2) var kene_in: texture_2d<f32>;
@group(0) @binding(3) var kene_out: texture_storage_2d<rgba16float, write>;

@group(1) @binding(0) var<storage, read> trust_mat: array<f32>;
@group(1) @binding(1) var<storage, read> spores_in: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read_write> spores_out: array<vec4<f32>>;

fn clampc(p: vec2<i32>, d: vec2<i32>) -> vec2<i32> {
    return clamp(p, vec2<i32>(0, 0), d - vec2<i32>(1, 1));
}

fn sample_cell(p: vec2<i32>, d: vec2<i32>) -> vec2<f32> {
    return textureLoad(kene_in, clampc(p, d), 0).rg;
}

// CFL-conserved stencil: 2*0.2 + 2*0.2 + 4*0.05 == 1.0
@compute @workgroup_size(8, 8, 1)
fn kene_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(kene_in));
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) { return; }
    let c = sample_cell(p, dims);
    let l = sample_cell(p - vec2<i32>(1, 0), dims);
    let r = sample_cell(p + vec2<i32>(1, 0), dims);
    let t = sample_cell(p + vec2<i32>(0, 1), dims);
    let b = sample_cell(p - vec2<i32>(0, 1), dims);
    let tl = sample_cell(p + vec2<i32>(-1, 1), dims);
    let tr = sample_cell(p + vec2<i32>(1, 1), dims);
    let bl = sample_cell(p + vec2<i32>(-1, -1), dims);
    let br = sample_cell(p + vec2<i32>(1, -1), dims);
    let lap = 0.2 * (l + r + t + b) + 0.05 * (tl + tr + bl + br) - 1.0 * c;
    let feed = 0.035;
    let kill = 0.065;
    let rr = c.r;
    let gg = c.g;
    var nr = rr + (0.16 * lap.r - rr * gg * gg + feed * (1.0 - rr));
    var ng = gg + (0.08 * lap.g + rr * gg * gg - kill * gg);
    let beat = floor(u.u3.x);
    let seed = score_steps[(gid.x + gid.y * u32(dims.x)) % 56u];
    if (seed.w > 0.0 && abs(seed.y - beat) < 0.5) {
        let cell = u32(seed.z) * 13u + u32(seed.x) * 7u;
        if ((gid.x + gid.y) % 17u == cell % 17u) { ng = ng + 0.05; }
    }
    textureStore(kene_out, p, vec4<f32>(clamp(nr, 0.0, 1.0), clamp(ng, 0.0, 1.0), 0.0, 1.0));
}

@compute @workgroup_size(64, 1, 1)
fn spore_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let count = arrayLength(&spores_in);
    if (gid.x >= count) { return; }
    let sp = spores_in[gid.x];
    let dims = vec2<i32>(textureDimensions(kene_in));
    let cell = vec2<i32>(i32(sp.x * f32(dims.x)), i32(sp.y * f32(dims.y)));
    let gx = sample_cell(cell + vec2<i32>(1, 0), dims).g - sample_cell(cell - vec2<i32>(1, 0), dims).g;
    let gy = sample_cell(cell + vec2<i32>(0, 1), dims).g - sample_cell(cell - vec2<i32>(0, 1), dims).g;
    var vel = sp.zw + vec2<f32>(gx, gy) * 0.002;
    let seat = gid.x % 7u;
    let peer = (gid.x / 7u) % 7u;
    let trust = trust_mat[seat * 7u + peer];
    let swirl = vec2<f32>(cos(f32(gid.x) + u.u0.x), sin(f32(gid.x) * 1.7 + u.u0.x));
    vel = vel + swirl * (trust - 0.5) * 0.0004;
    vel = vel + vec2<f32>(u.u4.w, u.u4.x) * 0.0003;
    let pos = fract(sp.xy + vel * 0.0016 + vec2<f32>(-0.5 / f32(dims.x), -0.5 / f32(dims.y)));
    // Spore layout is vec4(pos.xy, vel.xy): both sp.xy and sp.zw are consumed
    // above and the storage/read-back stride is 4 floats per spore.
    spores_out[gid.x] = vec4<f32>(pos, vel * 0.995);
}
