// Pass 4: half-res Kawase bright/blur and ACES composite onto the swapchain.
struct U {
    u0: vec4<f32>, u1: vec4<f32>, u2: vec4<f32>, u3: vec4<f32>,
    u4: vec4<f32>, u5: vec4<f32>, u6: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var bloom_a: texture_2d<f32>;
@group(0) @binding(3) var bloom_b: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;

override SRGB: f32 = 0.0;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    var corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0)
    );
    return vec4<f32>(corners[index], 0.0, 1.0);
}

@fragment
fn bright_fs(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    // Bright/blur targets are half of the internal HDR size, not of the surface.
    let dims = u.u0.zw * u.u6.w * 0.5;
    let uv = frag.xy / max(dims, vec2<f32>(1.0, 1.0));
    let color = textureSampleLevel(hdr_tex, linear_sampler, uv, 0.0).rgb;
    let luma = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
    return vec4<f32>(color * smoothstep(0.7, 1.4, luma), 1.0);
}

@fragment
fn blur_fs(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = u.u0.zw * u.u6.w * 0.5;
    let uv = frag.xy / max(dims, vec2<f32>(1.0, 1.0));
    let texel = 1.0 / dims;
    var color = textureSampleLevel(bloom_a, linear_sampler, uv, 0.0).rgb * 0.5;
    color = color + textureSampleLevel(bloom_a, linear_sampler, uv + vec2<f32>(texel.x, texel.y) * 2.0, 0.0).rgb * 0.125;
    color = color + textureSampleLevel(bloom_a, linear_sampler, uv + vec2<f32>(-texel.x, texel.y) * 2.0, 0.0).rgb * 0.125;
    color = color + textureSampleLevel(bloom_a, linear_sampler, uv + vec2<f32>(texel.x, -texel.y) * 2.0, 0.0).rgb * 0.125;
    color = color + textureSampleLevel(bloom_a, linear_sampler, uv + vec2<f32>(-texel.x, -texel.y) * 2.0, 0.0).rgb * 0.125;
    return vec4<f32>(color, 1.0);
}

fn aces(color: vec3<f32>) -> vec3<f32> {
    return clamp((color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn composite_fs(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = frag.xy / max(u.u0.zw, vec2<f32>(1.0, 1.0));
    let hdr = textureSampleLevel(hdr_tex, linear_sampler, uv, 0.0).rgb;
    let bloom = textureSampleLevel(bloom_a, linear_sampler, uv, 0.0).rgb;
    var color = hdr + bloom * (0.6 + 0.4 * u.u2.y);
    let centered = uv * 2.0 - 1.0;
    let vignette = 1.0 - 0.35 * dot(centered, centered);
    color = aces(color * vignette);
    color = pow(color, vec3<f32>(mix(1.0 / 2.2, 1.0, SRGB)));
    return vec4<f32>(color, 1.0);
}
