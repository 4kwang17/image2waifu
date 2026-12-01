// Copies the puppet's offscreen texture into egui's render pass: one
// triangle that covers the viewport egui set to the paint callback's rect.
//
// The texture holds premultiplied, sRGB-encoded colour (vts-render's
// output). egui 0.37 blends sRGB-encoded values on a Unorm framebuffer, so
// fs_unorm passes texels through. On an *Srgb framebuffer the hardware
// encodes what the shader writes and blends in linear space, so fs_srgb
// un-premultiplies, decodes to linear and premultiplies again: the encode
// then stores our own values for opaque pixels.

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    // uv (0, 0), (2, 0), (0, 2): the triangle's inside covers uv 0..1.
    let uv = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    var out: VertexOutput;
    out.position = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    return out;
}

@group(0) @binding(0) var puppet: texture_2d<f32>;
@group(0) @binding(1) var puppet_sampler: sampler;

@fragment
fn fs_unorm(in: VertexOutput) -> @location(0) vec4<f32> {
    return textureSample(puppet, puppet_sampler, in.uv);
}

fn linear_from_srgb(srgb: vec3<f32>) -> vec3<f32> {
    let low = srgb / 12.92;
    let high = pow((srgb + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(high, low, srgb <= vec3<f32>(0.04045));
}

@fragment
fn fs_srgb(in: VertexOutput) -> @location(0) vec4<f32> {
    let c = textureSample(puppet, puppet_sampler, in.uv);
    if c.a <= 0.0 {
        return vec4<f32>(0.0);
    }
    let straight = clamp(c.rgb / c.a, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(linear_from_srgb(straight) * c.a, c.a);
}
