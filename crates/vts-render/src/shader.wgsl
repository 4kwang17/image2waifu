// vts-render's shaders. The four pipelines in renderer.rs use them as:
//   normal, clipped: vs_part + fs_part (colour, premultiplied blending)
//   mask-write:      vs_part + fs_mask (no colour writes; stencil only)
//   stencil-reset:   vs_fullscreen + fs_none (no colour writes; stencil only)
//
// Stays inside what WebGL2 (GLSL ES 3.00 through naga) can run: uniform
// buffers only, no storage buffers, one texture and one sampler.

struct ViewUniform {
    // Canvas pixels to clip space: clip = position * scale + offset.
    scale: vec2<f32>,
    offset: vec2<f32>,
}

struct PartUniform {
    // x is the part's opacity; y, z, w pad the slot to 16 bytes.
    opacity: vec4<f32>,
}

@group(0) @binding(0) var<uniform> view: ViewUniform;
@group(0) @binding(1) var<uniform> part: PartUniform;
@group(1) @binding(0) var page: texture_2d<f32>;
@group(1) @binding(1) var page_sampler: sampler;

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_part(@location(0) position: vec2<f32>, @location(1) uv: vec2<f32>) -> VertexOut {
    var out: VertexOut;
    out.position = vec4<f32>(position * view.scale + view.offset, 0.0, 1.0);
    out.uv = uv;
    return out;
}

// The page is premultiplied, so the opacity scales all four channels.
@fragment
fn fs_part(in: VertexOut) -> @location(0) vec4<f32> {
    return textureSample(page, page_sampler, in.uv) * part.opacity.x;
}

// A mask covers where its texel alpha times its opacity is at least 0.5
// (docs/design/rig.md 1.8); elsewhere the fragment is discarded, so the
// stencil keeps its value there.
@fragment
fn fs_mask(in: VertexOut) -> @location(0) vec4<f32> {
    let alpha = textureSample(page, page_sampler, in.uv).a * part.opacity.x;
    if alpha < 0.5 {
        discard;
    }
    return vec4<f32>(0.0);
}

// One triangle that covers the whole viewport, from the vertex index alone:
// (-1, -1), (3, -1), (-1, 3).
@vertex
fn vs_fullscreen(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = select(-1.0, 3.0, index == 1u);
    let y = select(-1.0, 3.0, index == 2u);
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_none() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0);
}
