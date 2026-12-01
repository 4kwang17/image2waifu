//! The GPU renderer: uploads a rig once, then draws frames into a caller's
//! render pass.
//!
//! The drawing scheme is ported from Iki's `packages/engine/src/player.ts`:
//! premultiplied textures and `(One, OneMinusSrcAlpha)` blending, and clip
//! masks drawn colour-free into the stencil with a 0.5 alpha cutoff before
//! the clipped part is drawn where the stencil matches. Iki clears the
//! stencil for every clipped part; wgpu has no mid-pass clear, so here each
//! clipped part takes the next stencil reference instead, and a full-screen
//! triangle resets the stencil when the references run out.

use std::num::NonZeroU64;
use std::ops::Range;

use bytemuck::cast_slice;
use vts_engine::{Frame, Rig};
use wgpu::util::DeviceExt as _;

use crate::pixels;
use crate::{DEPTH_STENCIL_FORMAT, RenderError, View};

/// A mask covers where its texel alpha times its opacity reaches this
/// (docs/design/rig.md 1.8; `fs_mask` in `shader.wgsl` uses the same value).
/// A mask whose opacity is below it covers nothing.
const MASK_ALPHA_CUTOFF: f32 = 0.5;

/// Bytes of one per-part uniform: the opacity padded to a `vec4<f32>`.
const PART_UNIFORM_SIZE: u64 = 16;

/// Bytes of one vertex position or UV, `[f32; 2]`.
const VERTEX_SIZE: u64 = 8;

/// The GPU index format. The model's indices are `u16`, but WebGL2 always
/// treats the format's largest value as a primitive restart, even in
/// triangle lists (WebGL 2.0 section 5.18), so a part with 65 536 vertices
/// would lose every triangle that uses vertex 65 535 in the browser. Widened
/// to `u32`, no model index can reach the restart value.
const INDEX_FORMAT: wgpu::IndexFormat = wgpu::IndexFormat::Uint32;

/// Bytes of one index in [`INDEX_FORMAT`].
const INDEX_SIZE: u64 = 4;

/// The highest stencil reference a clip group can take before the stencil is
/// reset (an 8-bit stencil).
const MAX_STENCIL_REFERENCE: u32 = 255;

/// Draws one rig's frames with wgpu.
///
/// Built once per model with [`Renderer::new`], which uploads everything
/// static (atlas pages with mips, UVs, indices). Each frame,
/// [`Renderer::prepare`] uploads the positions and opacities of a
/// [`Frame`] and [`Renderer::draw`] records the draws into a render pass whose
/// colour attachment has the format given to `new` and whose depth-stencil
/// attachment has [`DEPTH_STENCIL_FORMAT`] with the stencil cleared to 0 (see
/// [`crate::create_depth_stencil`] and [`crate::depth_stencil_attachment`]).
///
/// Colour math stays in sRGB-encoded space, as in the painting tools the art
/// comes from: render to a `Unorm` target (`Rgba8Unorm`, `Bgra8Unorm`). On an
/// `*Srgb` target the hardware would blend in linear space and re-encode,
/// which changes how translucent parts mix. Output is premultiplied alpha.
#[derive(Debug)]
pub struct Renderer {
    pipelines: Pipelines,
    view_buffer: wgpu::Buffer,
    part_buffer: wgpu::Buffer,
    globals: wgpu::BindGroup,
    /// One bind group per atlas page; empty for a model without parts.
    pages: Vec<wgpu::BindGroup>,
    /// `None` for a model without parts: nothing to upload or draw.
    geometry: Option<Geometry>,
    /// Indexed by part, like the frame's opacities and the clip masks.
    parts: Vec<PartDraw>,
    /// Part indices back to front ([`Rig::draw_order`]), kept apart from
    /// the part indices so a draw order other than `0..parts` stays right.
    order: Vec<usize>,
    vertex_count: usize,
    /// Bytes between per-part uniform slots: [`PART_UNIFORM_SIZE`] rounded up
    /// to the device's `min_uniform_buffer_offset_alignment` (256 on WebGL2).
    slot: u32,
    /// Each part's opacity from the last [`Renderer::prepare`]; all zero
    /// before the first, so an unprepared renderer draws nothing.
    opacities: Vec<f32>,
    /// Staging for the per-part uniform buffer, one slot per part.
    part_data: Vec<f32>,
}

#[derive(Debug)]
struct Pipelines {
    /// Unclipped parts.
    normal: wgpu::RenderPipeline,
    /// Masks of a clipped part: stencil only, `Replace` with the reference.
    mask: wgpu::RenderPipeline,
    /// Clipped parts: colour where the stencil equals the reference.
    clipped: wgpu::RenderPipeline,
    /// A full-screen triangle that sets the stencil back to 0.
    reset: wgpu::RenderPipeline,
}

#[derive(Debug)]
struct Geometry {
    /// Every part's positions, one array, rewritten each frame.
    positions: wgpu::Buffer,
    uvs: wgpu::Buffer,
    indices: wgpu::Buffer,
}

#[derive(Debug)]
struct PartDraw {
    page: usize,
    /// Byte range of the part's vertices in the position and UV buffers.
    vertices: Range<u64>,
    /// The part's vertex count, checked against each frame.
    vertex_count: usize,
    /// Byte range of the part's indices ([`INDEX_FORMAT`]) in the index
    /// buffer.
    indices: Range<u64>,
    index_count: u32,
    masks: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bound {
    None,
    Normal,
    Mask,
    Clipped,
    Reset,
}

impl Renderer {
    /// Uploads `rig`'s static data: each atlas page decoded, premultiplied
    /// and given its mip chain, and one UV, one index and one position buffer
    /// for all parts. `target_format` is the colour format of the passes
    /// [`Renderer::draw`] will record into.
    ///
    /// A model without parts uploads no textures or geometry and draws
    /// nothing.
    ///
    /// # Errors
    ///
    /// [`RenderError::Texture`] when a page's PNG cannot be decoded, and
    /// [`RenderError::TextureTooLarge`] when a page is larger than the
    /// device's `max_texture_dimension_2d` (the model's validation reads only
    /// the PNG header).
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rig: &Rig,
        target_format: wgpu::TextureFormat,
    ) -> Result<Self, RenderError> {
        let limits = device.limits();
        let globals_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vts-render globals"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX, false),
                uniform_entry(1, wgpu::ShaderStages::FRAGMENT, true),
            ],
        });
        let page_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vts-render page"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vts-render"),
            bind_group_layouts: &[Some(&globals_layout), Some(&page_layout)],
            immediate_size: 0,
        });
        let pipelines = Pipelines::new(device, &layout, target_format);

        let part_count = rig.part_count();
        let slot = align_up(PART_UNIFORM_SIZE as u32, limits.min_uniform_buffer_offset_alignment);
        let view_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vts-render view"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let part_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vts-render parts"),
            size: u64::from(slot) * part_count.max(1) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let globals = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vts-render globals"),
            layout: &globals_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: view_buffer.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &part_buffer,
                        offset: 0,
                        size: NonZeroU64::new(PART_UNIFORM_SIZE),
                    }),
                },
            ],
        });

        let mut renderer = Self {
            pipelines,
            view_buffer,
            part_buffer,
            globals,
            pages: Vec::new(),
            geometry: None,
            parts: Vec::new(),
            order: rig.draw_order().collect(),
            vertex_count: rig.vertex_count(),
            slot,
            opacities: vec![0.0; part_count],
            part_data: vec![0.0; part_count * (slot / 4) as usize],
        };
        if part_count == 0 {
            return Ok(renderer);
        }

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("vts-render page"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            lod_min_clamp: 0.0,
            lod_max_clamp: (pixels::MIP_LEVELS - 1) as f32,
            ..Default::default()
        });
        for (index, page) in rig.model().textures.iter().enumerate() {
            let view = upload_page(device, queue, index, page, limits.max_texture_dimension_2d)?;
            renderer.pages.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("vts-render page"),
                layout: &page_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
                ],
            }));
        }

        // One UV and one index array for all parts, in part order (the
        // frame's positions are too). Each part's vertices are bound as a
        // slice of the shared buffers, so its own indices work with
        // `base_vertex = 0` (WebGL2 has no base vertex).
        let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(rig.vertex_count());
        let mut indices: Vec<u32> = Vec::new();
        for i in 0..part_count {
            let mesh = rig.mesh(i);
            uvs.extend_from_slice(&mesh.uvs);
            let start = indices.len() as u64;
            indices.extend(mesh.indices.iter().map(|&k| u32::from(k)));
            let vertices = rig.vertex_range(i);
            renderer.parts.push(PartDraw {
                page: mesh.texture as usize,
                vertices: vertices.start as u64 * VERTEX_SIZE..vertices.end as u64 * VERTEX_SIZE,
                vertex_count: vertices.len(),
                indices: start * INDEX_SIZE..indices.len() as u64 * INDEX_SIZE,
                index_count: mesh.indices.len() as u32,
                masks: rig.clip_masks(i).to_vec(),
            });
        }
        let positions = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vts-render positions"),
            size: rig.vertex_count() as u64 * VERTEX_SIZE,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uvs = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vts-render uvs"),
            contents: cast_slice(&uvs),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vts-render indices"),
            contents: cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        renderer.geometry = Some(Geometry { positions, uvs, indices });
        Ok(renderer)
    }

    /// Uploads `frame`'s positions (one buffer write) and opacities, and the
    /// transform that fits `view` into the target. Call it before each
    /// [`Renderer::draw`]; the writes reach the GPU with the next
    /// `queue.submit`.
    ///
    /// # Errors
    ///
    /// [`RenderError::FrameMismatch`] for a frame of another model (its
    /// vertex or part count differs, or a part's vertex count does); after
    /// a model swap, build a new renderer. A frame of another model with
    /// the very same counts is not detected.
    pub fn prepare(&mut self, queue: &wgpu::Queue, frame: &Frame, view: &View) -> Result<(), RenderError> {
        let fits = frame.positions().len() == self.vertex_count
            && frame.part_count() == self.parts.len()
            && self.parts.iter().enumerate().all(|(i, part)| frame.part(i).positions.len() == part.vertex_count);
        if !fits {
            return Err(RenderError::FrameMismatch {
                vertices: frame.positions().len(),
                parts: frame.part_count(),
                expected_vertices: self.vertex_count,
                expected_parts: self.parts.len(),
            });
        }
        let (scale, offset) = view.clip_transform();
        queue.write_buffer(&self.view_buffer, 0, cast_slice(&[scale[0], scale[1], offset[0], offset[1]]));
        let Some(geometry) = &self.geometry else {
            return Ok(());
        };
        queue.write_buffer(&geometry.positions, 0, cast_slice(frame.positions()));
        self.opacities.copy_from_slice(frame.opacities());
        let floats_per_slot = (self.slot / 4) as usize;
        for (slot, &opacity) in self.part_data.chunks_exact_mut(floats_per_slot).zip(frame.opacities()) {
            slot[0] = opacity;
        }
        queue.write_buffer(&self.part_buffer, 0, cast_slice(&self.part_data));
        Ok(())
    }

    /// Records the prepared frame into `pass`, back to front.
    ///
    /// The pass needs a colour attachment of the renderer's target format and
    /// a [`DEPTH_STENCIL_FORMAT`] depth-stencil attachment whose stencil was
    /// cleared to 0 when the pass began ([`crate::depth_stencil_attachment`]
    /// does that); depth is unused. Record one model per pass: the clip masks
    /// assume the stencil is still 0 everywhere at the start. The viewport is
    /// left as the pass set it, so the frame fills whatever viewport the
    /// [`View`]'s `target_size` describes.
    ///
    /// Parts with opacity 0 are skipped. A clipped part takes the next
    /// stencil reference, its masks are drawn colour-free where they cover
    /// (texel alpha × opacity ≥ 0.5), and the part is drawn where the stencil
    /// equals the reference; a clipped part none of whose masks can cover
    /// anything is skipped. After 255 clip groups a full-screen triangle
    /// resets the stencil to 0.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(geometry) = &self.geometry else {
            return;
        };
        let mut bound = Bound::None;
        let mut bind = |pass: &mut wgpu::RenderPass<'_>, want: Bound| {
            if bound != want {
                let pipeline = match want {
                    Bound::Normal | Bound::None => &self.pipelines.normal,
                    Bound::Mask => &self.pipelines.mask,
                    Bound::Clipped => &self.pipelines.clipped,
                    Bound::Reset => &self.pipelines.reset,
                };
                pass.set_pipeline(pipeline);
                bound = want;
            }
        };
        let covers = |mask: usize| self.opacities[mask] >= MASK_ALPHA_CUTOFF;
        let mut reference = 0;
        for &i in &self.order {
            let part = &self.parts[i];
            // Frame opacities are finite and clamped to 0..=1.
            if self.opacities[i] <= 0.0 {
                continue;
            }
            if part.masks.is_empty() {
                bind(pass, Bound::Normal);
                self.draw_part(pass, geometry, i);
                continue;
            }
            if !part.masks.iter().any(|&m| covers(m)) {
                continue;
            }
            if reference == MAX_STENCIL_REFERENCE {
                bind(pass, Bound::Reset);
                pass.set_stencil_reference(0);
                pass.draw(0..3, 0..1);
                reference = 0;
            }
            reference += 1;
            pass.set_stencil_reference(reference);
            bind(pass, Bound::Mask);
            for &m in part.masks.iter().filter(|&&m| covers(m)) {
                self.draw_part(pass, geometry, m);
            }
            bind(pass, Bound::Clipped);
            self.draw_part(pass, geometry, i);
        }
    }

    fn draw_part(&self, pass: &mut wgpu::RenderPass<'_>, geometry: &Geometry, i: usize) {
        let part = &self.parts[i];
        pass.set_bind_group(0, &self.globals, &[i as u32 * self.slot]);
        pass.set_bind_group(1, &self.pages[part.page], &[]);
        pass.set_vertex_buffer(0, geometry.positions.slice(part.vertices.clone()));
        pass.set_vertex_buffer(1, geometry.uvs.slice(part.vertices.clone()));
        pass.set_index_buffer(geometry.indices.slice(part.indices.clone()), INDEX_FORMAT);
        pass.draw_indexed(0..part.index_count, 0, 0..1);
    }
}

impl Pipelines {
    fn new(device: &wgpu::Device, layout: &wgpu::PipelineLayout, format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vts-render"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });
        let vertex = |location| wgpu::VertexBufferLayout {
            array_stride: VERTEX_SIZE,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: match location {
                0 => &[wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 0 }],
                _ => &[wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 1 }],
            },
        };
        let part_buffers = [Some(vertex(0)), Some(vertex(1))];
        let stencil = |compare, pass_op, write_mask| wgpu::StencilState {
            front: wgpu::StencilFaceState {
                compare,
                fail_op: wgpu::StencilOperation::Keep,
                depth_fail_op: wgpu::StencilOperation::Keep,
                pass_op,
            },
            back: wgpu::StencilFaceState {
                compare,
                fail_op: wgpu::StencilOperation::Keep,
                depth_fail_op: wgpu::StencilOperation::Keep,
                pass_op,
            },
            read_mask: 0xff,
            write_mask,
        };
        let build = |label, vs, fs, buffers: &[Option<wgpu::VertexBufferLayout<'_>>], colour, stencil| {
            let (blend, write_mask) = if colour {
                (Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), wgpu::ColorWrites::ALL)
            } else {
                (None, wgpu::ColorWrites::empty())
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers,
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_STENCIL_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil,
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        use wgpu::CompareFunction::{Always, Equal};
        use wgpu::StencilOperation::{Keep, Replace};
        Self {
            normal: build("vts-render normal", "vs_part", "fs_part", &part_buffers, true, stencil(Always, Keep, 0)),
            mask: build("vts-render mask", "vs_part", "fs_mask", &part_buffers, false, stencil(Always, Replace, 0xff)),
            clipped: build("vts-render clipped", "vs_part", "fs_part", &part_buffers, true, stencil(Equal, Keep, 0)),
            reset: build(
                "vts-render stencil reset",
                "vs_fullscreen",
                "fs_none",
                &[],
                false,
                stencil(Always, Replace, 0xff),
            ),
        }
    }
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages, dynamic: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: NonZeroU64::new(16),
        },
        count: None,
    }
}

/// Decodes page `index`, premultiplies it, builds its mip chain and uploads
/// it as `Rgba8Unorm`.
fn upload_page(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    index: usize,
    page: &vts_model::Texture,
    max_side: u32,
) -> Result<wgpu::TextureView, RenderError> {
    let too_large = |width, height| RenderError::TextureTooLarge { page: index, width, height, max: max_side };
    if page.width > max_side || page.height > max_side {
        return Err(too_large(page.width, page.height));
    }
    let image = page.decode().map_err(|source| RenderError::Texture { page: index, source })?;
    let (width, height) = image.dimensions();
    if width > max_side || height > max_side {
        return Err(too_large(width, height));
    }
    let mut level = image.into_raw();
    pixels::premultiply(&mut level);
    let mip_level_count = pixels::mip_count(width, height);
    let mut data = Vec::with_capacity(level.len() / 3 * 4 + 16);
    data.extend_from_slice(&level);
    let (mut w, mut h) = (width, height);
    for _ in 1..mip_level_count {
        let (next, nw, nh) = pixels::downsample(&level, w, h);
        data.extend_from_slice(&next);
        (level, w, h) = (next, nw, nh);
    }
    let texture = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("vts-render page"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &data,
    );
    Ok(texture.create_view(&wgpu::TextureViewDescriptor::default()))
}

fn align_up(value: u32, alignment: u32) -> u32 {
    value.div_ceil(alignment.max(1)) * alignment.max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_model_index_can_be_the_primitive_restart_value() {
        // WebGL2 restarts primitives at the index format's largest value in
        // every topology; model indices go up to u16::MAX (65 536 vertices).
        let restart = match INDEX_FORMAT {
            wgpu::IndexFormat::Uint16 => u64::from(u16::MAX),
            wgpu::IndexFormat::Uint32 => u64::from(u32::MAX),
        };
        assert!(u64::from(u16::MAX) < restart);
        assert_eq!(INDEX_SIZE, INDEX_FORMAT.byte_size() as u64);
    }
}
