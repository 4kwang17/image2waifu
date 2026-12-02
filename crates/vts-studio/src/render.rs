//! Rendering glue between vts-render and egui (docs/design/rig.md section 5).
//!
//! The puppet is drawn by [`vts_render::Renderer`] into an offscreen colour
//! texture with its own depth-stencil (egui's pass has no stencil), sized to
//! the view in physical pixels. An `egui_wgpu` paint callback renders it in
//! [`CallbackTrait::prepare`], which records into egui's encoder before
//! egui's pass, and copies it into egui's pass in [`CallbackTrait::paint`]
//! with a small blit shader (`blit.wgsl`).
//!
//! Why not an egui image: egui 0.37 does treat texture values as
//! sRGB-encoded, as ours are, but on an `*Srgb` framebuffer its shader
//! decodes premultiplied colour without un-premultiplying, which darkens
//! translucent edges such as hair tips. The blit decodes straight colour
//! instead, and on a `Unorm` framebuffer (what egui prefers and eframe picks
//! wherever the surface offers one) it passes texels through untouched.

use eframe::egui;
use eframe::egui_wgpu::{self, CallbackResources, CallbackTrait, RenderState, ScreenDescriptor};
use vts_engine::{Frame, Rig};
use vts_model::Rect;
use vts_render::{RenderError, Renderer, View, wgpu};

/// The offscreen colour format: vts-render's output is premultiplied,
/// sRGB-encoded colour, so the texture is `Unorm`, never `*Srgb`.
pub const PUPPET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// The puppet's GPU side: the blit pipeline, the current model's renderer
/// and the offscreen target. One instance lives in egui_wgpu's callback
/// resources; one view of the puppet is drawn per frame.
pub struct PuppetGpu {
    blit: Blit,
    max_side: u32,
    model: Option<(u64, Renderer)>,
    target: Option<Target>,
    /// Whether the target holds this frame's picture (set by `render`).
    drawn: bool,
}

struct Blit {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

struct Target {
    size: [u32; 2],
    color_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
}

impl PuppetGpu {
    /// The blit pipeline for a framebuffer of `target_format` without MSAA or
    /// depth-stencil (eframe's defaults), and no model yet.
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        Self {
            blit: Blit::new(device, target_format),
            max_side: device.limits().max_texture_dimension_2d,
            model: None,
            target: None,
            drawn: false,
        }
    }

    /// Uploads `rig` for frames of model `generation`, replacing the previous
    /// model's renderer. The new renderer is built first: when that fails,
    /// the previous model's stays and keeps drawing its frames.
    pub fn set_model(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        generation: u64,
        rig: &Rig,
    ) -> Result<(), RenderError> {
        let renderer = catch_gpu_errors(device, || Renderer::new(device, queue, rig, PUPPET_FORMAT))?;
        self.model = Some((generation, renderer));
        Ok(())
    }

    /// Renders `shot` into the offscreen target, recording into `encoder`.
    /// Draws nothing (and the blit skips) when the shot's model is not the
    /// uploaded one or its size is empty.
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        shot: &PuppetShot,
    ) {
        self.drawn = false;
        let Some((uploaded, renderer)) = &mut self.model else {
            return;
        };
        let Some(size) = clamp_size(shot.size, self.max_side) else {
            return;
        };
        if *uploaded != shot.generation {
            return;
        }
        if let Err(error) = renderer.prepare(queue, &shot.frame, &View::new(shot.area, size)) {
            log::warn!("puppet frame skipped: {error}");
            return;
        }
        if self.target.as_ref().is_none_or(|t| t.size != size) {
            // Free the old target before allocating its successor.
            self.target = None;
            match catch_gpu_errors(device, || Ok(Target::new(device, &self.blit, size))) {
                Ok(target) => self.target = Some(target),
                Err(error) => {
                    log::warn!("puppet view of {}x{} px skipped: {error}", size[0], size[1]);
                    return;
                }
            }
        }
        let Some(target) = &self.target else {
            return;
        };
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("vts-studio puppet"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(vts_render::depth_stencil_attachment(&target.depth_view)),
                ..Default::default()
            });
            renderer.draw(&mut pass);
        }
        self.drawn = true;
    }

    /// Copies the last rendered picture over the pass's viewport with
    /// premultiplied blending.
    pub fn blit(&self, pass: &mut wgpu::RenderPass<'_>) {
        let (true, Some(target)) = (self.drawn, &self.target) else {
            return;
        };
        pass.set_pipeline(&self.blit.pipeline);
        pass.set_bind_group(0, &target.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

impl Blit {
    fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vts-studio blit"),
            source: wgpu::ShaderSource::Wgsl(include_str!("blit.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vts-studio blit"),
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
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vts-studio blit"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("vts-studio blit"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(if target_format.is_srgb() { "fs_srgb" } else { "fs_unorm" }),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        // The target matches the viewport, so samples land on texel centres;
        // linear filtering only matters if egui clamps the viewport.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("vts-studio blit"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self { pipeline, layout, sampler }
    }
}

impl Target {
    fn new(device: &wgpu::Device, blit: &Blit, size: [u32; 2]) -> Self {
        let color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vts-studio puppet"),
            size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: PUPPET_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view =
            vts_render::create_depth_stencil(device, size).create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vts-studio blit"),
            layout: &blit.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&color_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&blit.sampler) },
            ],
        });
        Self { size, color_view, depth_view, bind_group }
    }
}

/// `size` with each side at most `max_side`, scaled down uniformly (the
/// view keeps its aspect), each side at least 1; `None` for an empty size
/// (a minimized window).
pub fn clamp_size(size: [u32; 2], max_side: u32) -> Option<[u32; 2]> {
    let [w, h] = size;
    if w == 0 || h == 0 {
        return None;
    }
    let longest = w.max(h);
    if longest <= max_side {
        return Some(size);
    }
    let scale = |side: u32| ((u64::from(side) * u64::from(max_side)) / u64::from(longest)).max(1) as u32;
    Some([scale(w), scale(h)])
}

/// The size in physical pixels of the viewport egui gives a paint callback
/// over `rect`: its corners rounded as `epaint::ViewportInPixels` rounds
/// them, so the offscreen target matches the viewport texel for texel.
pub fn viewport_size(rect: egui::Rect, pixels_per_point: f32) -> [u32; 2] {
    let side = |lo: f32, hi: f32| ((hi * pixels_per_point).round() - (lo * pixels_per_point).round()).max(0.0) as u32;
    [side(rect.min.x, rect.max.x), side(rect.min.y, rect.max.y)]
}

/// Puts a [`PuppetGpu`] into egui_wgpu's callback resources, for the
/// framebuffer format eframe chose.
pub fn install(render_state: &RenderState) {
    // On the web, error scopes answer only from the event loop, so GPU
    // errors reach the device's handler, whose default panics and ends the
    // player: they are kept for the side panel instead.
    #[cfg(target_arch = "wasm32")]
    render_state.device.on_uncaptured_error(std::sync::Arc::new(|error| {
        log::error!("GPU error: {error}");
        *GPU_ERROR.lock().unwrap_or_else(|e| e.into_inner()) = Some(error.to_string());
    }));
    let gpu = PuppetGpu::new(&render_state.device, render_state.target_format);
    log::info!(
        "rendering on {} ({:?}), framebuffer {:?}",
        render_state.adapter.get_info().name,
        render_state.adapter.get_info().backend,
        render_state.target_format
    );
    render_state.renderer.write().callback_resources.insert(gpu);
}

/// Uploads the model `rig` of `generation`, replacing the previous one.
pub fn set_model(render_state: &RenderState, generation: u64, rig: &Rig) -> Result<(), RenderError> {
    let mut renderer = render_state.renderer.write();
    let gpu = renderer.callback_resources.get_mut::<PuppetGpu>().expect("render::install ran at startup");
    gpu.set_model(&render_state.device, &render_state.queue, generation, rig)
}

/// Runs GPU work `f`, with GPU errors (validation, out of memory) coming
/// back as [`RenderError::Gpu`] instead of reaching wgpu's default handler,
/// which panics.
#[cfg(not(target_arch = "wasm32"))]
fn catch_gpu_errors<T>(device: &wgpu::Device, f: impl FnOnce() -> Result<T, RenderError>) -> Result<T, RenderError> {
    vts_render::catch_gpu_errors(device, f)
}

/// The last GPU error the device reported on the web, not yet shown.
#[cfg(target_arch = "wasm32")]
static GPU_ERROR: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// The GPU error reported since the last call, if any (the web only).
#[cfg(target_arch = "wasm32")]
pub fn take_gpu_error() -> Option<String> {
    GPU_ERROR.lock().unwrap_or_else(|e| e.into_inner()).take()
}

/// On the web, error scopes report from the event loop, so `f` runs
/// without them and GPU errors go to the handler [`install`] sets.
#[cfg(target_arch = "wasm32")]
fn catch_gpu_errors<T>(_device: &wgpu::Device, f: impl FnOnce() -> Result<T, RenderError>) -> Result<T, RenderError> {
    f()
}

/// Paints `frame` of model `generation` over `rect`, showing `area` of the
/// model fitted into it (`View::new(area, viewport_size(rect, ppp))`).
pub fn paint(ui: &egui::Ui, rect: egui::Rect, generation: u64, frame: &Frame, area: Rect) {
    let size = viewport_size(rect, ui.ctx().pixels_per_point());
    let shot = PuppetShot { generation, frame: frame.clone(), area, size };
    ui.painter().add(egui_wgpu::Callback::new_paint_callback(rect, shot));
}

/// One frame of the puppet, carried from the UI to the GPU: the paint
/// callback.
pub struct PuppetShot {
    /// The model the frame belongs to ([`crate::state::Loaded::generation`]).
    pub generation: u64,
    pub frame: Frame,
    /// The model area to show, fitted into `size`.
    pub area: Rect,
    /// The view's size in physical pixels.
    pub size: [u32; 2],
}

impl CallbackTrait for PuppetShot {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &ScreenDescriptor,
        encoder: &mut wgpu::CommandEncoder,
        resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(gpu) = resources.get_mut::<PuppetGpu>() {
            gpu.render(device, queue, encoder, self);
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &CallbackResources,
    ) {
        if let Some(gpu) = resources.get::<PuppetGpu>() {
            gpu.blit(pass);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::tests::small_model;
    use vts_engine::Puppet;

    #[test]
    fn sizes_are_clamped_with_the_aspect_kept() {
        assert_eq!(clamp_size([0, 10], 100), None);
        assert_eq!(clamp_size([10, 0], 100), None);
        assert_eq!(clamp_size([80, 40], 100), Some([80, 40]));
        assert_eq!(clamp_size([400, 200], 100), Some([100, 50]));
        assert_eq!(clamp_size([10_000, 1], 100), Some([100, 1]));
    }

    #[test]
    fn the_viewport_size_rounds_like_egui() {
        let rect = egui::Rect::from_min_max(egui::pos2(10.3, 20.0), egui::pos2(110.6, 70.2));
        // 1.5 ppp: x 15.45 → 15, 165.9 → 166; y 30 → 30, 105.3 → 105.
        assert_eq!(viewport_size(rect, 1.5), [151, 75]);
        assert_eq!(viewport_size(egui::Rect::NOTHING, 1.0), [0, 0]);
    }

    fn device() -> Option<crate::Gpu<(wgpu::Device, wgpu::Queue)>> {
        crate::try_with_gpu(|| {
            pollster::block_on(async {
                let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
                let adapter = match instance.request_adapter(&wgpu::RequestAdapterOptions::default()).await {
                    Ok(adapter) => adapter,
                    Err(_) => instance
                        .request_adapter(&wgpu::RequestAdapterOptions {
                            force_fallback_adapter: true,
                            ..Default::default()
                        })
                        .await
                        .ok()?,
                };
                adapter
                    .request_device(&wgpu::DeviceDescriptor {
                        required_limits: vts_render::required_limits(&adapter.limits()),
                        ..Default::default()
                    })
                    .await
                    .ok()
            })
        })
    }

    /// Draws the small test model (a red face quad, part opacity `opacity`)
    /// through `PuppetGpu` and the blit onto a `format` framebuffer cleared
    /// to `background` (straight, sRGB-encoded bytes), and returns the
    /// framebuffer's raw bytes.
    fn draw_through_blit(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        opacity: f32,
        background: [u8; 4],
    ) -> (u32, u32, Vec<u8>) {
        let mut model = small_model();
        model.parts.truncate(1);
        model.parts[0].opacity = opacity;
        let puppet = Puppet::new(model, 1).unwrap();
        let mut gpu = PuppetGpu::new(device, format);
        gpu.set_model(device, queue, 7, puppet.rig()).unwrap();
        // The face spans x 50..150, y 60..200; show x 0..200, y 0..300.
        let area = Rect { x: 0.0, y: 0.0, width: 200.0, height: 300.0 };
        let (w, h) = (40, 60);
        let framebuffer = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = framebuffer.create_view(&wgpu::TextureViewDescriptor::default());
        // A clear colour is in the attachment's colour space: linear for an
        // *Srgb attachment.
        let channel = |c: u8| {
            let c = f64::from(c) / 255.0;
            if format.is_srgb() { srgb_to_linear(c) } else { c }
        };
        let clear = wgpu::Color {
            r: channel(background[0]),
            g: channel(background[1]),
            b: channel(background[2]),
            a: f64::from(background[3]) / 255.0,
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let shot = PuppetShot { generation: 7, frame: puppet.frame().clone(), area, size: [w, h] };
        gpu.render(device, queue, &mut encoder, &shot);
        assert!(gpu.drawn);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            gpu.blit(&mut pass);
        }
        let padded = (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(padded * h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            framebuffer.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: Some(h) },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        queue.submit([encoder.finish()]);
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let mapped = readback.slice(..).get_mapped_range().unwrap();
        let bytes = mapped.chunks_exact(padded as usize).flat_map(|row| row[..(w * 4) as usize].to_vec()).collect();
        (w, h, bytes)
    }

    fn srgb_to_linear(c: f64) -> f64 {
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    }

    fn linear_to_srgb(c: f64) -> f64 {
        if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
    }

    fn pixel(bytes: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
        let i = ((y * w + x) * 4) as usize;
        [bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]
    }

    fn close(a: [u8; 4], b: [u8; 4], tolerance: u8) -> bool {
        a.iter().zip(b).all(|(x, y)| x.abs_diff(y) <= tolerance)
    }

    /// The blit's sRGB handling (rig.md section 5), on both framebuffer
    /// kinds: opaque puppet pixels store exactly the puppet's own bytes,
    /// pixels outside it keep the background, and translucent pixels blend
    /// in the framebuffer's own space (sRGB-encoded on Unorm, linear on
    /// *Srgb, as egui's own drawing does).
    #[test]
    fn the_blit_stores_the_puppets_colours_on_unorm_and_srgb_framebuffers() {
        let Some(gpu) = device() else {
            eprintln!("skipped: no graphics adapter");
            return;
        };
        let (device, queue) = &*gpu;
        let background = [40, 90, 200, 255];
        // Inside the face: x 50..150 of 200 → 10..30 of 40; y 60..200 of 300 → 12..40 of 60.
        let (inside, outside) = ((20, 26), (3, 3));
        for format in [wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureFormat::Rgba8UnormSrgb] {
            let (w, _, opaque) = draw_through_blit(device, queue, format, 1.0, background);
            assert!(close(pixel(&opaque, w, inside.0, inside.1), [255, 0, 0, 255], 1), "{format:?}");
            assert!(close(pixel(&opaque, w, outside.0, outside.1), background, 1), "{format:?}");

            let (w, _, half) = draw_through_blit(device, queue, format, 0.5, background);
            let got = pixel(&half, w, inside.0, inside.1);
            let a = 128.0 / 255.0; // vts-render stores the premultiplied alpha in 8 bits
            let expected: Vec<u8> = (0..3)
                .map(|k| {
                    let (src, dst) = (if k == 0 { 1.0 } else { 0.0 }, f64::from(background[k]) / 255.0);
                    let out = if format.is_srgb() {
                        linear_to_srgb(srgb_to_linear(src) * a + srgb_to_linear(dst) * (1.0 - a))
                    } else {
                        src * a + dst * (1.0 - a)
                    };
                    (out * 255.0).round() as u8
                })
                .collect();
            assert!(close(got, [expected[0], expected[1], expected[2], 255], 2), "{format:?}: {got:?} vs {expected:?}");
        }
    }

    /// A model whose page cannot be decoded fails to upload and leaves the
    /// running model's renderer drawing.
    #[test]
    fn a_failed_upload_keeps_the_running_models_renderer() {
        let Some(gpu) = device() else {
            eprintln!("skipped: no graphics adapter");
            return;
        };
        let (device, queue) = &*gpu;
        let puppet = Puppet::new(small_model(), 1).unwrap();
        let mut gpu = PuppetGpu::new(device, wgpu::TextureFormat::Rgba8Unorm);
        gpu.set_model(device, queue, 1, puppet.rig()).unwrap();
        let mut broken = small_model();
        // Signature and header only: validation passes, decoding does not.
        broken.textures[0].png.truncate(33);
        let broken = Puppet::new(broken, 1).unwrap();
        let error = gpu.set_model(device, queue, 2, broken.rig()).unwrap_err();
        assert!(matches!(error, RenderError::Texture { page: 0, .. }), "{error}");
        let area = Rect { x: 0.0, y: 0.0, width: 200.0, height: 300.0 };
        let shot = PuppetShot { generation: 1, frame: puppet.frame().clone(), area, size: [20, 30] };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        gpu.render(device, queue, &mut encoder, &shot);
        assert!(gpu.drawn, "the first model still draws");
        queue.submit([encoder.finish()]);
    }

    #[test]
    fn frames_of_another_model_are_not_drawn() {
        let Some(gpu) = device() else {
            eprintln!("skipped: no graphics adapter");
            return;
        };
        let (device, queue) = &*gpu;
        let puppet = Puppet::new(small_model(), 1).unwrap();
        let mut gpu = PuppetGpu::new(device, wgpu::TextureFormat::Rgba8Unorm);
        let area = Rect { x: 0.0, y: 0.0, width: 200.0, height: 300.0 };
        let shot = |generation, size| PuppetShot { generation, frame: puppet.frame().clone(), area, size };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        gpu.render(device, queue, &mut encoder, &shot(1, [20, 30]));
        assert!(!gpu.drawn, "no model uploaded");
        gpu.set_model(device, queue, 2, puppet.rig()).unwrap();
        gpu.render(device, queue, &mut encoder, &shot(1, [20, 30]));
        assert!(!gpu.drawn, "a stale generation");
        gpu.render(device, queue, &mut encoder, &shot(2, [0, 30]));
        assert!(!gpu.drawn, "an empty view");
        gpu.render(device, queue, &mut encoder, &shot(2, [20, 30]));
        assert!(gpu.drawn);
        queue.submit([encoder.finish()]);
    }
}
