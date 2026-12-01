//! Renders vtuber-studio models with wgpu: back to front, premultiplied
//! alpha, clip masks through the stencil buffer. The same code runs on
//! Vulkan, Metal and DX12 natively and on WebGPU or WebGL2 in the browser;
//! only device creation and read-back differ.
//!
//! - [`Renderer`]: built once per model on the caller's device
//!   ([`Renderer::new`]), then each frame [`Renderer::prepare`] uploads a
//!   [`vts_engine::Frame`] and [`Renderer::draw`] records it into the
//!   caller's render pass. The pass needs a [`DEPTH_STENCIL_FORMAT`]
//!   attachment with the stencil cleared to 0: [`create_depth_stencil`] and
//!   [`depth_stencil_attachment`] make both.
//! - [`View`]: which model area to show, fitted into the target.
//! - [`render_image`] and [`Offscreen`] (native only): render to an
//!   [`Image`] on a headless device, for `vts render` and tests.
//!
//! Everything the renderer does stays inside WebGL2's limits
//! ([`required_limits`]): `u16` indices without base vertex, uniform buffers
//! with 256-byte dynamic offsets, no storage buffers. The plan is section 4 of
//! `docs/design/rig.md`.
//!
//! ```no_run
//! # fn frame(device: &wgpu::Device, queue: &wgpu::Queue, rig: &vts_engine::Rig, target: &wgpu::TextureView)
//! # -> Result<(), vts_render::RenderError> {
//! use vts_render::{Renderer, View};
//! let format = wgpu::TextureFormat::Rgba8Unorm;
//! let mut renderer = Renderer::new(device, queue, rig, format)?;
//! let depth = vts_render::create_depth_stencil(device, [512, 512]);
//! let depth_view = depth.create_view(&Default::default());
//!
//! // Every frame:
//! let frame = rig.new_frame();
//! renderer.prepare(queue, &frame, &View::canvas(rig.model().canvas, [512, 512]))?;
//! let mut encoder = device.create_command_encoder(&Default::default());
//! {
//!     let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
//!         color_attachments: &[Some(wgpu::RenderPassColorAttachment {
//!             view: target,
//!             depth_slice: None,
//!             resolve_target: None,
//!             ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
//!         })],
//!         depth_stencil_attachment: Some(vts_render::depth_stencil_attachment(&depth_view)),
//!         ..Default::default()
//!     });
//!     renderer.draw(&mut pass);
//! }
//! queue.submit([encoder.finish()]);
//! # Ok(())
//! # }
//! ```

#[cfg(not(target_arch = "wasm32"))]
mod offscreen;
mod pixels;
mod renderer;
mod view;

#[cfg(not(target_arch = "wasm32"))]
pub use offscreen::{Offscreen, render_image};
pub use renderer::Renderer;
pub use view::View;
/// The wgpu this crate is built on (the version egui-wgpu uses; see
/// `docs/design/rig.md` section 4).
pub use wgpu;

/// The depth-stencil format of the passes [`Renderer::draw`] records into.
/// Only the stencil is used, for clip masks; WebGL2 and WebGPU both have it.
pub const DEPTH_STENCIL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth24PlusStencil8;

/// The device limits the renderer is written against: WebGL2's
/// ([`wgpu::Limits::downlevel_webgl2_defaults`]) with the adapter's texture
/// sizes, so a native build cannot come to rely on anything WebGL2 lacks.
/// The renderer itself works on any device that meets these.
pub fn required_limits(adapter_limits: &wgpu::Limits) -> wgpu::Limits {
    wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter_limits.clone())
}

/// A [`DEPTH_STENCIL_FORMAT`] texture of `size` (width, height; each side at
/// least 1) to pair with a colour target of the same size. Recreate it when
/// the target is resized.
pub fn create_depth_stencil(device: &wgpu::Device, size: [u32; 2]) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("vts-render depth-stencil"),
        size: wgpu::Extent3d { width: size[0].max(1), height: size[1].max(1), depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_STENCIL_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    })
}

/// The depth-stencil attachment [`Renderer::draw`] expects: `view` of a
/// [`create_depth_stencil`] texture, stencil cleared to 0, nothing kept after
/// the pass.
pub fn depth_stencil_attachment(view: &wgpu::TextureView) -> wgpu::RenderPassDepthStencilAttachment<'_> {
    wgpu::RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
        stencil_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0), store: wgpu::StoreOp::Discard }),
    }
}

/// What [`render_image`] renders.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderOptions {
    /// Output size in pixels; `None` uses the model's canvas size.
    pub size: Option<(u32, u32)>,
    /// Straight-alpha RGBA clear colour, each `0..=1`; transparent by default.
    pub background: [f32; 4],
    /// The model area to fit into the output (aspect kept, centred), canvas
    /// pixels; `None` shows the whole canvas.
    pub area: Option<vts_model::Rect>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self { size: None, background: [0.0; 4], area: None }
    }
}

/// A rendered picture: straight-alpha RGBA8, rows top to bottom.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Why a model cannot be rendered.
#[derive(Debug, thiserror::Error)]
pub enum RenderError {
    /// An atlas page's PNG data is corrupt.
    #[error("texture page {page} cannot be decoded: {source}")]
    Texture {
        page: usize,
        #[source]
        source: vts_model::ModelError,
    },
    /// An atlas page is larger than the device supports.
    #[error("texture page {page} is {width}x{height} px; this device supports at most {max} px per side")]
    TextureTooLarge { page: usize, width: u32, height: u32, max: u32 },
    /// [`Renderer::prepare`] got a frame of another model.
    #[error(
        "the frame has {vertices} vertices in {parts} parts, but the renderer was built for \
         {expected_vertices} vertices in {expected_parts} parts (a frame of another model?)"
    )]
    FrameMismatch { vertices: usize, parts: usize, expected_vertices: usize, expected_parts: usize },
    /// An output size of 0 or beyond the device's texture limit.
    #[error("cannot render {width}x{height} px: each side must be 1..={max}")]
    InvalidSize { width: u32, height: u32, max: u32 },
    /// No graphics adapter: no GPU and no software renderer (such as Mesa's
    /// lavapipe or llvmpipe) is available.
    #[error("no graphics adapter is available: {0}")]
    NoAdapter(String),
    /// The adapter refused to create a device.
    #[error("cannot create a graphics device: {0}")]
    Device(String),
    /// The GPU reported an error while rendering or reading back.
    #[error("the GPU reported an error: {0}")]
    Gpu(String),
}
