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
//! - [`catch_gpu_errors`] (native only): GPU errors as [`RenderError::Gpu`]
//!   instead of wgpu's default handler, which panics.
//!
//! Everything the renderer does stays inside WebGL2's limits
//! ([`required_limits`]): no base vertex, uniform buffers with 256-byte
//! dynamic offsets, no storage buffers, and `u32` indices, so no index can
//! be the primitive restart value WebGL2 always applies. The plan is
//! section 4 of `docs/design/rig.md`.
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

/// Runs `f` inside error scopes for every kind of GPU error (validation, out
/// of memory, internal), so none of them reaches wgpu's default
/// uncaptured-error handler, which panics. Returns `f`'s own error first,
/// else the first GPU error the scopes caught as [`RenderError::Gpu`].
///
/// Native only: it blocks on the scopes' results, which on the web arrive
/// from the event loop. Error scopes belong to the calling thread, so call it
/// on the thread that does the GPU work.
///
/// # Errors
///
/// `f`'s error, or [`RenderError::Gpu`].
#[cfg(not(target_arch = "wasm32"))]
pub fn catch_gpu_errors<T>(
    device: &wgpu::Device,
    f: impl FnOnce() -> Result<T, RenderError>,
) -> Result<T, RenderError> {
    let scopes = ErrorScopes::push(device);
    let result = f();
    let caught = scopes.pop();
    match (result, caught) {
        (Err(error), _) => Err(error),
        (Ok(_), Some(error)) => Err(RenderError::Gpu(error.to_string())),
        (Ok(value), None) => Ok(value),
    }
}

/// Every kind of error a wgpu error scope can catch.
#[cfg(not(target_arch = "wasm32"))]
const ERROR_FILTERS: [wgpu::ErrorFilter; 3] =
    [wgpu::ErrorFilter::Validation, wgpu::ErrorFilter::OutOfMemory, wgpu::ErrorFilter::Internal];

/// One error scope per [`ERROR_FILTERS`] entry, popped innermost first as
/// wgpu requires (it panics on any other order), also when dropped early.
#[cfg(not(target_arch = "wasm32"))]
struct ErrorScopes(Vec<wgpu::ErrorScopeGuard>);

#[cfg(not(target_arch = "wasm32"))]
impl ErrorScopes {
    fn push(device: &wgpu::Device) -> Self {
        Self(ERROR_FILTERS.iter().map(|&filter| device.push_error_scope(filter)).collect())
    }

    /// Pops every scope and returns the first error one of them caught.
    fn pop(mut self) -> Option<wgpu::Error> {
        let mut first = None;
        while let Some(scope) = self.0.pop() {
            let caught = pollster::block_on(scope.pop());
            first = first.or(caught);
        }
        first
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for ErrorScopes {
    fn drop(&mut self) {
        // A guard pops its scope when dropped; drop the innermost first.
        while let Some(scope) = self.0.pop() {
            drop(scope);
        }
    }
}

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
    /// An atlas page's PNG data is corrupt. The decoder's message is the
    /// error's source, not part of its text, so error chains print it once.
    #[error("texture page {page} cannot be decoded")]
    Texture {
        page: usize,
        #[source]
        source: vts_model::ModelError,
    },
    /// An atlas page is larger than the device supports.
    #[error("texture page {page} is {width}x{height} px; this device supports at most {max} px per side")]
    TextureTooLarge { page: usize, width: u32, height: u32, max: u32 },
    /// [`Renderer::prepare`] got a frame of another model: its vertex or part
    /// count differs, or a part's vertex count does.
    #[error(
        "the frame has {vertices} vertices in {parts} parts, but the renderer was built for \
         {expected_vertices} vertices in {expected_parts} parts, each part with as many vertices as \
         uploaded (a frame of another model?)"
    )]
    FrameMismatch { vertices: usize, parts: usize, expected_vertices: usize, expected_parts: usize },
    /// An output size of 0 or beyond the device's texture limit.
    #[error("cannot render {width}x{height} px: each side must be 1..={max}")]
    InvalidSize { width: u32, height: u32, max: u32 },
    /// No graphics adapter: no GPU and no software renderer (such as Mesa's
    /// lavapipe or llvmpipe) is available.
    #[error("no graphics adapter is available: {0}")]
    NoAdapter(String),
    /// `WGPU_ADAPTER_NAME` names no adapter of this machine: a setup error,
    /// not a missing GPU, so tests that skip without an adapter fail on it.
    #[error("WGPU_ADAPTER_NAME={name:?} matches none of this machine's adapters: {available:?}")]
    AdapterNotFound { name: String, available: Vec<String> },
    /// The adapter refused to create a device.
    #[error("cannot create a graphics device: {0}")]
    Device(String),
    /// The GPU reported an error while rendering or reading back.
    #[error("the GPU reported an error: {0}")]
    Gpu(String),
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use super::*;

    #[test]
    fn a_texture_error_prints_its_cause_once() {
        let png = vec![0x89, b'P', b'N', b'G'];
        let source = vts_model::Texture { width: 1, height: 1, png }.decode().unwrap_err();
        let cause = source.to_string();
        let error = RenderError::Texture { page: 2, source };
        assert_eq!(error.to_string(), "texture page 2 cannot be decoded");
        assert_eq!(error.source().map(ToString::to_string), Some(cause));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn error_scopes_catch_every_kind_of_gpu_error() {
        // The match has no wildcard: a new kind of error makes this fail to
        // compile until it is caught too.
        let kind = |filter: wgpu::ErrorFilter| match filter {
            wgpu::ErrorFilter::Validation => 0,
            wgpu::ErrorFilter::OutOfMemory => 1,
            wgpu::ErrorFilter::Internal => 2,
        };
        let mut kinds: Vec<usize> = ERROR_FILTERS.iter().map(|&f| kind(f)).collect();
        kinds.sort_unstable();
        assert_eq!(kinds, [0, 1, 2]);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn caught_gpu_errors_are_returned_and_the_scopes_stay_balanced() {
        let Some(device) = test_device() else {
            eprintln!("skipped: no graphics adapter");
            return;
        };
        let too_big = device.limits().max_buffer_size + 4;
        let make = || {
            catch_gpu_errors(&device, || {
                Ok(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("too big"),
                    size: too_big,
                    usage: wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }))
            })
        };
        let error = make().unwrap_err();
        assert!(matches!(&error, RenderError::Gpu(m) if m.contains("too big")), "{error}");
        // `f`'s own error wins; then a clean run. Unbalanced scopes would
        // panic or swallow the next error.
        let own = catch_gpu_errors(&device, || -> Result<(), _> { Err(RenderError::NoAdapter("own".into())) });
        assert!(matches!(own, Err(RenderError::NoAdapter(_))));
        assert!(catch_gpu_errors(&device, || Ok(1)).is_ok());
        assert!(make().is_err(), "the scopes still catch after earlier runs");
        // An early return inside drops the scopes in the right order.
        let early: Result<(), RenderError> = catch_gpu_errors(&device, || {
            let _nested = ErrorScopes::push(&device);
            Err(RenderError::Gpu("early".into()))
        });
        assert!(early.is_err());
        assert!(make().is_err());
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn test_device() -> Option<wgpu::Device> {
        pollster::block_on(async {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
            let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions::default()).await.ok()?;
            let descriptor =
                wgpu::DeviceDescriptor { required_limits: required_limits(&adapter.limits()), ..Default::default() };
            adapter.request_device(&descriptor).await.ok().map(|(device, _)| device)
        })
    }
}
