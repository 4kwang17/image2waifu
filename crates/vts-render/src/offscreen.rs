//! Offscreen rendering on a headless device, read back to an [`Image`].
//! Native only: mapping a buffer on the web completes on the event loop, so
//! a blocking read-back cannot exist there.

use std::sync::mpsc;

use vts_engine::{Frame, Rig};
use vts_model::{Canvas, Rect};

use crate::pixels;
use crate::{Image, RenderError, RenderOptions, Renderer, View};

/// The colour format offscreen renders use.
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Renders `frame` of `rig` offscreen and reads it back.
///
/// Creates a headless device for this one picture; to render many, build an
/// [`Offscreen`] once and call [`Offscreen::render`].
///
/// # Errors
///
/// [`RenderError::NoAdapter`] when the machine has no GPU and no software
/// renderer, and the errors of [`Offscreen::new`] and [`Offscreen::render`].
pub fn render_image(rig: &Rig, frame: &Frame, options: &RenderOptions) -> Result<Image, RenderError> {
    Offscreen::new(rig)?.render(frame, options)
}

/// A headless device with one model uploaded, for rendering many pictures of
/// it (a pose sheet, tests).
#[derive(Debug)]
pub struct Offscreen {
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: Renderer,
    canvas: Canvas,
    info: wgpu::AdapterInfo,
}

impl Offscreen {
    /// Picks an adapter, creates a device with [`crate::required_limits`] and
    /// uploads `rig`.
    ///
    /// The adapter is the one named by the `WGPU_ADAPTER_NAME` environment
    /// variable (a case-insensitive substring, e.g. `llvmpipe`) when it is
    /// set, else wgpu's default choice among the backends `WGPU_BACKEND`
    /// allows (all by default), else a software fallback adapter.
    ///
    /// # Errors
    ///
    /// [`RenderError::NoAdapter`], [`RenderError::Device`], the errors of
    /// [`Renderer::new`], and [`RenderError::Gpu`] for a GPU validation
    /// error while uploading.
    pub fn new(rig: &Rig) -> Result<Self, RenderError> {
        let (device, queue, info) = pollster::block_on(headless_device())?;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let renderer = Renderer::new(&device, &queue, rig, FORMAT);
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(RenderError::Gpu(error.to_string()));
        }
        Ok(Self { renderer: renderer?, device, queue, canvas: rig.model().canvas, info })
    }

    /// The adapter this renders on.
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.info
    }

    /// Renders `frame` (of the rig this was built for) and reads it back as
    /// straight alpha: the background cleared premultiplied, the parts drawn
    /// over it, then every pixel un-premultiplied (alpha 0 stays transparent
    /// black).
    ///
    /// # Errors
    ///
    /// [`RenderError::InvalidSize`] for a side of 0 or beyond the device's
    /// texture limit, [`RenderError::FrameMismatch`] for a frame of another
    /// model, and [`RenderError::Gpu`] when rendering or reading back fails.
    pub fn render(&mut self, frame: &Frame, options: &RenderOptions) -> Result<Image, RenderError> {
        let (width, height) = options.size.unwrap_or((self.canvas.width, self.canvas.height));
        let max = self.device.limits().max_texture_dimension_2d;
        if width == 0 || height == 0 || width > max || height > max {
            return Err(RenderError::InvalidSize { width, height, max });
        }
        let area = options.area.unwrap_or(Rect {
            x: 0.0,
            y: 0.0,
            width: self.canvas.width as f32,
            height: self.canvas.height as f32,
        });
        self.renderer.prepare(&self.queue, frame, &View::new(area, [width, height]))?;

        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let size = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
        let target = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vts-render offscreen"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let depth = crate::create_depth_stencil(&self.device, [width, height]);
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
        let row_bytes = width * 4;
        let padded_row = row_bytes.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vts-render readback"),
            size: u64::from(padded_row) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("vts-render offscreen"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(premultiplied(options.background)),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(crate::depth_stencil_attachment(&depth_view)),
                ..Default::default()
            });
            self.renderer.draw(&mut pass);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            size,
        );
        self.queue.submit([encoder.finish()]);
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(RenderError::Gpu(error.to_string()));
        }

        let slice = readback.slice(..);
        let (sender, receiver) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            // The receiver waits below; it cannot be gone.
            let _ = sender.send(result);
        });
        self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| RenderError::Gpu(e.to_string()))?;
        receiver
            .recv()
            .map_err(|e| RenderError::Gpu(e.to_string()))?
            .map_err(|e| RenderError::Gpu(format!("cannot map the read-back buffer: {e}")))?;
        let mut rgba = Vec::with_capacity(row_bytes as usize * height as usize);
        {
            let mapped = slice.get_mapped_range().map_err(|e| RenderError::Gpu(e.to_string()))?;
            for row in mapped.chunks_exact(padded_row as usize) {
                rgba.extend_from_slice(&row[..row_bytes as usize]);
            }
        }
        readback.unmap();
        pixels::unpremultiply(&mut rgba);
        Ok(Image { width, height, rgba })
    }
}

/// A straight-alpha colour, each channel clamped to `0..=1` (non-finite as
/// 0), premultiplied.
fn premultiplied(colour: [f32; 4]) -> wgpu::Color {
    let [r, g, b, a] = colour.map(|c| if c.is_finite() { f64::from(c.clamp(0.0, 1.0)) } else { 0.0 });
    wgpu::Color { r: r * a, g: g * a, b: b * a, a }
}

async fn headless_device() -> Result<(wgpu::Device, wgpu::Queue, wgpu::AdapterInfo), RenderError> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = match std::env::var("WGPU_ADAPTER_NAME") {
        Ok(name) => {
            let wanted = name.to_lowercase();
            let adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;
            let names: Vec<String> = adapters.iter().map(|a| a.get_info().name).collect();
            adapters.into_iter().find(|a| a.get_info().name.to_lowercase().contains(&wanted)).ok_or_else(|| {
                RenderError::NoAdapter(format!("WGPU_ADAPTER_NAME={name:?} matches none of {names:?}"))
            })?
        }
        Err(_) => {
            let options = wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::from_env().unwrap_or_default(),
                ..Default::default()
            };
            match instance.request_adapter(&options).await {
                Ok(adapter) => adapter,
                Err(first) => instance
                    .request_adapter(&wgpu::RequestAdapterOptions { force_fallback_adapter: true, ..options })
                    .await
                    .map_err(|_| RenderError::NoAdapter(first.to_string()))?,
            }
        }
    };
    let info = adapter.get_info();
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("vts-render offscreen"),
            required_limits: crate::required_limits(&adapter.limits()),
            ..Default::default()
        })
        .await
        .map_err(|e| RenderError::Device(format!("{} ({:?}): {e}", info.name, info.backend)))?;
    Ok((device, queue, info))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_background_is_cleared_premultiplied() {
        let c = premultiplied([1.0, 0.5, 0.0, 0.5]);
        assert_eq!((c.r, c.g, c.b, c.a), (0.5, 0.25, 0.0, 0.5));
        let c = premultiplied([2.0, f32::NAN, -1.0, 1.0]);
        assert_eq!((c.r, c.g, c.b, c.a), (1.0, 0.0, 0.0, 1.0));
    }
}
