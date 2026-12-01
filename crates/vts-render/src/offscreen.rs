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
    /// Bytes one read-back buffer may hold: the device's `max_buffer_size`
    /// (256 MiB under WebGL2's limits, less than a 16 384 px square picture),
    /// so larger pictures are read back in bands of rows.
    readback_limit: u64,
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
    /// [`RenderError::NoAdapter`], [`RenderError::AdapterNotFound`],
    /// [`RenderError::Device`], the errors of [`Renderer::new`], and
    /// [`RenderError::Gpu`] for a GPU error (validation, out of memory)
    /// while uploading.
    pub fn new(rig: &Rig) -> Result<Self, RenderError> {
        let (device, queue, info) = pollster::block_on(headless_device())?;
        let renderer = crate::catch_gpu_errors(&device, || Renderer::new(&device, &queue, rig, FORMAT))?;
        let readback_limit = device.limits().max_buffer_size;
        Ok(Self { renderer, device, queue, canvas: rig.model().canvas, info, readback_limit })
    }

    /// The adapter this renders on.
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.info
    }

    /// Renders `frame` (of the rig this was built for) and reads it back as
    /// straight alpha: the background cleared premultiplied, the parts drawn
    /// over it, then every pixel un-premultiplied (alpha 0 stays transparent
    /// black). Every side up to the device's texture limit works: a picture
    /// larger than one read-back buffer may hold is read back in bands.
    ///
    /// # Errors
    ///
    /// [`RenderError::InvalidSize`] for a side of 0 or beyond the device's
    /// texture limit, [`RenderError::FrameMismatch`] for a frame of another
    /// model, and [`RenderError::Gpu`] when rendering or reading back fails
    /// (validation, out of memory).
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
        let row_bytes = width * 4;
        let padded_row = row_bytes.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let band = band_rows(padded_row, height, self.readback_limit);
        let (device, queue) = (&self.device, &self.queue);
        let renderer = &mut self.renderer;

        let (target, readback) = crate::catch_gpu_errors(device, || {
            renderer.prepare(queue, frame, &View::new(area, [width, height]))?;
            let target = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("vts-render offscreen"),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
            let depth = crate::create_depth_stencil(device, [width, height]);
            let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vts-render readback"),
                size: u64::from(padded_row) * u64::from(band),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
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
                renderer.draw(&mut pass);
            }
            queue.submit([encoder.finish()]);
            Ok((target, readback))
        })?;

        let mut rgba = Vec::with_capacity(row_bytes as usize * height as usize);
        let mut y = 0;
        while y < height {
            let rows = band.min(height - y);
            crate::catch_gpu_errors(device, || {
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: &target,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x: 0, y, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &readback,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(padded_row),
                            rows_per_image: Some(rows),
                        },
                    },
                    wgpu::Extent3d { width, height: rows, depth_or_array_layers: 1 },
                );
                queue.submit([encoder.finish()]);
                Ok(())
            })?;
            read_rows(device, &readback, u64::from(padded_row) * u64::from(rows), padded_row, row_bytes, &mut rgba)?;
            y += rows;
        }
        pixels::unpremultiply(&mut rgba);
        Ok(Image { width, height, rgba })
    }
}

/// Rows per read-back band: as many `padded_row`-byte rows as fit in `limit`
/// bytes, at least 1 and at most `height`.
fn band_rows(padded_row: u32, height: u32, limit: u64) -> u32 {
    let fit = limit / u64::from(padded_row.max(1));
    fit.clamp(1, u64::from(height.max(1))) as u32
}

/// Maps the first `bytes` of `buffer`, appends the first `row_bytes` of each
/// `padded_row`-byte row to `out`, and unmaps it again.
fn read_rows(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    bytes: u64,
    padded_row: u32,
    row_bytes: u32,
    out: &mut Vec<u8>,
) -> Result<(), RenderError> {
    let slice = buffer.slice(..bytes);
    let (sender, receiver) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        // The receiver waits below; it cannot be gone.
        let _ = sender.send(result);
    });
    device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| RenderError::Gpu(e.to_string()))?;
    receiver
        .recv()
        .map_err(|e| RenderError::Gpu(e.to_string()))?
        .map_err(|e| RenderError::Gpu(format!("cannot map the read-back buffer: {e}")))?;
    {
        let mapped = slice.get_mapped_range().map_err(|e| RenderError::Gpu(e.to_string()))?;
        for row in mapped.chunks_exact(padded_row as usize) {
            out.extend_from_slice(&row[..row_bytes as usize]);
        }
    }
    buffer.unmap();
    Ok(())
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
            adapters
                .into_iter()
                .find(|a| a.get_info().name.to_lowercase().contains(&wanted))
                .ok_or(RenderError::AdapterNotFound { name, available: names })?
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

    #[test]
    fn read_back_bands_fit_one_buffer() {
        let webgl2 = wgpu::Limits::downlevel_webgl2_defaults().max_buffer_size;
        // 9000 × 9000 px: 36 032 padded bytes per row, 324 MB in all, more
        // than WebGL2's 256 MiB per buffer.
        let padded = (9000 * 4u32).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let band = band_rows(padded, 9000, webgl2);
        assert!(u64::from(band) * u64::from(padded) <= webgl2 && band < 9000, "{band}");
        assert!(u64::from(band + 1) * u64::from(padded) > webgl2);
        assert_eq!(band_rows(256, 10, webgl2), 10, "a small picture is one band");
        assert_eq!(band_rows(1024, 10, 100), 1, "at least one row");
    }

    /// A picture read back in bands of 7 rows equals one read back at once.
    #[test]
    fn a_picture_read_back_in_bands_matches_one_read_at_once() {
        let mut model = vts_model::Model::new("bands", 61, 45);
        let page = image::RgbaImage::from_fn(8, 8, |x, y| image::Rgba([(x * 30) as u8, (y * 30) as u8, 200, 255]));
        model.textures.push(vts_model::Texture::from_image(&page).unwrap());
        model.parts.push(vts_model::Part {
            id: "quad".into(),
            parent: None,
            mesh: vts_model::Mesh {
                texture: 0,
                positions: vec![[3.0, 2.0], [58.0, 5.0], [6.0, 43.0], [55.0, 40.0]],
                uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
                indices: vec![0, 1, 2, 2, 1, 3],
            },
            opacity: 0.8,
            morphs: Vec::new(),
            clip: Vec::new(),
        });
        let rig = Rig::new(model).unwrap();
        let mut gpu = match Offscreen::new(&rig) {
            Ok(gpu) => gpu,
            Err(RenderError::NoAdapter(why)) => return eprintln!("skipped: {why}"),
            Err(e) => panic!("{e}"),
        };
        let frame = rig.new_frame();
        let options = RenderOptions { background: [0.1, 0.2, 0.3, 0.5], ..RenderOptions::default() };
        let whole = gpu.render(&frame, &options).unwrap();
        gpu.readback_limit = 7 * 256;
        let banded = gpu.render(&frame, &options).unwrap();
        assert_eq!((banded.width, banded.height), (61, 45));
        assert!(whole == banded, "the bands differ from the whole picture");
        let at = |x: usize, y: usize| &whole.rgba[(y * 61 + x) * 4..][..4];
        assert_ne!(at(30, 22), at(0, 0), "the quad is drawn over the background");
    }
}
