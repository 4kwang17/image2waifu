//! Renders vtuber-studio models: back to front, premultiplied alpha, clip
//! masks through the stencil buffer, on wgpu for native targets and the
//! browser alike.
//!
//! A skeleton for now: [`render_image`] returns [`RenderError::NotImplemented`].
//! The plan is the "Renderer" section of `docs/design/rig.md`. The renderer
//! consumes a [`Rig`] for static data (meshes, textures, clip masks) and a
//! [`Frame`] for per-frame positions and opacity.

use vts_engine::{Frame, Rig};

/// What to render.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderOptions {
    /// Output size in pixels; `None` uses the model's canvas size.
    pub size: Option<(u32, u32)>,
    /// Straight-alpha RGBA clear colour, each `0..=1`; transparent by default.
    pub background: [f32; 4],
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self { size: None, background: [0.0; 4] }
    }
}

/// A rendered picture: straight-alpha RGBA8, rows top to bottom.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Debug, thiserror::Error)]
pub enum RenderError {
    #[error("rendering is not implemented yet (planned in docs/design/rig.md)")]
    NotImplemented,
}

/// Renders `frame` of `rig` offscreen.
pub fn render_image(rig: &Rig, frame: &Frame, options: &RenderOptions) -> Result<Image, RenderError> {
    let _ = (rig, frame, options);
    Err(RenderError::NotImplemented)
}
