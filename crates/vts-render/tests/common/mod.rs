//! Shared helpers for the renderer's tests: model building, a CPU reference
//! renderer, image comparison, and an offscreen device that skips the test
//! when the machine has no adapter.

#![allow(dead_code, reason = "each test binary uses a different part")]

use std::path::PathBuf;

use image::{Rgba, RgbaImage};
use vts_engine::{Frame, Rig};
use vts_model::{Mesh, Model, Part, Texture};
use vts_render::{Image, Offscreen, RenderError};

/// An offscreen renderer for `rig`, or `None` (with a message) when the
/// machine has no graphics adapter at all.
pub fn offscreen(rig: &Rig) -> Option<Offscreen> {
    match Offscreen::new(rig) {
        Ok(o) => {
            let info = o.adapter_info();
            eprintln!("adapter: {} ({:?}, {:?})", info.name, info.backend, info.device_type);
            Some(o)
        }
        Err(RenderError::NoAdapter(why)) => {
            eprintln!("skipped: {why}");
            None
        }
        Err(e) => panic!("cannot set up offscreen rendering: {e}"),
    }
}

/// An axis-aligned quad over canvas `(x, y, w, h)` sampling the normalized
/// atlas rect `uv = [u0, v0, u1, v1]`.
pub fn quad(x: f32, y: f32, w: f32, h: f32, uv: [f32; 4]) -> Mesh {
    grid(x, y, w, h, 1, 1, uv)
}

/// A `cols × rows` grid mesh over canvas `(x, y, w, h)` sampling atlas rect
/// `uv = [u0, v0, u1, v1]`.
pub fn grid(x: f32, y: f32, w: f32, h: f32, cols: u16, rows: u16, uv: [f32; 4]) -> Mesh {
    let mut positions = Vec::new();
    let mut uvs = Vec::new();
    for r in 0..=rows {
        for c in 0..=cols {
            let (s, t) = (f32::from(c) / f32::from(cols), f32::from(r) / f32::from(rows));
            positions.push([x + w * s, y + h * t]);
            uvs.push([uv[0] + (uv[2] - uv[0]) * s, uv[1] + (uv[3] - uv[1]) * t]);
        }
    }
    let stride = cols + 1;
    let mut indices = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let i = r * stride + c;
            indices.extend([i, i + 1, i + stride, i + stride, i + 1, i + stride + 1]);
        }
    }
    Mesh { texture: 0, positions, uvs, indices }
}

pub fn part(id: &str, mesh: Mesh) -> Part {
    Part { id: id.to_owned(), parent: None, mesh, opacity: 1.0, morphs: Vec::new(), clip: Vec::new() }
}

/// A `w × h` straight-alpha page from a per-texel colour function.
pub fn page(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 4]) -> Texture {
    let img = RgbaImage::from_fn(w, h, |x, y| Rgba(f(x, y)));
    Texture::from_image(&img).expect("encode page")
}

/// A model with no parameters, on a `w × h` canvas.
pub fn model(w: u32, h: u32) -> Model {
    Model::new("test", w, h)
}

/// The renderer's semantics on the CPU, for test models drawn at one canvas
/// pixel per output pixel: a part covers the pixels whose centre lies in one
/// of its triangles (each pixel once), samples its page bilinearly at the
/// base level (premultiplied), multiplies by its opacity and blends over;
/// a clipped part draws only where one of its masks samples alpha × opacity
/// ≥ 0.5. Returns premultiplied RGBA8, quantized after every part as an
/// 8-bit target is.
pub fn reference(rig: &Rig, frame: &Frame, background: [f32; 4]) -> Vec<u8> {
    let canvas = rig.model().canvas;
    let (w, h) = (canvas.width as usize, canvas.height as usize);
    let pages: Vec<Page> = rig.model().textures.iter().map(Page::new).collect();
    let a = background[3];
    let clear = [background[0] * a, background[1] * a, background[2] * a, a].map(|c| (c * 255.0).round() as u8);
    let mut dst: Vec<[u8; 4]> = vec![clear; w * h];
    let opacity = frame.opacities();
    for i in rig.draw_order() {
        if opacity[i] <= 0.0 {
            continue;
        }
        let masks = rig.clip_masks(i);
        let allowed = if masks.is_empty() {
            None
        } else {
            let mut allowed = vec![false; w * h];
            for &m in masks {
                cover(rig, frame, &pages, m, w, h, |px, texel| {
                    if texel[3] * opacity[m] >= 0.5 {
                        allowed[px] = true;
                    }
                });
            }
            Some(allowed)
        };
        cover(rig, frame, &pages, i, w, h, |px, texel| {
            if allowed.as_ref().is_some_and(|a| !a[px]) {
                return;
            }
            let src = texel.map(|c| c * opacity[i]);
            let d = &mut dst[px];
            for c in 0..4 {
                let v = src[c] + f32::from(d[c]) / 255.0 * (1.0 - src[3]);
                d[c] = (v * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        });
    }
    dst.into_iter().flatten().collect()
}

/// Calls `f(pixel index, premultiplied texel)` once for each pixel part `i`
/// covers.
fn cover(rig: &Rig, frame: &Frame, pages: &[Page], i: usize, w: usize, h: usize, mut f: impl FnMut(usize, [f32; 4])) {
    let mesh = rig.mesh(i);
    let page = &pages[mesh.texture as usize];
    let pos = frame.part(i).positions;
    let mut done = vec![false; w * h];
    for tri in mesh.indices.as_chunks::<3>().0 {
        let [a, b, c] = tri.map(usize::from);
        let p = [pos[a], pos[b], pos[c]].map(|p| [f64::from(p[0]), f64::from(p[1])]);
        let area = edge(p[0], p[1], p[2]);
        if area == 0.0 {
            continue;
        }
        let x0 = p.iter().map(|q| q[0]).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
        let x1 = (p.iter().map(|q| q[0]).fold(f64::NEG_INFINITY, f64::max).ceil() as usize).min(w);
        let y0 = p.iter().map(|q| q[1]).fold(f64::INFINITY, f64::min).floor().max(0.0) as usize;
        let y1 = (p.iter().map(|q| q[1]).fold(f64::NEG_INFINITY, f64::max).ceil() as usize).min(h);
        for y in y0..y1 {
            for x in x0..x1 {
                let px = y * w + x;
                if done[px] {
                    continue;
                }
                let q = [x as f64 + 0.5, y as f64 + 0.5];
                let l = [edge(p[1], p[2], q) / area, edge(p[2], p[0], q) / area, edge(p[0], p[1], q) / area];
                if l.iter().any(|&v| v < -1e-9) {
                    continue;
                }
                done[px] = true;
                let uv = [a, b, c].iter().zip(l).fold([0.0f64; 2], |acc, (&k, l)| {
                    let t = mesh.uvs[k];
                    [acc[0] + l * f64::from(t[0]), acc[1] + l * f64::from(t[1])]
                });
                f(px, page.sample(uv));
            }
        }
    }
}

fn edge(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// A page, premultiplied as the renderer uploads it, in `0..=1` floats.
struct Page {
    w: usize,
    h: usize,
    texels: Vec<[f32; 4]>,
}

impl Page {
    fn new(texture: &Texture) -> Self {
        let img = texture.decode().expect("decode page");
        let texels = img
            .pixels()
            .map(|p| {
                let a = u32::from(p[3]);
                let pm = |c: u8| ((u32::from(c) * a + 127) / 255) as f32 / 255.0;
                [pm(p[0]), pm(p[1]), pm(p[2]), a as f32 / 255.0]
            })
            .collect();
        Self { w: img.width() as usize, h: img.height() as usize, texels }
    }

    /// Bilinear, clamped to the edge.
    fn sample(&self, uv: [f64; 2]) -> [f32; 4] {
        let x = uv[0] * self.w as f64 - 0.5;
        let y = uv[1] * self.h as f64 - 0.5;
        let (fx, fy) = (x - x.floor(), y - y.floor());
        let ix = |i: f64| (i as isize).clamp(0, self.w as isize - 1) as usize;
        let iy = |i: f64| (i as isize).clamp(0, self.h as isize - 1) as usize;
        let (x0, x1, y0, y1) = (ix(x.floor()), ix(x.floor() + 1.0), iy(y.floor()), iy(y.floor() + 1.0));
        let t = |x: usize, y: usize| self.texels[y * self.w + x];
        let mut out = [0.0f32; 4];
        for (c, o) in out.iter_mut().enumerate() {
            let top = f64::from(t(x0, y0)[c]) * (1.0 - fx) + f64::from(t(x1, y0)[c]) * fx;
            let bottom = f64::from(t(x0, y1)[c]) * (1.0 - fx) + f64::from(t(x1, y1)[c]) * fx;
            *o = (top * (1.0 - fy) + bottom * fy) as f32;
        }
        out
    }
}

/// `image` premultiplied again (the renderer un-premultiplies on read-back).
pub fn premultiplied(image: &Image) -> Vec<u8> {
    image
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| {
            let a = u32::from(p[3]);
            let pm = |c: u8| ((u32::from(c) * a + 127) / 255) as u8;
            [pm(p[0]), pm(p[1]), pm(p[2]), p[3]]
        })
        .collect()
}

/// How far a rendered image is from the reference, premultiplied.
#[derive(Debug)]
pub struct Diff {
    /// The largest channel difference.
    pub max: u8,
    /// Pixels with a channel off by more than the tolerance.
    pub over: usize,
    /// The first such pixel: `(x, y, rendered, reference)`.
    pub first: Option<(usize, usize, [u8; 4], [u8; 4])>,
    /// The pixel with the largest difference, likewise.
    pub worst: Option<(usize, usize, [u8; 4], [u8; 4])>,
}

pub fn diff(image: &Image, reference: &[u8], tolerance: u8) -> Diff {
    let got = premultiplied(image);
    assert_eq!(got.len(), reference.len(), "image size");
    let mut d = Diff { max: 0, over: 0, first: None, worst: None };
    let w = image.width as usize;
    for (i, (g, r)) in got.as_chunks::<4>().0.iter().zip(reference.as_chunks::<4>().0).enumerate() {
        let m = g.iter().zip(r).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0);
        let at = (i % w, i / w, [g[0], g[1], g[2], g[3]], [r[0], r[1], r[2], r[3]]);
        if m > d.max {
            d.max = m;
            d.worst = Some(at);
        }
        if m > tolerance {
            d.over += 1;
            d.first.get_or_insert(at);
        }
    }
    d
}

/// The straight-alpha pixel at `(x, y)`.
pub fn pixel(image: &Image, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * image.width + x) * 4) as usize;
    [image.rgba[i], image.rgba[i + 1], image.rgba[i + 2], image.rgba[i + 3]]
}

/// `workspace/out/render-tests/<name>.png` (gitignored), for looking at.
pub fn save(name: &str, image: &Image) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../workspace/out/render-tests");
    std::fs::create_dir_all(&dir).expect("create output dir");
    let path = dir.join(format!("{name}.png"));
    let img = RgbaImage::from_raw(image.width, image.height, image.rgba.clone()).expect("image size");
    img.save(&path).expect("write png");
    path
}

/// Saves the reference too, as straight alpha, beside the render.
pub fn save_reference(name: &str, w: u32, h: u32, premultiplied: &[u8]) -> PathBuf {
    let mut rgba = premultiplied.to_vec();
    for p in rgba.as_chunks_mut::<4>().0 {
        let a = u32::from(p[3]);
        for c in &mut p[..3] {
            // Alpha 0 leaves transparent black.
            *c = (u32::from(*c) * 255 + a / 2).checked_div(a).map_or(0, |v| v.min(255)) as u8;
        }
    }
    save(name, &Image { width: w, height: h, rgba })
}
