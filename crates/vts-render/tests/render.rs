//! Synthetic models rendered on the GPU and compared pixel by pixel with the
//! CPU reference in `common`. Each test is skipped with a message when the
//! machine has no graphics adapter (software Vulkan such as lavapipe counts).

mod common;

use common::{diff, grid, model, offscreen, page, part, pixel, quad, reference, save, save_reference};
use vts_engine::Rig;
use vts_model::{Model, param};
use vts_render::{RenderError, RenderOptions};

/// Channel tolerance against the reference: rounding in blending and in the
/// read-back's un-premultiply and re-premultiply.
const TOLERANCE: u8 = 2;

fn near(a: [u8; 4], b: [u8; 4], tolerance: u8) -> bool {
    a.iter().zip(b).all(|(x, y)| x.abs_diff(y) <= tolerance)
}

/// Renders `model` at its canvas size, compares it with the reference and
/// returns the render, or `None` when there is no adapter.
#[track_caller]
fn check(name: &str, model: Model, background: [f32; 4]) -> Option<vts_render::Image> {
    let rig = Rig::new(model).expect("valid model");
    let frame = rig.new_frame();
    let mut gpu = offscreen(&rig)?;
    let image = gpu.render(&frame, &RenderOptions { background, ..RenderOptions::default() }).expect("render");
    let expected = reference(&rig, &frame, background);
    let d = diff(&image, &expected, TOLERANCE);
    let path = save(name, &image);
    save_reference(&format!("{name}-reference"), image.width, image.height, &expected);
    eprintln!("{name}: {d:?} ({})", path.display());
    assert_eq!(d.over, 0, "{name}: {d:?}");
    Some(image)
}

/// A 64 × 64 canvas: an opaque gradient backdrop, a soft white circle mask
/// (alpha 255 inside radius 14, ramping to 0 at 26, so the clip edge sits at
/// the 0.5 crossing near radius 20) and a striped quad clipped to it.
fn circle_model(mask_opacity: f32) -> Model {
    let mut m = model(64, 64);
    // Page 0: backdrop (left half) and stripes (right half), 64 × 64 each.
    m.textures.push(page(128, 64, |x, y| {
        if x < 64 {
            [(x * 4) as u8, (y * 4) as u8, 96, 255]
        } else {
            [255, if (x / 4) % 2 == 0 { 40 } else { 200 }, 0, 255]
        }
    }));
    // Page 1: the mask.
    m.textures.push(page(64, 64, |x, y| {
        let r = ((x as f32 + 0.5 - 32.0).powi(2) + (y as f32 + 0.5 - 32.0).powi(2)).sqrt();
        let alpha = ((26.0 - r) / 12.0).clamp(0.0, 1.0);
        [255, 255, 255, (alpha * 255.0).round() as u8]
    }));
    m.parts.push(part("backdrop", quad(0.0, 0.0, 64.0, 64.0, [0.0, 0.0, 0.5, 1.0])));
    let mut eye = part("eye", quad(0.0, 0.0, 64.0, 64.0, [0.0, 0.0, 1.0, 1.0]));
    eye.mesh.texture = 1;
    eye.opacity = mask_opacity;
    m.parts.push(eye);
    let mut iris = part("iris", grid(0.0, 0.0, 64.0, 64.0, 4, 4, [0.5, 0.0, 1.0, 1.0]));
    iris.clip = vec!["eye".to_owned()];
    m.parts.push(iris);
    m
}

#[test]
fn a_quad_is_clipped_to_a_circle_mask() {
    let Some(image) = check("circle-clip", circle_model(1.0), [0.0; 4]) else { return };
    // Stripes in the middle, the backdrop in the corners, and a ring of the
    // mask's own soft white between radius 20 and 26.
    let centre = pixel(&image, 32, 32);
    assert_eq!(centre[0], 255, "{centre:?}");
    assert!(centre[1] == 40 || centre[1] == 200, "{centre:?}");
    assert_eq!(pixel(&image, 2, 2), [8, 8, 96, 255]);
    let ring = pixel(&image, 32 + 22, 32);
    assert!(ring[2] > 96, "the mask's white shows outside the clip: {ring:?}");
}

#[test]
fn a_mask_with_opacity_zero_hides_what_it_clips() {
    let Some(image) = check("circle-clip-mask-opacity-0", circle_model(0.0), [0.0; 4]) else { return };
    // Neither the mask nor the clipped stripes: only the backdrop.
    assert_eq!(pixel(&image, 32, 32), [128, 128, 96, 255]);
}

#[test]
fn a_faint_mask_covers_nothing_but_still_draws_itself() {
    // Opacity 0.4: alpha × opacity never reaches 0.5, so nothing is clipped
    // in, but the mask draws at 0.4 in its own slot.
    let Some(image) = check("circle-clip-mask-opacity-0.4", circle_model(0.4), [0.0; 4]) else { return };
    let centre = pixel(&image, 32, 32);
    assert!(centre[2] > 96 && centre[2] < 255, "{centre:?}");
}

/// Overlapping translucent parts on two pages: a single triangle (an odd
/// index count, so the next part's indices are padded), a red quad at
/// alpha 0.6 and a blue grid at alpha 0.5 with part opacity 0.7.
fn overlap_model() -> Model {
    let mut m = model(64, 48);
    m.textures.push(page(32, 24, |_, _| [255, 0, 0, 153]));
    m.textures.push(page(32, 24, |x, _| [0, (x * 8) as u8, 255, 128]));
    let mut tri = part(
        "triangle",
        vts_model::Mesh {
            texture: 0,
            // The long edge passes through no pixel centre, so no tie-breaking
            // rule decides its pixels.
            positions: vec![[0.0, 0.0], [16.0, 0.0], [0.0, 15.0]],
            uvs: vec![[0.0, 0.0], [0.5, 0.0], [0.0, 0.625]],
            indices: vec![0, 1, 2],
        },
    );
    tri.opacity = 0.5;
    m.parts.push(tri);
    m.parts.push(part("red", quad(8.0, 8.0, 32.0, 24.0, [0.0, 0.0, 1.0, 1.0])));
    let mut blue = part("blue", grid(24.0, 16.0, 32.0, 24.0, 4, 3, [0.0, 0.0, 1.0, 1.0]));
    blue.mesh.texture = 1;
    blue.opacity = 0.7;
    m.parts.push(blue);
    m
}

#[test]
fn overlapping_translucent_quads_blend_premultiplied() {
    let Some(image) = check("overlap-transparent", overlap_model(), [0.0; 4]) else { return };
    // Red alone: straight red at alpha 0.6, exactly as painted.
    assert_eq!(pixel(&image, 12, 12), [255, 0, 0, 153]);
    // Nothing: transparent black.
    assert_eq!(pixel(&image, 60, 4), [0, 0, 0, 0]);
    // Blue (0.5 × 0.7 = 0.35) over red (0.6): alpha 0.35 + 0.6 · 0.65 = 0.74.
    let both = pixel(&image, 30, 20);
    assert!(both[3].abs_diff(189) <= 1, "{both:?}");
}

#[test]
fn translucent_quads_over_an_opaque_background() {
    let Some(image) = check("overlap-on-grey", overlap_model(), [0.5, 0.5, 0.5, 1.0]) else { return };
    // 0.5 · 255 rounds either way, depending on the GPU.
    assert!(near(pixel(&image, 60, 4), [128, 128, 128, 255], 1), "{:?}", pixel(&image, 60, 4));
    assert_eq!(pixel(&image, 12, 12)[3], 255);
}

/// 300 clip groups, more than the 255 stencil references: cell `k` of a
/// 20 × 15 grid of 8 px cells has a 6 × 6 mask, and a full-canvas quad of
/// colour `(k + 150) mod 300` is clipped to it. A stale stencil value (no
/// reset, or a reference wrapped to 0) would let some quad paint outside its
/// cell.
fn many_clips_model() -> Model {
    let (cols, rows) = (20u32, 15u32);
    let mut m = model(cols * 8, rows * 8);
    let colour = |k: u32| [(40 + 10 * (k % cols)) as u8, (40 + 13 * (k / cols)) as u8, ((k * 37) % 256) as u8, 255];
    m.textures.push(page(cols * 8, rows * 8, |x, y| colour(y / 8 * cols + x / 8)));
    let (pw, ph) = ((cols * 8) as f32, (rows * 8) as f32);
    for k in 0..cols * rows {
        let (cx, cy) = ((k % cols * 8) as f32, (k / cols * 8) as f32);
        let uv = [(cx + 1.0) / pw, (cy + 1.0) / ph, (cx + 7.0) / pw, (cy + 7.0) / ph];
        m.parts.push(part(&format!("mask{k}"), quad(cx + 1.0, cy + 1.0, 6.0, 6.0, uv)));
        let j = (k + 150) % (cols * rows);
        let centre = [((j % cols * 8) as f32 + 4.0) / pw, ((j / cols * 8) as f32 + 4.0) / ph];
        let mut fill = part(&format!("fill{k}"), quad(0.0, 0.0, pw, ph, [0.0; 4]));
        fill.mesh.uvs = vec![centre; 4];
        fill.clip = vec![format!("mask{k}")];
        m.parts.push(fill);
    }
    m
}

#[test]
fn more_than_255_clipped_parts_reset_the_stencil() {
    let Some(image) = check("many-clips", many_clips_model(), [0.0; 4]) else { return };
    // Cell borders stay transparent; cell 260 (after the reset) holds the
    // colour of cell 110.
    assert_eq!(pixel(&image, 8 * 20 - 1, 8 * 15 - 1), [0, 0, 0, 0]);
    let cell = 260;
    let (x, y) = (cell % 20 * 8 + 3, cell / 20 * 8 + 3);
    assert_eq!(pixel(&image, x, y), [40 + 10 * (110 % 20), 40 + 13 * (110 / 20), ((110 * 37) % 256) as u8, 255]);
}

#[test]
fn opacity_follows_the_frame() {
    // A part faded by a morph on ParamCheek: invisible at 0, half at 0.5.
    let mut m = model(16, 16);
    m.parameters.push(param::standard(param::CHEEK).unwrap().to_parameter());
    m.textures.push(page(16, 16, |_, _| [0, 255, 0, 255]));
    let mut blush = part("blush", quad(0.0, 0.0, 16.0, 16.0, [0.0, 0.0, 1.0, 1.0]));
    blush.morphs.push(vts_model::Morph {
        axes: vec![vts_model::Axis { param: param::CHEEK.to_owned(), stops: vec![0.0, 1.0] }],
        keys: vec![
            vts_model::MorphKey { offsets: Vec::new(), opacity: Some(0.0) },
            vts_model::MorphKey { offsets: Vec::new(), opacity: Some(1.0) },
        ],
    });
    m.parts.push(blush);
    let rig = Rig::new(m).unwrap();
    let Some(mut gpu) = offscreen(&rig) else { return };
    let mut params = rig.params();
    let options = RenderOptions::default();
    assert_eq!(pixel(&gpu.render(&rig.evaluate(&params), &options).unwrap(), 8, 8), [0, 0, 0, 0]);
    params.set_id(param::CHEEK, 0.5);
    let half = pixel(&gpu.render(&rig.evaluate(&params), &options).unwrap(), 8, 8);
    assert_eq!((half[1], half[3].abs_diff(128) <= 1), (255, true), "{half:?}");
}

#[test]
fn sizes_areas_and_errors() {
    let rig = Rig::new(overlap_model()).unwrap();
    let Some(mut gpu) = offscreen(&rig) else { return };
    let frame = rig.new_frame();
    // Twice the canvas: the red quad's inside is still red.
    let big = gpu.render(&frame, &RenderOptions { size: Some((128, 96)), ..Default::default() }).unwrap();
    assert_eq!((big.width, big.height), (128, 96));
    assert_eq!(pixel(&big, 24, 24), [255, 0, 0, 153]);
    // A wide output letterboxes: the left quarter is empty.
    let wide = gpu.render(&frame, &RenderOptions { size: Some((128, 48)), ..Default::default() }).unwrap();
    assert_eq!(pixel(&wide, 10, 24), [0, 0, 0, 0]);
    assert_eq!(pixel(&wide, 32 + 12, 12), [255, 0, 0, 153]);
    // An area zooms in on the red quad's top-left corner.
    let area = vts_model::Rect { x: 8.0, y: 8.0, width: 8.0, height: 8.0 };
    let zoom = gpu.render(&frame, &RenderOptions { size: Some((32, 32)), area: Some(area), ..Default::default() });
    assert_eq!(pixel(&zoom.unwrap(), 1, 1), [255, 0, 0, 153]);
    // Errors, not panics.
    let err = gpu.render(&frame, &RenderOptions { size: Some((0, 10)), ..Default::default() }).unwrap_err();
    assert!(matches!(err, RenderError::InvalidSize { .. }), "{err}");
    let other = Rig::new(circle_model(1.0)).unwrap();
    let err = gpu.render(&other.new_frame(), &RenderOptions::default()).unwrap_err();
    assert!(matches!(err, RenderError::FrameMismatch { .. }), "{err}");
}

/// A frame whose totals match but whose parts split the vertices
/// differently ([3, 4, 20] here, [4, 3, 20] there) is another model's too:
/// drawn, it would garble every triangle.
#[test]
fn a_frame_with_the_same_totals_split_differently_is_refused() {
    let rig = Rig::new(overlap_model()).unwrap();
    let Some(mut gpu) = offscreen(&rig) else { return };
    let mut swapped = overlap_model();
    let (tri, red) = (swapped.parts[0].mesh.clone(), swapped.parts[1].mesh.clone());
    swapped.parts[0].mesh = red;
    swapped.parts[1].mesh = tri;
    let other = Rig::new(swapped).unwrap();
    assert_eq!(other.vertex_count(), rig.vertex_count());
    let err = gpu.render(&other.new_frame(), &RenderOptions::default()).unwrap_err();
    assert!(matches!(err, RenderError::FrameMismatch { .. }), "{err}");
}

/// A part with the format's maximum of 65 536 vertices whose triangles use
/// the last one, vertex 65 535: the index WebGL2 would take for a primitive
/// restart if it reached the GPU as a 16-bit index.
#[test]
fn a_part_with_65536_vertices_draws_its_last_vertex() {
    let mut m = model(16, 16);
    m.textures.push(page(4, 4, |_, _| [0, 200, 0, 255]));
    let n = usize::from(u16::MAX) + 1;
    let mut mesh =
        vts_model::Mesh { texture: 0, positions: vec![[0.0, 0.0]; n], uvs: vec![[0.5, 0.5]; n], indices: vec![] };
    let last = u16::MAX;
    mesh.positions[n - 3] = [16.0, 16.0];
    mesh.positions[n - 2] = [16.0, 0.0];
    mesh.positions[n - 1] = [0.0, 16.0];
    mesh.indices = vec![0, last - 1, last, last, last - 1, last - 2];
    m.parts.push(part("dense", mesh));
    let Some(image) = check("dense-part", m, [0.0; 4]) else { return };
    // Both triangles use vertex 65 535: the top-left one and the
    // bottom-right one.
    assert_eq!(pixel(&image, 2, 10), [0, 200, 0, 255]);
    assert_eq!(pixel(&image, 13, 13), [0, 200, 0, 255]);
}

#[test]
fn a_model_without_parts_renders_the_background() {
    let Some(image) = check("empty", model(8, 4), [1.0, 0.0, 0.0, 0.5]) else { return };
    assert!(image.rgba.as_chunks::<4>().0.iter().all(|&p| near(p, [255, 0, 0, 128], 1)), "{:?}", &image.rgba[..4]);
}

#[test]
fn a_corrupt_page_is_an_error() {
    let mut m = circle_model(1.0);
    // A valid header with garbage after it: validation reads only the header.
    let png = &mut m.textures[1].png;
    let len = png.len();
    png[40..len - 12].fill(0x5a);
    let rig = Rig::new(m).expect("the header still validates");
    match vts_render::render_image(&rig, &rig.new_frame(), &RenderOptions::default()) {
        Err(RenderError::Texture { page: 1, .. }) => {}
        Err(RenderError::NoAdapter(why)) => eprintln!("skipped: {why}"),
        other => panic!("expected a texture error, got {other:?}"),
    }
}
