//! Glasses on the real pictures (`docs/design/rig.md` 3.1). The layer sets
//! the mapper wrote (`workspace/sample-layers`, `workspace/silver-layers`,
//! gitignored) are checked when present; See-through's own outputs, when
//! `VTS_SEETHROUGH_OUTPUTS` names the folder holding them (`test_image/`,
//! the sample, and `silver/`), are mapped again here. Each part is skipped
//! with a message when its data is absent.

use std::fs;
use std::path::{Path, PathBuf};

use image::{Rgba, RgbaImage};
use vts_layers::{LayerSet, Role, Side, seethrough};

fn workspace(name: &str) -> Option<PathBuf> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../workspace").join(name);
    if dir.join("face.png").is_file() {
        return Some(dir);
    }
    eprintln!("skipped: no layer set at workspace/{name}");
    None
}

fn outputs(name: &str) -> Option<PathBuf> {
    let Some(root) = std::env::var_os("VTS_SEETHROUGH_OUTPUTS") else {
        eprintln!("skipped: VTS_SEETHROUGH_OUTPUTS is not set");
        return None;
    };
    let dir = PathBuf::from(root).join(name);
    if dir.join("face.png").is_file() && dir.join("src_img.png").is_file() {
        return Some(dir);
    }
    eprintln!("skipped: no See-through output at {}", dir.display());
    None
}

fn opaque(img: &RgbaImage) -> usize {
    img.pixels().filter(|p| p[3] >= 128).count()
}

fn centre(img: &RgbaImage, threshold: u8) -> [f32; 2] {
    let (mut sx, mut sy, mut n) = (0.0, 0.0, 0.0);
    for (x, y, p) in img.enumerate_pixels() {
        if p[3] >= threshold {
            sx += x as f32;
            sy += y as f32;
            n += 1.0;
        }
    }
    [sx / n, sy / n]
}

#[test]
fn the_mapped_sets_keep_the_glasses_their_pictures_show() {
    if let Some(dir) = workspace("sample-layers") {
        let set = LayerSet::load_dir(&dir).unwrap();
        let glasses = set.get(Role::Eyewear).expect("the sample wears round glasses");
        assert!(opaque(glasses) > 2000, "{} opaque px", opaque(glasses));
        // Centred between the eyes, about their height.
        let l = centre(set.get(Role::Eye(Side::Left)).unwrap(), 128);
        let r = centre(set.get(Role::Eye(Side::Right)).unwrap(), 128);
        let g = centre(glasses, 128);
        assert!((g[0] - (l[0] + r[0]) / 2.0).abs() < 30.0 && (g[1] - (l[1] + r[1]) / 2.0).abs() < 60.0, "{g:?}");
        let mapping: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(dir.join("mapping.json")).unwrap()).unwrap();
        assert_eq!(mapping["merged"]["eyewear"], serde_json::json!(["eyewear"]), "regenerate an older set");
        assert!(mapping["dropped"].as_array().unwrap().iter().all(|d| !d.as_str().unwrap().starts_with("eyewear")));
    }
    if let Some(dir) = workspace("silver-layers") {
        let set = LayerSet::load_dir(&dir).unwrap();
        assert!(set.get(Role::Eyewear).is_none(), "silver wears no glasses");
    }
}

/// Round glasses as See-through might paint them on a face that wears
/// none: a dark frame 3 px wide about each eye white's box (split at the
/// whites' centre line), a bridge, and a faint tint.
fn fake_glasses(eyewhite: &RgbaImage) -> RgbaImage {
    let (w, h) = eyewhite.dimensions();
    let pixels: Vec<(u32, u32)> =
        eyewhite.enumerate_pixels().filter(|(_, _, p)| p[3] >= 64).map(|(x, y, _)| (x, y)).collect();
    let mid = pixels.iter().map(|p| p.0 as f32).sum::<f32>() / pixels.len() as f32;
    let mut img = RgbaImage::new(w, h);
    let mut centres = Vec::new();
    for left in [true, false] {
        let side: Vec<&(u32, u32)> = pixels.iter().filter(|p| ((p.0 as f32) < mid) == left).collect();
        let (x0, x1) = (side.iter().map(|p| p.0).min().unwrap(), side.iter().map(|p| p.0).max().unwrap());
        let (y0, y1) = (side.iter().map(|p| p.1).min().unwrap(), side.iter().map(|p| p.1).max().unwrap());
        let (cx, cy) = ((x0 + x1) as f32 / 2.0, (y0 + y1) as f32 / 2.0);
        let (rx, ry) = (0.62 * (x1 - x0) as f32, 0.62 * 0.8 * (x1 - x0) as f32);
        for y in 0..h {
            for x in 0..w {
                let d = (((x as f32 - cx) / rx).powi(2) + ((y as f32 - cy) / ry).powi(2)).sqrt();
                if d <= 1.0 {
                    let inner = d < 1.0 - 3.0 / rx;
                    img.put_pixel(x, y, if inner { Rgba([200, 225, 255, 50]) } else { Rgba([40, 30, 30, 255]) });
                }
            }
        }
        centres.push((cx, cy, rx));
    }
    let (a, b) = (centres[0], centres[1]);
    let y = ((a.1 + b.1) / 2.0) as u32;
    for x in (a.0 + a.2) as u32..(b.0 - b.2) as u32 {
        for dy in 0..3 {
            img.put_pixel(x, y + dy, Rgba([40, 30, 30, 255]));
        }
    }
    img
}

fn copy_output(from: &Path, to: &Path) {
    let _ = fs::remove_dir_all(to);
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "png") && !path.ends_with("eyewear.png") {
            fs::copy(&path, to.join(path.file_name().unwrap())).unwrap();
        }
    }
}

#[test]
fn see_through_glasses_are_kept_where_the_picture_shows_them_and_dropped_where_it_does_not() {
    let width = seethrough::Options::default();
    if let Some(dir) = outputs("test_image") {
        // The sample's frames, drawn as a soft line where they cross the
        // blush, stay whole.
        let (set, report) = seethrough::map_dir(&dir, width).unwrap();
        let glasses = set.get(Role::Eyewear).expect("the sample's glasses stay");
        assert!(!report.dropped.iter().any(|d| d.starts_with("eyewear")), "{:?}", report.dropped);
        let raw = image::open(dir.join("eyewear.png")).unwrap().into_rgba8();
        // No erasure (each adds a `dropped` note), and about as much frame
        // as the tag holds, scaled to the canvas.
        let scale = report.canvas[0] as f32 / (report.crop[2] - report.crop[0]) as f32;
        let expected = opaque(&raw) as f32 * scale * scale;
        let kept = opaque(glasses) as f32;
        assert!(kept > 0.7 * expected, "{kept} opaque px kept of about {expected}");
        assert!(report.cleaned.iter().any(|c| c.starts_with("eyewear: drawn under the bangs")), "{:?}", report.cleaned);
    }
    if let Some(dir) = outputs("silver") {
        let (set, _) = seethrough::map_dir(&dir, width).unwrap();
        assert!(set.get(Role::Eyewear).is_none(), "silver wears no glasses");
        // Glasses painted over her eyes, as if See-through had hallucinated
        // them: the picture shows skin and eyes there (and lashes, as dark
        // as the frame, along their top), so they go whole.
        let fake = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("silver-fake-glasses");
        copy_output(&dir, &fake);
        fake_glasses(&image::open(dir.join("eyewhite.png")).unwrap().into_rgba8())
            .save(fake.join("eyewear.png"))
            .unwrap();
        let (set, report) = seethrough::map_dir(&fake, width).unwrap();
        fs::remove_dir_all(&fake).unwrap();
        assert!(set.get(Role::Eyewear).is_none(), "{:?} {:?}", report.dropped, report.cleaned);
        let notes: Vec<&String> = report.dropped.iter().filter(|d| d.starts_with("eyewear")).collect();
        assert!(!notes.is_empty() && notes.iter().all(|n| n.starts_with("eyewear: an island")), "{notes:?}");
    }
}
