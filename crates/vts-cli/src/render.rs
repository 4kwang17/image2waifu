use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Args;
use image::{Rgba, RgbaImage, imageops};
use vts_engine::{ParamStore, Rig};
use vts_model::{Model, param};
use vts_render::{Offscreen, RenderOptions};

#[derive(Args)]
pub struct RenderArgs {
    /// Model file (`.vts.json`).
    model: PathBuf,
    /// PNG file to write.
    #[arg(short, long, value_name = "PNG")]
    out: PathBuf,
    /// Pose a parameter, e.g. `--param ParamAngleX=20`; repeatable. With
    /// `--sheet`, every cell starts from these values.
    #[arg(long = "param", value_name = "ID=VALUE", value_parser = parse_param)]
    params: Vec<(String, f32)>,
    /// Output size, e.g. `512x512`; the model is fitted in, aspect kept.
    /// Default: the canvas size. With `--sheet`, the size of each cell
    /// (default: the canvas scaled to fit 384x384).
    #[arg(long, value_name = "WxH", value_parser = parse_size)]
    size: Option<(u32, u32)>,
    /// Background: `#rrggbb`, or `transparent`.
    #[arg(long, value_name = "COLOUR", default_value = "transparent", value_parser = parse_background)]
    background: [f32; 4],
    /// Render a grid of the standard check poses (neutral, eyes closed,
    /// mouth open, smile, head angles ±30, gaze left/right/up/down) instead
    /// of one picture, and print which pose each cell shows. Poses whose
    /// parameters the model lacks are left out.
    #[arg(long)]
    sheet: bool,
}

/// A named set of parameter values for the check sheet.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Pose {
    name: &'static str,
    values: &'static [(&'static str, f32)],
}

/// The check poses, in sheet order. "Left" and "right" are the viewer's.
const POSES: &[Pose] = &[
    Pose { name: "neutral", values: &[] },
    Pose { name: "eyes closed", values: &[(param::EYE_L_OPEN, 0.0), (param::EYE_R_OPEN, 0.0)] },
    Pose { name: "mouth open", values: &[(param::MOUTH_OPEN, 1.0)] },
    Pose { name: "smile", values: &[(param::MOUTH_FORM, 1.0)] },
    Pose { name: "head turn left", values: &[(param::ANGLE_X, -30.0)] },
    Pose { name: "head turn right", values: &[(param::ANGLE_X, 30.0)] },
    Pose { name: "head down", values: &[(param::ANGLE_Y, -30.0)] },
    Pose { name: "head up", values: &[(param::ANGLE_Y, 30.0)] },
    Pose { name: "head tilt left", values: &[(param::ANGLE_Z, -30.0)] },
    Pose { name: "head tilt right", values: &[(param::ANGLE_Z, 30.0)] },
    Pose { name: "look left", values: &[(param::EYE_BALL_X, -1.0)] },
    Pose { name: "look right", values: &[(param::EYE_BALL_X, 1.0)] },
    Pose { name: "look up", values: &[(param::EYE_BALL_Y, 1.0)] },
    Pose { name: "look down", values: &[(param::EYE_BALL_Y, -1.0)] },
];

/// Cells per sheet row.
const SHEET_COLUMNS: usize = 5;
/// Pixels between sheet cells.
const SHEET_GAP: u32 = 8;
/// A sheet cell's default bounding box.
const SHEET_CELL: u32 = 384;

pub fn run(args: &RenderArgs) -> Result<()> {
    let model = Model::load(&args.model)?;
    let rig = Rig::new(model)?;
    let mut base = rig.params();
    for (id, value) in &args.params {
        if !base.set_id(id, *value) {
            let known: Vec<&str> = base.infos().iter().map(|p| p.id.as_str()).collect();
            anyhow::bail!("the model has no parameter {id:?}; it has: {}", known.join(", "));
        }
    }
    let mut gpu = Offscreen::new(&rig).with_context(|| format!("cannot render {}", args.model.display()))?;
    let image = if args.sheet {
        let canvas = rig.model().canvas;
        let cell = args.size.unwrap_or_else(|| fit((canvas.width, canvas.height), SHEET_CELL));
        let poses = sheet_poses(&base);
        let mut cells = Vec::with_capacity(poses.len());
        for (i, pose) in poses.iter().enumerate() {
            let mut params = base.clone();
            for &(id, value) in pose.values {
                params.set_id(id, value);
            }
            let options = RenderOptions { size: Some(cell), background: args.background, area: None };
            let image = gpu.render(&rig.evaluate(&params), &options)?;
            cells.push(RgbaImage::from_raw(image.width, image.height, image.rgba).context("render size")?);
            let (row, column) = (i / SHEET_COLUMNS + 1, i % SHEET_COLUMNS + 1);
            println!("{:>2} (row {row}, column {column}): {}", i + 1, describe(pose));
        }
        sheet(&cells, cell, args.background)
    } else {
        let options = RenderOptions { size: args.size, background: args.background, area: None };
        let image = gpu.render(&rig.evaluate(&base), &options)?;
        RgbaImage::from_raw(image.width, image.height, image.rgba).context("render size")?
    };
    // PNG whatever the file is named: `save` would pick the format from the
    // extension and fail on any other (after all the cells were rendered).
    image
        .save_with_format(&args.out, image::ImageFormat::Png)
        .with_context(|| format!("cannot write {}", args.out.display()))?;
    println!("{}x{} px → {}", image.width(), image.height(), args.out.display());
    Ok(())
}

/// The check poses whose every parameter the model declares.
fn sheet_poses(params: &ParamStore) -> Vec<Pose> {
    POSES.iter().filter(|p| p.values.iter().all(|(id, _)| params.index(id).is_some())).copied().collect()
}

/// `look left [ParamEyeBallX=-1]`.
fn describe(pose: &Pose) -> String {
    if pose.values.is_empty() {
        return pose.name.to_owned();
    }
    let values: Vec<String> = pose.values.iter().map(|(id, v)| format!("{id}={v}")).collect();
    format!("{} [{}]", pose.name, values.join(", "))
}

/// `size` scaled to fit a `bound × bound` box, aspect kept, each side at
/// least 1.
fn fit((w, h): (u32, u32), bound: u32) -> (u32, u32) {
    let s = (bound as f32 / w as f32).min(bound as f32 / h as f32);
    (((w as f32 * s).round() as u32).max(1), ((h as f32 * s).round() as u32).max(1))
}

/// Lays `cells` out in rows of [`SHEET_COLUMNS`], [`SHEET_GAP`] apart, on
/// `background`.
fn sheet(cells: &[RgbaImage], (cw, ch): (u32, u32), background: [f32; 4]) -> RgbaImage {
    let columns = cells.len().clamp(1, SHEET_COLUMNS) as u32;
    let rows = cells.len().div_ceil(SHEET_COLUMNS).max(1) as u32;
    let fill = Rgba(background.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8));
    let fill = if fill[3] == 0 { Rgba([0; 4]) } else { fill };
    let mut out =
        RgbaImage::from_pixel(columns * cw + (columns - 1) * SHEET_GAP, rows * ch + (rows - 1) * SHEET_GAP, fill);
    for (i, cell) in cells.iter().enumerate() {
        let (row, column) = ((i / SHEET_COLUMNS) as u32, (i % SHEET_COLUMNS) as u32);
        imageops::replace(&mut out, cell, i64::from(column * (cw + SHEET_GAP)), i64::from(row * (ch + SHEET_GAP)));
    }
    out
}

/// Parses `ID=VALUE` with a finite number.
fn parse_param(s: &str) -> Result<(String, f32), String> {
    let (id, value) = s.split_once('=').ok_or_else(|| format!("expected ID=VALUE, found {s:?}"))?;
    let id = id.trim();
    if id.is_empty() {
        return Err(format!("expected ID=VALUE, found {s:?}"));
    }
    let value: f32 = value.trim().parse().map_err(|_| format!("{value:?} is not a number"))?;
    if !value.is_finite() {
        return Err(format!("{value} is not a finite number"));
    }
    Ok((id.to_owned(), value))
}

/// Parses `WxH`, each side at least 1.
fn parse_size(s: &str) -> Result<(u32, u32), String> {
    let bad = || format!("expected WIDTHxHEIGHT such as 512x512, found {s:?}");
    let (w, h) = s.split_once(['x', 'X']).ok_or_else(bad)?;
    let w: u32 = w.trim().parse().map_err(|_| bad())?;
    let h: u32 = h.trim().parse().map_err(|_| bad())?;
    if w == 0 || h == 0 {
        return Err(format!("{s:?}: each side must be at least 1 px"));
    }
    Ok((w, h))
}

/// Parses `#rrggbb` (opaque) or `transparent` into straight RGBA `0..=1`.
fn parse_background(s: &str) -> Result<[f32; 4], String> {
    let s = s.trim();
    if s.eq_ignore_ascii_case("transparent") {
        return Ok([0.0; 4]);
    }
    let bad = || format!("expected #rrggbb or transparent, found {s:?}");
    // Hex digits only: `from_str_radix` alone would also take a sign (`+f`).
    let hex =
        s.strip_prefix('#').filter(|h| h.len() == 6 && h.bytes().all(|b| b.is_ascii_hexdigit())).ok_or_else(bad)?;
    let channel = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).map(|c| f32::from(c) / 255.0).map_err(|_| bad());
    Ok([channel(0)?, channel(2)?, channel(4)?, 1.0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use vts_model::Texture;

    #[test]
    fn parses_id_value_pairs() {
        assert_eq!(parse_param("ParamAngleX=20"), Ok(("ParamAngleX".to_owned(), 20.0)));
        assert_eq!(parse_param(" ParamEyeLOpen = 0.5 "), Ok(("ParamEyeLOpen".to_owned(), 0.5)));
        assert!(parse_param("ParamAngleX").is_err());
        assert!(parse_param("=1").is_err());
        assert!(parse_param("ParamAngleX=fast").is_err());
        assert!(parse_param("ParamAngleX=inf").is_err());
    }

    #[test]
    fn parses_sizes() {
        assert_eq!(parse_size("512x384"), Ok((512, 384)));
        assert_eq!(parse_size("64X64"), Ok((64, 64)));
        assert!(parse_size("512").is_err());
        assert!(parse_size("0x10").is_err());
        assert!(parse_size("-5x10").is_err());
        assert!(parse_size("ax10").is_err());
    }

    #[test]
    fn parses_backgrounds() {
        assert_eq!(parse_background("transparent"), Ok([0.0; 4]));
        assert_eq!(parse_background("Transparent"), Ok([0.0; 4]));
        assert_eq!(parse_background("#ff8000"), Ok([1.0, 128.0 / 255.0, 0.0, 1.0]));
        assert_eq!(parse_background("#FFFFFF"), Ok([1.0; 4]));
        assert!(parse_background("ff8000").is_err());
        assert!(parse_background("#ff80").is_err());
        assert!(parse_background("#gg0000").is_err());
        assert!(parse_background("#ff8000aa").is_err());
        assert!(parse_background("#é0000").is_err());
        assert!(parse_background("#+f+a+0").is_err(), "a sign is not a hex digit");
        assert!(parse_background("# f a 0").is_err());
    }

    #[test]
    fn sheet_poses_need_their_parameters() {
        let params = |ids: &[&str]| {
            let declared: Vec<_> = ids.iter().map(|id| param::standard(id).unwrap().to_parameter()).collect();
            ParamStore::new(&declared)
        };
        let names = |store| sheet_poses(&store).iter().map(|p| p.name).collect::<Vec<_>>();
        assert_eq!(names(params(&[])), vec!["neutral"]);
        // One eye alone is not enough for "eyes closed".
        assert_eq!(
            names(params(&[param::EYE_L_OPEN, param::ANGLE_Z])),
            vec!["neutral", "head tilt left", "head tilt right"]
        );
        let all: Vec<&str> = param::STANDARD.iter().map(|s| s.id).collect();
        assert_eq!(names(params(&all)).len(), POSES.len());
        assert_eq!(describe(&POSES[10]), "look left [ParamEyeBallX=-1]");
    }

    #[test]
    fn fits_and_lays_out_the_sheet() {
        assert_eq!(fit((1100, 1189), 384), (355, 384));
        assert_eq!(fit((2000, 10), 384), (384, 2));
        let cells = vec![RgbaImage::from_pixel(4, 3, Rgba([9, 9, 9, 255])); 7];
        let out = sheet(&cells, (4, 3), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(out.dimensions(), (5 * 4 + 4 * SHEET_GAP, 2 * 3 + SHEET_GAP));
        assert_eq!(out.get_pixel(4, 0), &Rgba([255, 0, 0, 255]), "gap");
        assert_eq!(out.get_pixel(4 + SHEET_GAP, 3 + SHEET_GAP), &Rgba([9, 9, 9, 255]), "cell 7");
        assert_eq!(out.get_pixel(2 * (4 + SHEET_GAP), 3 + SHEET_GAP), &Rgba([255, 0, 0, 255]), "no cell 8");
        let one = sheet(&cells[..1], (4, 3), [0.0; 4]);
        assert_eq!(one.dimensions(), (4, 3));
    }

    /// `vts render --sheet` end to end on a tiny model; skipped without a
    /// graphics adapter.
    #[test]
    fn renders_a_sheet_end_to_end() {
        let dir = std::env::temp_dir().join(format!("vts-cli-render-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut model = Model::new("dot", 8, 8);
        model.parameters.push(param::standard(param::ANGLE_X).unwrap().to_parameter());
        model.textures.push(Texture::from_image(&RgbaImage::from_pixel(2, 2, Rgba([0, 0, 255, 255]))).unwrap());
        model.parts.push(vts_model::Part {
            id: "dot".to_owned(),
            parent: None,
            mesh: vts_model::Mesh {
                texture: 0,
                positions: vec![[2.0, 2.0], [6.0, 2.0], [2.0, 6.0], [6.0, 6.0]],
                uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
                indices: vec![0, 1, 2, 2, 1, 3],
            },
            opacity: 1.0,
            morphs: Vec::new(),
            clip: Vec::new(),
        });
        let path = dir.join("dot.vts.json");
        model.save(&path).unwrap();
        // No .png extension: the output is a PNG whatever its name.
        let out = dir.join("sheet.out");
        let args = RenderArgs {
            model: path,
            out: out.clone(),
            params: Vec::new(),
            size: Some((16, 16)),
            background: [1.0; 4],
            sheet: true,
        };
        match run(&args) {
            Ok(()) => {}
            Err(e) if format!("{e:?}").contains("no graphics adapter") => {
                eprintln!("skipped: {e:?}");
                return;
            }
            Err(e) => panic!("{e:?}"),
        }
        // Neutral and the two head turns, in one row.
        let img = image::load_from_memory_with_format(&std::fs::read(&out).unwrap(), image::ImageFormat::Png)
            .expect("a PNG file")
            .into_rgba8();
        assert_eq!(img.dimensions(), (3 * 16 + 2 * SHEET_GAP, 16));
        assert_eq!(img.get_pixel(8, 8), &Rgba([0, 0, 255, 255]));
        assert_eq!(img.get_pixel(1, 1), &Rgba([255, 255, 255, 255]));
        std::fs::remove_dir_all(&dir).ok();
    }
}
