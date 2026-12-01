use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result};
use clap::Args;
use image::{Rgba, RgbaImage, imageops};
use vts_engine::{ParamStore, Puppet, Rig};
use vts_model::{Model, Rect, param};
use vts_render::{Offscreen, RenderOptions};

#[derive(Args)]
pub struct RenderArgs {
    /// Model file (`.vts.json`).
    model: PathBuf,
    /// PNG file to write; with `--motion`, the directory for the frames.
    #[arg(short, long, value_name = "PNG|DIR")]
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
    /// Show only this model area, `X,Y,W,H` in canvas pixels (aspect kept),
    /// e.g. a close-up of the head.
    #[arg(long, value_name = "X,Y,W,H", value_parser = parse_area)]
    area: Option<Rect>,
    /// Play a motion script through the puppet in time (fixed steps at the
    /// script's frame rate, so physics, blinks and fades show) and write
    /// `frame_NNNN.png`, a `contact.png` strip and, when `ffmpeg` is on the
    /// PATH, `motion.gif` into the `--out` directory. `demo` plays the
    /// built-in script (turns, nods, tilts, blink, talk, body sway, idle).
    /// Script lines: `fps N`, `seed N`, `idle on|off`, `expression ID|stop`,
    /// `talk SECONDS`, `vowels SECONDS` (talking through a, i, u, e, o),
    /// `hold SECONDS`, and `SECONDS ID=VALUE ...` (ease the listed base
    /// values there over that long); `#` starts a comment.
    #[arg(long, value_name = "SCRIPT", conflicts_with = "sheet")]
    motion: Option<PathBuf>,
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
    if let Some(script) = &args.motion {
        return motion(args, model, script);
    }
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
        let cell = args.size.unwrap_or_else(|| fit(shown(&rig, args.area), SHEET_CELL));
        let poses = sheet_poses(&base);
        let mut cells = Vec::with_capacity(poses.len());
        for (i, pose) in poses.iter().enumerate() {
            let mut params = base.clone();
            for &(id, value) in pose.values {
                params.set_id(id, value);
            }
            let options = RenderOptions { size: Some(cell), background: args.background, area: args.area };
            let image = gpu.render(&rig.evaluate(&params), &options)?;
            cells.push(RgbaImage::from_raw(image.width, image.height, image.rgba).context("render size")?);
            let (row, column) = (i / SHEET_COLUMNS + 1, i % SHEET_COLUMNS + 1);
            println!("{:>2} (row {row}, column {column}): {}", i + 1, describe(pose));
        }
        sheet(&cells, cell, args.background)
    } else {
        let size = args.size.or(args.area.map(|a| fit(shown(&rig, Some(a)), a.width.max(a.height).ceil() as u32)));
        let options = RenderOptions { size, background: args.background, area: args.area };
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

/// The size, in pixels, of what a render shows: the area (rounded up), else
/// the canvas.
fn shown(rig: &Rig, area: Option<Rect>) -> (u32, u32) {
    match area {
        Some(a) => ((a.width.ceil() as u32).max(1), (a.height.ceil() as u32).max(1)),
        None => (rig.model().canvas.width, rig.model().canvas.height),
    }
}

/// The built-in motion script (`--motion demo`): each head axis both ways,
/// a blink, talking, a smile, the body's sway and lean, then the idle.
const DEMO_SCRIPT: &str = "\
fps 30
hold 0.4
0.7 ParamAngleX=-30
1.0 ParamAngleX=30
0.6 ParamAngleX=0
0.5 ParamAngleY=30
0.8 ParamAngleY=-30
0.5 ParamAngleY=0
0.6 ParamAngleZ=-30
0.9 ParamAngleZ=30
0.6 ParamAngleZ=0
0.7 ParamAngleX=-25 ParamAngleY=15
0.9 ParamAngleX=25 ParamAngleY=-15
0.6 ParamAngleX=0 ParamAngleY=0
0.12 ParamEyeLOpen=0 ParamEyeROpen=0
0.06
0.15 ParamEyeLOpen=1 ParamEyeROpen=1
talk 1.2
vowels 2.0
expression smile
1.0
expression laugh
1.0
expression stop
0.6
0.8 ParamBodyAngleX=10
1.0 ParamBodyAngleX=-10
0.6 ParamBodyAngleX=0
0.7 ParamBodyAngleZ=10
1.0 ParamBodyAngleZ=-10
0.6 ParamBodyAngleZ=0
0.6 ParamBodyAngleY=-10
0.6 ParamBodyAngleY=0
idle on
6.0
";

/// One step of a motion script.
#[derive(Debug, Clone, PartialEq)]
enum Step {
    Fps(u32),
    Seed(u64),
    Idle(bool),
    /// Play an expression; `None` stops them.
    Expression(Option<String>),
    /// Lip-sync with a speech-like envelope for this many seconds; with
    /// vowels, each syllable takes the next vowel's mouth shape
    /// (`vts_rig::profile::VOWELS`).
    Talk(f32, bool),
    /// Ease these base values to their targets over this many seconds
    /// (none: hold).
    Ease(f32, Vec<(String, f32)>),
}

/// The most frames a motion script may make: their names have four digits
/// (`frame_9999.png`), which ffmpeg's `frame_%04d.png` reads up to.
const MAX_FRAMES: usize = 10_000;

/// How many frames a step of `seconds` makes at `fps`.
fn frames_for(seconds: f32, fps: u32) -> usize {
    (seconds * fps as f32).round() as usize
}

/// Parses a motion script (see `--motion`). Its frame rate is set before
/// its first timed step (the GIF plays at one rate), and it makes at most
/// `MAX_FRAMES` frames.
fn parse_script(text: &str) -> Result<Vec<Step>> {
    let seconds = |s: &str, line: usize| -> Result<f32> {
        let v: f32 = s.parse().map_err(|_| anyhow::anyhow!("line {line}: {s:?} is not a number of seconds"))?;
        anyhow::ensure!(v.is_finite() && (0.0..=600.0).contains(&v), "line {line}: {v} s is not in 0..=600");
        Ok(v)
    };
    let mut steps = Vec::new();
    let (mut fps, mut frames) = (30, 0usize);
    for (n, raw) in text.lines().enumerate() {
        let line = n + 1;
        let words: Vec<&str> = raw.split('#').next().unwrap_or("").split_whitespace().collect();
        let Some((&head, rest)) = words.split_first() else { continue };
        let one = || -> Result<&str> {
            match rest {
                [w] => Ok(w),
                _ => anyhow::bail!("line {line}: `{head}` takes one argument"),
            }
        };
        let step = match head {
            "fps" => {
                let rate: u32 = one()?.parse().map_err(|_| anyhow::anyhow!("line {line}: bad frame rate"))?;
                anyhow::ensure!((1..=120).contains(&rate), "line {line}: fps must be 1..=120");
                anyhow::ensure!(
                    frames == 0,
                    "line {line}: `fps` must come before the first frame (the GIF plays at one rate)"
                );
                fps = rate;
                Step::Fps(rate)
            }
            "seed" => Step::Seed(one()?.parse().map_err(|_| anyhow::anyhow!("line {line}: bad seed"))?),
            "idle" => match one()? {
                "on" => Step::Idle(true),
                "off" => Step::Idle(false),
                other => anyhow::bail!("line {line}: idle takes on or off, not {other:?}"),
            },
            "expression" => match one()? {
                "stop" => Step::Expression(None),
                id => Step::Expression(Some(id.to_owned())),
            },
            "talk" => Step::Talk(seconds(one()?, line)?, false),
            "vowels" => Step::Talk(seconds(one()?, line)?, true),
            "hold" => Step::Ease(seconds(one()?, line)?, Vec::new()),
            time => {
                let values = rest
                    .iter()
                    .map(|w| parse_param(w).map_err(|e| anyhow::anyhow!("line {line}: {e}")))
                    .collect::<Result<Vec<_>>>()?;
                Step::Ease(seconds(time, line)?, values)
            }
        };
        if let Step::Talk(t, _) | Step::Ease(t, _) = step {
            frames += frames_for(t, fps);
            anyhow::ensure!(
                frames <= MAX_FRAMES,
                "line {line}: the script makes over {MAX_FRAMES} frames ({frames} by here at {fps} fps)"
            );
        }
        steps.push(step);
    }
    Ok(steps)
}

/// Advances `puppet` by `dt` in steps the engine takes whole: it clamps
/// each update to `MAX_DT` (0.1 s), so one update per frame below 10 fps
/// would play physics and the idle in slow motion.
fn advance(puppet: &mut Puppet, dt: f32) -> &vts_engine::Frame {
    let n = (dt / vts_engine::MAX_DT).ceil().max(1.0) as usize;
    for _ in 1..n {
        puppet.update(dt / n as f32);
    }
    puppet.update(dt / n as f32)
}

/// Deletes the `frame_NNNN.png` files a previous run left in `dir`, so
/// ffmpeg's numbered sequence reads only this run's.
fn clear_frames(dir: &Path) -> Result<()> {
    for entry in std::fs::read_dir(dir).with_context(|| format!("cannot read {}", dir.display()))? {
        let path = entry?.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let numbered = name
            .strip_prefix("frame_")
            .and_then(|n| n.strip_suffix(".png"))
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
        if numbered && path.is_file() {
            std::fs::remove_file(&path).with_context(|| format!("cannot remove {}", path.display()))?;
        }
    }
    Ok(())
}

/// How open the mouth is `t` seconds into talking: one opening per syllable
/// at about 6 a second, louder and softer by turns, with a short pause.
fn talk_envelope(t: f32) -> f32 {
    let syllable = (t * 6.2 * std::f32::consts::PI).sin().abs();
    let loudness = 0.65 + 0.35 * (t * 1.7).sin();
    let phrase = if t.rem_euclid(1.6) > 1.35 { 0.0 } else { 1.0 };
    (syllable.powf(0.8) * loudness * phrase).clamp(0.0, 1.0)
}

/// The vowel of the syllable `t` seconds into talking (one per opening of
/// `talk_envelope`), cycling a, i, u, e, o.
fn vowel_at(t: f32) -> (char, f32, f32, f32) {
    let syllable = (t * 6.2).floor().max(0.0) as usize;
    vts_rig::profile::VOWELS[syllable % vts_rig::profile::VOWELS.len()]
}

/// `--motion`: plays the script through a puppet in fixed steps and writes
/// the frames, a contact strip and (with ffmpeg) a GIF.
fn motion(args: &RenderArgs, model: Model, script: &Path) -> Result<()> {
    let text = if script.as_os_str() == "demo" && !script.exists() {
        DEMO_SCRIPT.to_owned()
    } else {
        std::fs::read_to_string(script).with_context(|| format!("cannot read {}", script.display()))?
    };
    let steps = parse_script(&text)?;
    let mut puppet = Puppet::new(model, 1)?;
    puppet.set_idle_enabled(false);
    for (id, value) in &args.params {
        anyhow::ensure!(puppet.set_param(id, *value), "the model has no parameter {id:?}");
    }
    let mut gpu = Offscreen::new(puppet.rig()).with_context(|| format!("cannot render {}", args.model.display()))?;
    let size = args.size.unwrap_or_else(|| fit(shown(puppet.rig(), args.area), 640));
    let options = RenderOptions { size: Some(size), background: args.background, area: args.area };
    std::fs::create_dir_all(&args.out).with_context(|| format!("cannot create {}", args.out.display()))?;
    clear_frames(&args.out)?;
    let mut fps = 30;
    let mut frames: Vec<PathBuf> = Vec::new();
    let mut skipped = std::collections::BTreeSet::new();
    let mut render = |puppet: &mut Puppet, fps: u32, frames: &mut Vec<PathBuf>| -> Result<()> {
        let frame = advance(puppet, 1.0 / fps as f32);
        let image = gpu.render(frame, &options)?;
        let image = RgbaImage::from_raw(image.width, image.height, image.rgba).context("render size")?;
        let path = args.out.join(format!("frame_{:04}.png", frames.len()));
        image
            .save_with_format(&path, image::ImageFormat::Png)
            .with_context(|| format!("cannot write {}", path.display()))?;
        frames.push(path);
        Ok(())
    };
    for step in steps {
        match step {
            Step::Fps(n) => fps = n,
            Step::Seed(seed) => {
                let base = puppet.base().clone();
                let idle = puppet.idle_enabled();
                puppet = Puppet::new(puppet.rig().model().clone(), seed)?;
                puppet.base_mut().copy_from(&base);
                puppet.set_idle_enabled(idle);
            }
            Step::Idle(on) => puppet.set_idle_enabled(on),
            Step::Expression(Some(id)) => {
                if !puppet.play_expression(&id) {
                    eprintln!("warning: the model has no expression {id:?}; skipped");
                }
            }
            Step::Expression(None) => puppet.stop_expression(),
            Step::Talk(seconds, vowels) => {
                let n = (seconds * fps as f32).round() as usize;
                let width = puppet.base().index(vts_rig::profile::MOUTH_WIDTH);
                let rest = width.map(|i| puppet.base().get(i));
                for k in 0..n {
                    let t = k as f32 / fps as f32;
                    let mut open = talk_envelope(t);
                    if vowels {
                        let (_, o, form, w) = vowel_at(t);
                        open *= o;
                        puppet.set_mouth_form(Some(form));
                        if let Some(i) = width {
                            puppet.base_mut().set(i, w);
                        }
                    }
                    puppet.set_lip_sync(Some(open));
                    render(&mut puppet, fps, &mut frames)?;
                }
                puppet.set_lip_sync(None);
                puppet.set_mouth_form(None);
                if let (Some(i), Some(v)) = (width, rest) {
                    puppet.base_mut().set(i, v);
                }
            }
            Step::Ease(seconds, values) => {
                let targets: Vec<(usize, f32, f32)> = values
                    .iter()
                    .filter_map(|(id, v)| match puppet.base().index(id) {
                        Some(i) => Some((i, puppet.base().get(i), *v)),
                        None => {
                            if skipped.insert(id.clone()) {
                                eprintln!("warning: the model has no parameter {id:?}; skipped");
                            }
                            None
                        }
                    })
                    .collect();
                let n = (seconds * fps as f32).round() as usize;
                for k in 1..=n {
                    let s = k as f32 / n as f32;
                    let s = s * s * (3.0 - 2.0 * s);
                    for &(i, from, to) in &targets {
                        puppet.base_mut().set(i, from + (to - from) * s);
                    }
                    render(&mut puppet, fps, &mut frames)?;
                }
                for &(i, _, to) in &targets {
                    puppet.base_mut().set(i, to);
                }
            }
        }
    }
    anyhow::ensure!(!frames.is_empty(), "the script made no frames");
    let contact = contact_strip(&frames, size, args.background)?;
    let contact_path = args.out.join("contact.png");
    contact.save_with_format(&contact_path, image::ImageFormat::Png)?;
    println!(
        "{} frames at {fps} fps → {} (contact strip: {})",
        frames.len(),
        args.out.display(),
        contact_path.display()
    );
    let gif = args.out.join("motion.gif");
    let palette = "split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4";
    match Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-framerate", &fps.to_string(), "-i"])
        .arg(args.out.join("frame_%04d.png"))
        .args(["-vf", palette])
        .arg(&gif)
        .status()
    {
        Ok(status) if status.success() => println!("GIF → {}", gif.display()),
        Ok(status) => eprintln!("warning: ffmpeg failed ({status}); no GIF"),
        Err(_) => eprintln!("note: ffmpeg is not on the PATH; no GIF"),
    }
    Ok(())
}

/// Every frame's picture would be too many to look at: up to 24 frames
/// evenly spread, scaled to fit 256 px, in rows of 8.
fn contact_strip(frames: &[PathBuf], (w, h): (u32, u32), background: [f32; 4]) -> Result<RgbaImage> {
    let count = frames.len().min(24);
    let cell = fit((w, h), 256);
    let mut cells = Vec::with_capacity(count);
    for k in 0..count {
        let i = if count == 1 { 0 } else { k * (frames.len() - 1) / (count - 1) };
        let img = image::open(&frames[i]).with_context(|| format!("cannot read {}", frames[i].display()))?;
        cells.push(imageops::resize(&img.into_rgba8(), cell.0, cell.1, imageops::FilterType::Triangle));
    }
    Ok(sheet_with(&cells, cell, background, 8))
}

/// Lays `cells` out in rows of [`SHEET_COLUMNS`], [`SHEET_GAP`] apart, on
/// `background`.
fn sheet(cells: &[RgbaImage], cell: (u32, u32), background: [f32; 4]) -> RgbaImage {
    sheet_with(cells, cell, background, SHEET_COLUMNS)
}

/// [`sheet`] with `per_row` cells per row.
fn sheet_with(cells: &[RgbaImage], (cw, ch): (u32, u32), background: [f32; 4], per_row: usize) -> RgbaImage {
    let columns = cells.len().clamp(1, per_row) as u32;
    let rows = cells.len().div_ceil(per_row).max(1) as u32;
    let fill = Rgba(background.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8));
    let fill = if fill[3] == 0 { Rgba([0; 4]) } else { fill };
    let mut out =
        RgbaImage::from_pixel(columns * cw + (columns - 1) * SHEET_GAP, rows * ch + (rows - 1) * SHEET_GAP, fill);
    for (i, cell) in cells.iter().enumerate() {
        let (row, column) = ((i / per_row) as u32, (i % per_row) as u32);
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

/// Parses `X,Y,W,H` (canvas pixels, finite, a positive size).
fn parse_area(s: &str) -> Result<Rect, String> {
    let bad = || format!("expected X,Y,W,H such as 300,250,500,560, found {s:?}");
    let v: Vec<f32> = s.split(',').map(|p| p.trim().parse::<f32>()).collect::<Result<_, _>>().map_err(|_| bad())?;
    match v[..] {
        [x, y, width, height] if v.iter().all(|c| c.is_finite()) && width > 0.0 && height > 0.0 => {
            Ok(Rect { x, y, width, height })
        }
        _ => Err(bad()),
    }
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
    fn parses_areas() {
        assert_eq!(parse_area("300,250,500,560"), Ok(Rect { x: 300.0, y: 250.0, width: 500.0, height: 560.0 }));
        assert_eq!(parse_area(" -10, 0.5 ,20,30"), Ok(Rect { x: -10.0, y: 0.5, width: 20.0, height: 30.0 }));
        assert!(parse_area("1,2,3").is_err());
        assert!(parse_area("1,2,0,4").is_err());
        assert!(parse_area("1,2,3,inf").is_err());
        assert!(parse_area("a,2,3,4").is_err());
    }

    #[test]
    fn parses_motion_scripts() {
        let steps = parse_script(
            "fps 24 # comment\n\nhold 0.5\n0.7 ParamAngleX=-30 ParamAngleY=10\nidle on\n\
             expression smile\nexpression stop\ntalk 2\nvowels 1.5\nseed 9\n",
        )
        .unwrap();
        assert_eq!(
            steps,
            vec![
                Step::Fps(24),
                Step::Ease(0.5, Vec::new()),
                Step::Ease(0.7, vec![("ParamAngleX".to_owned(), -30.0), ("ParamAngleY".to_owned(), 10.0)]),
                Step::Idle(true),
                Step::Expression(Some("smile".to_owned())),
                Step::Expression(None),
                Step::Talk(2.0, false),
                Step::Talk(1.5, true),
                Step::Seed(9),
            ]
        );
        assert!(parse_script("fps 0").is_err());
        assert!(parse_script("idle maybe").is_err());
        assert!(parse_script("talk").is_err());
        assert!(parse_script("0.5 ParamAngleX").is_err());
        assert!(parse_script("-1 ParamAngleX=3").is_err());
        assert!(parse_script("soon ParamAngleX=3").is_err());
        assert!(parse_script(DEMO_SCRIPT).is_ok());
        for t in [0.0, 0.3, 1.0, 1.5, 7.7] {
            assert!((0.0..=1.0).contains(&talk_envelope(t)));
        }
        let vowels: String = (0..6).map(|k| vowel_at(k as f32 / 6.2 + 0.01).0).collect();
        assert_eq!(vowels, "aiueoa");
    }

    #[test]
    fn motion_scripts_keep_one_frame_rate_and_a_bounded_length() {
        // Regression: a later `fps` retimed every frame before it in the
        // GIF, and a long script ran past `frame_9999.png`, where ffmpeg's
        // `frame_%04d.png` stops reading.
        assert!(parse_script("fps 12\nseed 3\n0 ParamAngleX=3\nfps 24\nhold 1").is_ok());
        let late = parse_script("hold 0.5\nfps 24\n").unwrap_err();
        assert!(late.to_string().contains("line 2"), "{late}");
        assert!(parse_script("fps 120\nhold 83.3\n").is_ok());
        let long = parse_script("fps 120\nhold 83.3\ntalk 0.1\n").unwrap_err();
        assert!(long.to_string().contains("line 3"), "{long}");
        assert!(parse_script(&"hold 600\n".repeat(2)).is_err());
    }

    #[test]
    fn stale_frames_are_cleared_and_nothing_else() {
        // Regression: a shorter script rendered into a used directory left
        // the old run's later frames there, and the GIF spliced them in.
        let dir = std::env::temp_dir().join(format!("vts-cli-frames-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["frame_0000.png", "frame_0805.png", "frame_12345.png", "frame_x.png", "notes.png", "frame_.png"] {
            std::fs::write(dir.join(name), b"x").unwrap();
        }
        clear_frames(&dir).unwrap();
        let mut left: Vec<String> =
            std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        left.sort();
        assert_eq!(left, ["frame_.png", "frame_x.png", "notes.png"]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_low_frame_rate_still_plays_in_real_time() {
        // Regression: below 10 fps one update a frame went past the engine's
        // 0.1 s clamp, so physics and the idle ran in slow motion (half
        // speed at 5 fps).
        let mut model = Model::new("dot", 8, 8);
        model.parameters.push(param::standard(param::ANGLE_X).unwrap().to_parameter());
        let mut puppet = Puppet::new(model, 1).unwrap();
        for _ in 0..5 {
            advance(&mut puppet, 1.0 / 5.0);
        }
        assert!((puppet.idle_mut().time() - 1.0).abs() < 1e-4, "{}", puppet.idle_mut().time());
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

    /// A blue square model on an 8 x 8 canvas, saved in `dir`.
    fn dot_model(dir: &Path) -> PathBuf {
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
        path
    }

    /// `vts render --sheet` end to end on a tiny model; skipped without a
    /// graphics adapter.
    #[test]
    fn renders_a_sheet_end_to_end() {
        let dir = std::env::temp_dir().join(format!("vts-cli-render-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dot_model(&dir);
        // No .png extension: the output is a PNG whatever its name.
        let out = dir.join("sheet.out");
        let args = RenderArgs {
            model: path,
            out: out.clone(),
            params: Vec::new(),
            size: Some((16, 16)),
            background: [1.0; 4],
            sheet: true,
            area: None,
            motion: None,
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

    /// `vts render --motion` end to end into a directory a longer run used
    /// (regression: its later frames stayed and the GIF spliced them in);
    /// skipped without a graphics adapter.
    #[test]
    fn a_motion_replaces_an_earlier_runs_frames() {
        let dir = std::env::temp_dir().join(format!("vts-cli-motion-{}", std::process::id()));
        let out = dir.join("frames");
        std::fs::create_dir_all(&out).unwrap();
        let path = dot_model(&dir);
        std::fs::write(out.join("frame_0009.png"), b"stale").unwrap();
        let script = dir.join("script.txt");
        std::fs::write(&script, "fps 10\n0.3 ParamAngleX=30\n").unwrap();
        let args = RenderArgs {
            model: path,
            out: out.clone(),
            params: Vec::new(),
            size: Some((16, 16)),
            background: [1.0; 4],
            sheet: false,
            area: None,
            motion: Some(script),
        };
        match run(&args) {
            Ok(()) => {}
            Err(e) if format!("{e:?}").contains("no graphics adapter") => {
                eprintln!("skipped: {e:?}");
                return;
            }
            Err(e) => panic!("{e:?}"),
        }
        let mut frames: Vec<String> = std::fs::read_dir(&out)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|n| n.starts_with("frame_"))
            .collect();
        frames.sort();
        assert_eq!(frames, ["frame_0000.png", "frame_0001.png", "frame_0002.png"]);
        std::fs::remove_dir_all(&dir).ok();
    }
}
