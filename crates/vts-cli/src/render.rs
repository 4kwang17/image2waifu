use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Args;
use vts_engine::Rig;
use vts_model::Model;
use vts_render::RenderOptions;

#[derive(Args)]
pub struct RenderArgs {
    /// Model file (`.vts.json`).
    model: PathBuf,
    /// PNG file to write.
    #[arg(short, long, value_name = "PNG")]
    out: PathBuf,
    /// Pose a parameter, e.g. `--param ParamAngleX=20`; repeatable.
    #[arg(long = "param", value_name = "ID=VALUE", value_parser = parse_param)]
    params: Vec<(String, f32)>,
}

pub fn run(args: &RenderArgs) -> Result<()> {
    let model = Model::load(&args.model)?;
    let rig = Rig::new(model)?;
    let mut params = rig.params();
    for (id, value) in &args.params {
        if !params.set_id(id, *value) {
            let known: Vec<&str> = params.infos().iter().map(|p| p.id.as_str()).collect();
            anyhow::bail!("the model has no parameter {id:?}; it has: {}", known.join(", "));
        }
    }
    let frame = rig.evaluate(&params);
    let image = vts_render::render_image(&rig, &frame, &RenderOptions::default())
        .with_context(|| format!("cannot render {}", args.model.display()))?;
    image::save_buffer(&args.out, &image.rgba, image.width, image.height, image::ExtendedColorType::Rgba8)
        .with_context(|| format!("cannot write {}", args.out.display()))?;
    println!("{}x{} px → {}", image.width, image.height, args.out.display());
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_id_value_pairs() {
        assert_eq!(parse_param("ParamAngleX=20"), Ok(("ParamAngleX".to_owned(), 20.0)));
        assert_eq!(parse_param(" ParamEyeLOpen = 0.5 "), Ok(("ParamEyeLOpen".to_owned(), 0.5)));
        assert!(parse_param("ParamAngleX").is_err());
        assert!(parse_param("=1").is_err());
        assert!(parse_param("ParamAngleX=fast").is_err());
        assert!(parse_param("ParamAngleX=inf").is_err());
    }
}
