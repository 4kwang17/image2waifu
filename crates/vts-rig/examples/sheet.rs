//! Tiles PNG renders into one contact sheet for eyeballing poses:
//! `cargo run -p vts-rig --example sheet -- <out.png> <x0> <y0> <w> <h> <cols> <in.png>...`
//! crops each input to the box and lays them out `cols` per row on grey.

use std::error::Error;

use image::{Rgba, RgbaImage, imageops};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [out, x0, y0, w, h, cols, inputs @ ..] = args.as_slice() else {
        return Err("usage: sheet <out.png> <x0> <y0> <w> <h> <cols> <in.png>...".into());
    };
    let (x0, y0, w, h, cols): (u32, u32, u32, u32, u32) =
        (x0.parse()?, y0.parse()?, w.parse()?, h.parse()?, cols.parse()?);
    if cols == 0 || w == 0 || h == 0 {
        return Err("cols, w and h must be at least 1".into());
    }
    let rows = (inputs.len() as u32).div_ceil(cols);
    let mut sheet = RgbaImage::from_pixel(cols * w, rows * h, Rgba([128, 128, 128, 255]));
    for (i, path) in inputs.iter().enumerate() {
        let img = image::open(path)?.into_rgba8();
        let tile = imageops::crop_imm(&img, x0, y0, w, h).to_image();
        let (cx, cy) = ((i as u32 % cols) * w, (i as u32 / cols) * h);
        imageops::overlay(&mut sheet, &tile, i64::from(cx), i64::from(cy));
    }
    sheet.save(out)?;
    Ok(())
}
