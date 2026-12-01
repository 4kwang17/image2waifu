//! Getting a picture ready for a vision model.

use image::{DynamicImage, ImageFormat, Rgb, RgbImage, imageops::FilterType};

use crate::llm::ImageInput;

/// The longest side a picture is shrunk to by default: enough for a vision
/// model to read the face and clothes, small enough to keep its image
/// tokens (and a local model's time) low.
pub const DEFAULT_MAX_SIDE: u32 = 768;

/// Why a picture cannot be prepared.
#[derive(Debug, thiserror::Error)]
pub enum ImageError {
    #[error("cannot read the picture (PNG or JPEG)")]
    Decode(#[source] image::ImageError),
    #[error("cannot encode the picture")]
    Encode(#[source] image::ImageError),
}

/// Decodes a PNG or JPEG, flattens transparency onto white (many vision
/// models see a transparent background as black), shrinks it so its longer
/// side is at most `max_side`, and encodes it as a JPEG.
pub fn prepare_image(bytes: &[u8], max_side: u32) -> Result<ImageInput, ImageError> {
    let decoded = image::load_from_memory(bytes).map_err(ImageError::Decode)?;
    let rgba = decoded.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut flat = RgbImage::new(w, h);
    for (x, y, p) in rgba.enumerate_pixels() {
        let a = u32::from(p[3]);
        let mix = |c: u8| ((u32::from(c) * a + 255 * (255 - a) + 127) / 255) as u8;
        flat.put_pixel(x, y, Rgb([mix(p[0]), mix(p[1]), mix(p[2])]));
    }
    let mut img = DynamicImage::ImageRgb8(flat);
    let max_side = max_side.max(32);
    if w.max(h) > max_side {
        img = img.resize(max_side, max_side, FilterType::Lanczos3);
    }
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, ImageFormat::Jpeg).map_err(ImageError::Encode)?;
    Ok(ImageInput::from_bytes(out.get_ref()).expect("a JPEG we just encoded"))
}

#[cfg(test)]
mod tests {
    use base64::Engine as _;
    use image::{Rgba, RgbaImage};

    use super::*;

    #[test]
    fn flattens_and_shrinks() {
        let mut img = RgbaImage::from_pixel(1000, 500, Rgba([0, 0, 0, 0]));
        img.put_pixel(0, 0, Rgba([255, 0, 0, 255]));
        let mut png = std::io::Cursor::new(Vec::new());
        img.write_to(&mut png, ImageFormat::Png).unwrap();
        let input = prepare_image(png.get_ref(), 200).unwrap();
        let data = input.url().strip_prefix("data:image/jpeg;base64,").unwrap();
        let jpeg = base64::engine::general_purpose::STANDARD.decode(data).unwrap();
        let back = image::load_from_memory(&jpeg).unwrap().to_rgb8();
        assert_eq!(back.dimensions(), (200, 100));
        let p = back.get_pixel(100, 50);
        assert!(p.0.iter().all(|&c| c > 245), "transparent became white: {p:?}");
        assert!(matches!(prepare_image(b"not an image", 200), Err(ImageError::Decode(_))));
    }
}
