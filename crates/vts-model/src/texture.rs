use std::io::Cursor;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use image::{ImageFormat, RgbaImage};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::ModelError;

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n'];

/// An atlas page: a straight-alpha RGBA PNG, stored base64-encoded in JSON.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Texture {
    pub width: u32,
    pub height: u32,
    /// The PNG file's bytes.
    #[serde(serialize_with = "to_base64", deserialize_with = "from_base64")]
    pub png: Vec<u8>,
}

impl std::fmt::Debug for Texture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Texture")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("png", &format_args!("{} bytes", self.png.len()))
            .finish()
    }
}

impl Texture {
    /// Encodes `image` as a PNG page.
    pub fn from_image(image: &RgbaImage) -> Result<Self, ModelError> {
        let mut png = Vec::new();
        image.write_to(&mut Cursor::new(&mut png), ImageFormat::Png).map_err(ModelError::Png)?;
        Ok(Self { width: image.width(), height: image.height(), png })
    }

    /// Decodes the page to straight-alpha RGBA8.
    pub fn decode(&self) -> Result<RgbaImage, ModelError> {
        let img = image::load_from_memory_with_format(&self.png, ImageFormat::Png).map_err(ModelError::Png)?;
        Ok(img.into_rgba8())
    }

    /// The size the PNG header declares, without decoding the pixels; `None`
    /// when the bytes do not start like a PNG.
    pub fn png_size(&self) -> Option<(u32, u32)> {
        // Signature, then the IHDR chunk: length (4), "IHDR" (4), width (4), height (4).
        let b = self.png.get(..24)?;
        if b[..8] != PNG_SIGNATURE || &b[12..16] != b"IHDR" {
            return None;
        }
        let width = u32::from_be_bytes([b[16], b[17], b[18], b[19]]);
        let height = u32::from_be_bytes([b[20], b[21], b[22], b[23]]);
        Some((width, height))
    }
}

fn to_base64<S: Serializer>(bytes: &[u8], s: S) -> Result<S::Ok, S::Error> {
    s.serialize_str(&STANDARD.encode(bytes))
}

fn from_base64<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
    let text = String::deserialize(d)?;
    STANDARD.decode(text.as_bytes()).map_err(|e| serde::de::Error::custom(format!("invalid base64: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    #[test]
    fn encodes_decodes_and_reads_the_header_size() {
        let mut img = RgbaImage::new(3, 2);
        img.put_pixel(2, 1, Rgba([10, 20, 30, 128]));
        let tex = Texture::from_image(&img).unwrap();
        assert_eq!((tex.width, tex.height), (3, 2));
        assert_eq!(tex.png_size(), Some((3, 2)));
        assert_eq!(tex.decode().unwrap(), img);
    }

    #[test]
    fn rejects_bytes_that_are_not_png() {
        let tex = Texture { width: 1, height: 1, png: b"GIF89a, not a png at all".to_vec() };
        assert_eq!(tex.png_size(), None);
        assert!(tex.decode().is_err());
    }

    #[test]
    fn serializes_as_base64() {
        let tex = Texture { width: 1, height: 1, png: vec![0, 1, 2, 250] };
        let json = serde_json::to_string(&tex).unwrap();
        assert_eq!(json, r#"{"width":1,"height":1,"png":"AAEC+g=="}"#);
        assert_eq!(serde_json::from_str::<Texture>(&json).unwrap(), tex);
        assert!(serde_json::from_str::<Texture>(r#"{"width":1,"height":1,"png":"!!"}"#).is_err());
    }
}
