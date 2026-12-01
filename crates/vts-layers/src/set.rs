use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use image::RgbaImage;

use crate::Role;
use crate::ops;

#[derive(Debug, thiserror::Error)]
pub enum LayersError {
    #[error("cannot access {}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("cannot read or write image {}", path.display())]
    Image {
        path: PathBuf,
        #[source]
        source: image::ImageError,
    },
    #[error("layer {role} is {got:?} px, but the canvas is {expected:?} px")]
    SizeMismatch { role: Role, expected: (u32, u32), got: (u32, u32) },
    /// The input cannot become a usable layer set (missing or empty parts).
    #[error("{0}")]
    Unusable(String),
}

impl LayersError {
    pub(crate) fn io(path: &Path, source: std::io::Error) -> Self {
        Self::Io { path: path.to_owned(), source }
    }

    pub(crate) fn image(path: &Path, source: image::ImageError) -> Self {
        Self::Image { path: path.to_owned(), source }
    }
}

/// Role-named layers on one shared canvas, iterated in paint order.
#[derive(Debug, Clone)]
pub struct LayerSet {
    width: u32,
    height: u32,
    layers: BTreeMap<Role, RgbaImage>,
}

impl LayerSet {
    pub fn new(width: u32, height: u32) -> Self {
        Self { width, height, layers: BTreeMap::new() }
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// Adds or replaces a layer, returning the one it replaced.
    pub fn insert(&mut self, role: Role, image: RgbaImage) -> Result<Option<RgbaImage>, LayersError> {
        if image.dimensions() != (self.width, self.height) {
            return Err(LayersError::SizeMismatch {
                role,
                expected: (self.width, self.height),
                got: image.dimensions(),
            });
        }
        Ok(self.layers.insert(role, image))
    }

    pub fn get(&self, role: Role) -> Option<&RgbaImage> {
        self.layers.get(&role)
    }

    /// Layers back to front.
    pub fn iter(&self) -> impl Iterator<Item = (Role, &RgbaImage)> {
        self.layers.iter().map(|(r, img)| (*r, img))
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// Required roles this set lacks; empty when it can be rigged.
    pub fn missing_required(&self) -> Vec<Role> {
        Role::REQUIRED.into_iter().filter(|r| !self.layers.contains_key(r)).collect()
    }

    /// All layers composited in paint order: what the character looks like at rest.
    pub fn flatten(&self) -> RgbaImage {
        let mut out = RgbaImage::new(self.width, self.height);
        for img in self.layers.values() {
            ops::over(&mut out, img);
        }
        out
    }

    /// Loads every `<role>.png` in `dir`. Files whose name is not a role
    /// (a `preview.png`, say) are ignored.
    pub fn load_dir(dir: &Path) -> Result<Self, LayersError> {
        let entries = fs::read_dir(dir).map_err(|e| LayersError::io(dir, e))?;
        let mut found = Vec::new();
        for entry in entries {
            let path = entry.map_err(|e| LayersError::io(dir, e))?.path();
            if let Some(role) = role_of_png(&path) {
                found.push((role, path));
            }
        }
        found.sort();
        let Some((_, first)) = found.first() else {
            return Err(LayersError::Unusable(format!(
                "no role layers (face.png, eye_L.png, ...) in {}",
                dir.display()
            )));
        };
        let (w, h) = image::image_dimensions(first).map_err(|e| LayersError::image(first, e))?;
        let mut set = Self::new(w, h);
        for (role, path) in found {
            let img = image::open(&path).map_err(|e| LayersError::image(&path, e))?.into_rgba8();
            set.insert(role, img)?;
        }
        Ok(set)
    }

    /// Writes each layer as `<role>.png` into `dir`, creating it if needed, and
    /// removes role files an earlier save left that this set no longer has.
    pub fn save_dir(&self, dir: &Path) -> Result<(), LayersError> {
        fs::create_dir_all(dir).map_err(|e| LayersError::io(dir, e))?;
        for entry in fs::read_dir(dir).map_err(|e| LayersError::io(dir, e))? {
            let path = entry.map_err(|e| LayersError::io(dir, e))?.path();
            if role_of_png(&path).is_some_and(|r| !self.layers.contains_key(&r)) {
                fs::remove_file(&path).map_err(|e| LayersError::io(&path, e))?;
            }
        }
        for (role, img) in &self.layers {
            let path = dir.join(format!("{role}.png"));
            img.save(&path).map_err(|e| LayersError::image(&path, e))?;
        }
        Ok(())
    }
}

fn role_of_png(path: &Path) -> Option<Role> {
    if !path.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")) {
        return None;
    }
    path.file_stem()?.to_str()?.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Side;
    use image::Rgba;

    #[test]
    fn rejects_a_layer_of_another_size() {
        let mut set = LayerSet::new(4, 4);
        let err = set.insert(Role::Face, RgbaImage::new(4, 5)).unwrap_err();
        assert!(matches!(err, LayersError::SizeMismatch { role: Role::Face, .. }));
    }

    #[test]
    fn reports_missing_required_roles() {
        let mut set = LayerSet::new(2, 2);
        set.insert(Role::Face, RgbaImage::new(2, 2)).unwrap();
        set.insert(Role::Eye(Side::Left), RgbaImage::new(2, 2)).unwrap();
        assert_eq!(set.missing_required(), vec![Role::Eye(Side::Right), Role::Mouth]);
    }

    #[test]
    fn flatten_paints_front_roles_last() {
        let mut set = LayerSet::new(1, 1);
        set.insert(Role::HairFront, RgbaImage::from_pixel(1, 1, Rgba([255, 0, 0, 255]))).unwrap();
        set.insert(Role::Face, RgbaImage::from_pixel(1, 1, Rgba([0, 255, 0, 255]))).unwrap();
        assert_eq!(set.flatten().get_pixel(0, 0).0, [255, 0, 0, 255]);
    }

    #[test]
    fn save_then_load_round_trips_and_prunes_stale_roles() {
        let dir = std::env::temp_dir().join(format!("vts-layers-set-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut set = LayerSet::new(3, 2);
        set.insert(Role::Face, RgbaImage::from_pixel(3, 2, Rgba([1, 2, 3, 255]))).unwrap();
        set.insert(Role::Nose, RgbaImage::from_pixel(3, 2, Rgba([4, 5, 6, 128]))).unwrap();
        set.save_dir(&dir).unwrap();
        fs::write(dir.join("preview.png"), b"not a role").unwrap();

        let mut smaller = LayerSet::new(3, 2);
        smaller.insert(Role::Face, RgbaImage::from_pixel(3, 2, Rgba([7, 8, 9, 255]))).unwrap();
        smaller.save_dir(&dir).unwrap();

        let loaded = LayerSet::load_dir(&dir).unwrap();
        assert_eq!(loaded.iter().map(|(r, _)| r).collect::<Vec<_>>(), vec![Role::Face]);
        assert_eq!(loaded.get(Role::Face).unwrap().get_pixel(2, 1).0, [7, 8, 9, 255]);
        assert!(dir.join("preview.png").exists(), "non-role files are left alone");
        fs::remove_dir_all(&dir).unwrap();
    }
}
