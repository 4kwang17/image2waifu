//! Auto-rigger: turns a role-named [`LayerSet`] into a rigged [`Model`]
//! with blink, gaze, lip-sync mouth, head turn, breathing and hair physics,
//! from geometry alone (no machine learning).
//!
//! Not implemented yet: [`rig`] checks its input and returns
//! [`RigError::NotImplemented`]. The plan it follows is the "Auto-rigger"
//! section of `docs/design/rig.md`.

use std::collections::BTreeMap;
use std::fmt;

use serde::Serialize;
use vts_layers::{LayerSet, Role};
use vts_model::{Model, Rect};

/// How to rig a layer set.
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    /// The model's display name.
    pub name: String,
}

impl Default for Options {
    fn default() -> Self {
        Self { name: "character".to_owned() }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum RigError {
    #[error("the layer set lacks required roles: {}", names(.0))]
    MissingRoles(Vec<Role>),
    #[error("auto-rigging is not implemented yet (planned in docs/design/rig.md)")]
    NotImplemented,
}

/// A rigged model and the report on how it was built.
#[derive(Debug, Clone, PartialEq)]
pub struct Rigged {
    pub model: Model,
    pub report: Report,
}

/// What the rigger measured, built and left out, for the user's "check
/// motion" step (`docs/design/rig.md` 3.9). `vts rig` prints it and writes
/// it beside the model as JSON, through [`fmt::Display`] and
/// [`Serialize`], so fields can grow with the rigger without touching the
/// CLI.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
#[non_exhaustive]
pub struct Report {
    /// The measurements of 3.2 (`axis_x`, `hh`, `eye_y`, ...), canvas pixels.
    pub measurements: BTreeMap<String, f32>,
    /// Every warp built.
    pub warps: Vec<WarpSummary>,
    /// Each role or motion left out, with the reason.
    pub dropped: Vec<String>,
    /// Triangles the fold check flagged, one line each.
    pub folds: Vec<String>,
}

/// One warp of the deformer tree.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WarpSummary {
    pub id: String,
    pub rect: Rect,
    pub cols: u16,
    pub rows: u16,
}

impl fmt::Display for Report {
    /// One line per item, each section only when it has items; the fold
    /// check always says how it went.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.measurements.is_empty() {
            let list: Vec<String> = self.measurements.iter().map(|(name, v)| format!("{name} {v:.1}")).collect();
            writeln!(f, "measurements (px): {}", list.join(", "))?;
        }
        for w in &self.warps {
            let r = w.rect;
            writeln!(
                f,
                "warp {}: {} x {} cells over x {:.0}..{:.0}, y {:.0}..{:.0}",
                w.id,
                w.cols,
                w.rows,
                r.x,
                r.x + r.width,
                r.y,
                r.y + r.height
            )?;
        }
        for d in &self.dropped {
            writeln!(f, "dropped: {d}")?;
        }
        if self.folds.is_empty() {
            writeln!(f, "folds: none")?;
        }
        for fold in &self.folds {
            writeln!(f, "fold: {fold}")?;
        }
        Ok(())
    }
}

/// Rigs `layers` into a model.
pub fn rig(layers: &LayerSet, options: &Options) -> Result<Rigged, RigError> {
    let missing = layers.missing_required();
    if !missing.is_empty() {
        return Err(RigError::MissingRoles(missing));
    }
    let _ = options;
    Err(RigError::NotImplemented)
}

fn names(roles: &[Role]) -> String {
    roles.iter().map(Role::to_string).collect::<Vec<_>>().join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use vts_layers::Side;

    #[test]
    fn reports_missing_roles_before_anything_else() {
        let mut set = LayerSet::new(4, 4);
        set.insert(Role::Face, image::RgbaImage::new(4, 4)).unwrap();
        let err = rig(&set, &Options::default()).unwrap_err();
        assert_eq!(err.to_string(), "the layer set lacks required roles: eye_L, eye_R, mouth");
        for role in [Role::Eye(Side::Left), Role::Eye(Side::Right), Role::Mouth] {
            set.insert(role, image::RgbaImage::new(4, 4)).unwrap();
        }
        assert!(matches!(rig(&set, &Options::default()), Err(RigError::NotImplemented)));
    }

    #[test]
    fn a_report_prints_one_line_per_item() {
        assert_eq!(Report::default().to_string(), "folds: none\n");
        let mut report = Report::default();
        report.measurements.insert("hh".to_owned(), 190.25);
        report.measurements.insert("axis_x".to_owned(), 539.0);
        report.warps.push(WarpSummary {
            id: "face_turn".to_owned(),
            rect: Rect { x: 280.0, y: 300.0, width: 520.0, height: 480.0 },
            cols: 6,
            rows: 6,
        });
        report.dropped.push("hair_side_L: no pixel with alpha >= 8".to_owned());
        report.folds.push("face triangle 12 at AngleX 30, AngleY -30".to_owned());
        assert_eq!(
            report.to_string(),
            "measurements (px): axis_x 539.0, hh 190.2\n\
             warp face_turn: 6 x 6 cells over x 280..800, y 300..780\n\
             dropped: hair_side_L: no pixel with alpha >= 8\n\
             fold: face triangle 12 at AngleX 30, AngleY -30\n"
        );
    }
}
