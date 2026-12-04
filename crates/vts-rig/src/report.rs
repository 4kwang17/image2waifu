//! The rig report (`docs/design/rig.md` 3.9): what the rigger measured,
//! built, left out and found suspicious, for the user's "check motion" step.

use std::collections::BTreeMap;
use std::fmt;

use serde::Serialize;
use vts_model::Rect;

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
    /// Every part built, in draw order.
    pub parts: Vec<PartSummary>,
    /// Atlas page sizes, `[width, height]` texels.
    pub pages: Vec<[u32; 2]>,
    /// Every warp built.
    pub warps: Vec<WarpSummary>,
    /// Each role or motion left out, with the reason.
    pub dropped: Vec<String>,
    /// What the rigger made itself for lack of a layer (a painted blush).
    pub added: Vec<String>,
    /// Layers that look wrong (a nose much larger than a nose, a stray
    /// island of another colour): the model is built, but check these.
    pub warnings: Vec<String>,
    /// How many poses the fold check evaluated (0 when it did not run).
    pub fold_poses: usize,
    /// Triangles the fold check flagged, one line per part.
    pub folds: Vec<String>,
}

/// One part of the model.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PartSummary {
    pub id: String,
    /// The deformer it hangs from.
    pub parent: String,
    pub vertices: usize,
    pub triangles: usize,
    /// Atlas page index.
    pub page: u32,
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
        if !self.parts.is_empty() {
            let list: Vec<String> =
                self.parts.iter().map(|p| format!("{} {}/{}", p.id, p.vertices, p.triangles)).collect();
            writeln!(f, "parts (vertices/triangles): {}", list.join(", "))?;
        }
        if !self.pages.is_empty() {
            let list: Vec<String> = self.pages.iter().map(|[w, h]| format!("{w}x{h}")).collect();
            writeln!(f, "atlas pages: {}", list.join(", "))?;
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
        for a in &self.added {
            writeln!(f, "added: {a}")?;
        }
        for w in &self.warnings {
            writeln!(f, "warning: {w}")?;
        }
        if self.fold_poses > 0 {
            writeln!(f, "fold check: {} poses", self.fold_poses)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_report_prints_one_line_per_item() {
        assert_eq!(Report::default().to_string(), "folds: none\n");
        let mut report = Report::default();
        report.measurements.insert("hh".to_owned(), 190.25);
        report.measurements.insert("axis_x".to_owned(), 539.0);
        report.parts.push(PartSummary {
            id: "face".to_owned(),
            parent: "face_turn".to_owned(),
            vertices: 300,
            triangles: 480,
            page: 0,
        });
        report.pages.push([2048, 1024]);
        report.warps.push(WarpSummary {
            id: "face_turn".to_owned(),
            rect: Rect { x: 280.0, y: 300.0, width: 520.0, height: 480.0 },
            cols: 6,
            rows: 6,
        });
        report.dropped.push("hair_side_L: no pixel with alpha >= 8".to_owned());
        report.added.push("blush_L, blush_R: painted".to_owned());
        report.warnings.push("nose: its box is 47 x 45 px".to_owned());
        report.fold_poses = 600;
        report.folds.push("face triangle 12 at AngleX 30, AngleY -30".to_owned());
        assert_eq!(
            report.to_string(),
            "measurements (px): axis_x 539.0, hh 190.2\n\
             parts (vertices/triangles): face 300/480\n\
             atlas pages: 2048x1024\n\
             warp face_turn: 6 x 6 cells over x 280..800, y 300..780\n\
             dropped: hair_side_L: no pixel with alpha >= 8\n\
             added: blush_L, blush_R: painted\n\
             warning: nose: its box is 47 x 45 px\n\
             fold check: 600 poses\n\
             fold: face triangle 12 at AngleX 30, AngleY -30\n"
        );
    }
}
