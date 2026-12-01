//! The deformer tree (`docs/design/rig.md` 3.4): `body_warp` and
//! `upper_body` at the root, the `head` rotation under `upper_body`, and one
//! turn warp per feature under the head. Each warp's rect covers everywhere
//! its members' vertices can be after their own morphs, so no child point is
//! ever outside its lattice.
//!
//! The rect rule follows Iki's `motionReach`
//! (`packages/editor/src/auto-rig/drivers.ts`); the lattice sizing its
//! `lattice` (`grid.ts`).

use vts_model::{Deformer, Morph, RotationDeformer, RotationKey, RotationMorph, WarpDeformer, param};

use crate::body;
use crate::geom::{Bounds, cells_for};
use crate::measure::Measure;
use crate::motions::axis;
use crate::parts::{PartBuild, WarpId};
use crate::profile::{BODY_WARP, HEAD_STOPS, Lattice, WARP_GROW, head_roll};
use crate::report::WarpSummary;
use crate::turn::{Grid, Turn};

pub(crate) const UPPER_BODY: &str = "upper_body";
pub(crate) const HEAD: &str = "head";

/// Everywhere a part's vertices can be once its morphs have run: its sprite's
/// canvas box and, per vertex, the box spanned by summing each morph's least
/// and greatest offset.
pub(crate) fn reach(part: &PartBuild) -> Bounds {
    let mut b = part.sprite.canvas;
    for (i, p) in part.pos.iter().enumerate() {
        let (mut lo, mut hi) = ([0.0f32; 2], [0.0f32; 2]);
        for morph in &part.morphs {
            let (mut mlo, mut mhi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
            for key in &morph.keys {
                let o = key.offsets.get(i).copied().unwrap_or([0.0, 0.0]);
                for k in 0..2 {
                    mlo[k] = mlo[k].min(o[k]);
                    mhi[k] = mhi[k].max(o[k]);
                }
            }
            for k in 0..2 {
                lo[k] += mlo[k];
                hi[k] += mhi[k];
            }
        }
        b.include([p[0] + lo[0], p[1] + lo[1]]);
        b.include([p[0] + hi[0], p[1] + hi[1]]);
    }
    b
}

pub(crate) struct Tree {
    pub deformers: Vec<Deformer>,
    pub warps: Vec<WarpSummary>,
}

/// Builds the tree; `parts` are told nothing, the caller sets each part's
/// parent to its `warp`'s id.
pub(crate) fn build(parts: &[PartBuild], m: &Measure, turn: &Turn, has_body: bool) -> Tree {
    let mut tree = Tree { deformers: Vec::new(), warps: Vec::new() };
    if has_body {
        tree.warp(WarpId::BodyWarp, None, parts, m, Layout::Cells(BODY_WARP), |points| {
            body::body_warp_morphs(m, points)
        });
    }
    tree.deformers.push(Deformer::Rotation(RotationDeformer {
        id: UPPER_BODY.to_owned(),
        parent: None,
        pivot: body::body_pivot(m),
        morphs: body::upper_body_morphs(m, has_body),
    }));
    let roll = head_roll(has_body);
    tree.deformers.push(Deformer::Rotation(RotationDeformer {
        id: HEAD.to_owned(),
        parent: Some(UPPER_BODY.to_owned()),
        pivot: [m.axis_x, m.chin_y],
        morphs: vec![RotationMorph {
            axes: vec![axis(param::ANGLE_Z, &HEAD_STOPS)],
            keys: HEAD_STOPS
                .iter()
                .map(|&v| RotationKey { angle: v / 30.0 * roll, ..RotationKey::default() })
                .collect(),
        }],
    }));
    for id in WarpId::TURNS {
        let family = id.family().expect("head warps have a family");
        tree.warp(id, Some(HEAD), parts, m, Layout::Grid(turn.grid(family)), |points| vec![turn.morph(family, points)]);
    }
    tree
}

/// How a warp's lattice is cut: about so many cells per `hh` over its rect,
/// or on a fixed grid (its rect grown to whole cells of it).
enum Layout {
    Cells(Lattice),
    Grid(Grid),
}

impl Tree {
    /// Adds warp `id` over its members, if it has any.
    fn warp(
        &mut self,
        id: WarpId,
        parent: Option<&str>,
        parts: &[PartBuild],
        m: &Measure,
        layout: Layout,
        morphs: impl FnOnce(&[[f32; 2]]) -> Vec<Morph>,
    ) {
        let Some(rect) = parts.iter().filter(|p| p.warp == id).map(reach).reduce(Bounds::union) else {
            return;
        };
        let mut rect = rect.grow(WARP_GROW * m.hh);
        let (cols, rows) = match layout {
            Layout::Cells(Lattice::Fixed(c, r)) => (c, r),
            Layout::Cells(Lattice::ByHead(cells)) => {
                let cell = m.hh / cells.per_hh;
                (cells_for(rect.w(), cell, cells.min, cells.max), cells_for(rect.h(), cell, cells.min, cells.max))
            }
            Layout::Grid(grid) => {
                // Whole cells of the grid, so the control points sit on it.
                let (x0, cols) = grid.span(0, rect.x0, rect.x1);
                let (y0, rows) = grid.span(1, rect.y0, rect.y1);
                rect = Bounds::new(x0, y0, x0 + f32::from(cols) * grid.cell, y0 + f32::from(rows) * grid.cell);
                (cols, rows)
            }
        };
        let mut warp = WarpDeformer {
            id: id.id().to_owned(),
            parent: parent.map(str::to_owned),
            rect: rect.to_rect(),
            cols,
            rows,
            morphs: Vec::new(),
        };
        let points: Vec<[f32; 2]> =
            (0..=rows).flat_map(|r| (0..=cols).map(move |c| (c, r))).map(|(c, r)| warp.rest_point(c, r)).collect();
        warp.morphs = morphs(&points);
        self.warps.push(WarpSummary { id: warp.id.clone(), rect: warp.rect, cols, rows });
        self.deformers.push(Deformer::Warp(warp));
    }
}
