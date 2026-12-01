//! Part meshes from the alpha (`docs/design/rig.md` 3.3): a regular grid over
//! the crop box, cells without paint dropped, and the mouth's lip-line cut
//! that lets a closed drawing open in two islands (3.6).
//!
//! The grid and its triangle split follow Iki's `gridMesh` and `columnMesh`
//! (`packages/editor/src/auto-rig/layout.ts`); the paint test replaces its
//! `painted` row spans (`face-mesh.ts`) with a coverage query.

use crate::geom::{Bounds, cells_for};
use crate::profile::{CELL_REACH, Cells, LIP_SNAP};
use crate::raster::Coverage;

/// A triangle mesh in canvas pixels before texturing.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GridMesh {
    pub pos: Vec<[f32; 2]>,
    pub indices: Vec<u16>,
    /// Per vertex: on the upper island of a cut mesh (always false uncut).
    pub upper: Vec<bool>,
}

/// Column and row lines over `b` for cells of about `hh / per_hh` pixels.
pub(crate) fn grid_lines(b: Bounds, cells: Cells, hh: f32) -> (Vec<f32>, Vec<f32>) {
    let cell = hh / cells.per_hh;
    let cols = cells_for(b.w(), cell, cells.min, cells.max);
    let rows = cells_for(b.h(), cell, cells.min, cells.max);
    (lines(b.x0, b.x1, cols), lines(b.y0, b.y1, rows))
}

/// `n + 1` evenly spaced lines from `a` to `b`, both ends exact.
pub(crate) fn lines(a: f32, b: f32, n: u16) -> Vec<f32> {
    (0..=n).map(|i| if i == n { b } else { a + (b - a) * f32::from(i) / f32::from(n) }).collect()
}

/// A part's mesh: the grid over its crop box, keeping the cells with paint
/// (alpha >= 8) within `CELL_REACH` pixels. `None` when no cell has any.
pub(crate) fn part_mesh(cov: &Coverage, crop: Bounds, cells: Cells, hh: f32) -> Option<GridMesh> {
    let (xs, ys) = grid_lines(crop, cells, hh);
    lattice_mesh(&xs, &ys, None, |cell| cov.any_near(cell, CELL_REACH))
}

/// The mouth's mesh: the grid with a row exactly on the lip line `lip_y`,
/// whose vertices are duplicated so the cells above and below it form two
/// islands that can part.
pub(crate) fn mouth_mesh(cov: &Coverage, crop: Bounds, cells: Cells, hh: f32, lip_y: f32) -> Option<GridMesh> {
    let (xs, mut ys) = grid_lines(crop, cells, hh);
    let cut = lip_row(&mut ys, lip_y);
    lattice_mesh(&xs, &ys, cut, |cell| cov.any_near(cell, CELL_REACH))
}

/// Puts a row on `lip_y`: the nearest interior row moves there when within
/// `LIP_SNAP` of a cell, otherwise a row is added. Returns its index, or
/// `None` when `lip_y` is not strictly inside the rows.
pub(crate) fn lip_row(ys: &mut Vec<f32>, lip_y: f32) -> Option<usize> {
    let (first, last) = (ys[0], ys[ys.len() - 1]);
    if !(lip_y > first && lip_y < last) {
        return None;
    }
    let cell = (last - first) / (ys.len() - 1) as f32;
    let nearest = (1..ys.len() - 1).min_by(|&a, &b| (ys[a] - lip_y).abs().total_cmp(&(ys[b] - lip_y).abs()));
    if let Some(r) = nearest
        && (ys[r] - lip_y).abs() <= LIP_SNAP * cell
    {
        ys[r] = lip_y;
        return Some(r);
    }
    let at = ys.iter().position(|&y| y > lip_y).expect("lip_y lies below the last row");
    ys.insert(at, lip_y);
    Some(at)
}

/// A mesh on the lattice `xs × ys`, two triangles per kept cell (`keep`
/// sees the cell's box), unused vertices dropped. With `cut = Some(k)`, the
/// vertices of row `k` are duplicated: cells above use one copy (the upper
/// island), cells below the other.
pub(crate) fn lattice_mesh(
    xs: &[f32],
    ys: &[f32],
    cut: Option<usize>,
    keep: impl Fn(Bounds) -> bool,
) -> Option<GridMesh> {
    let (cols, rows) = (xs.len() - 1, ys.len() - 1);
    // Vertex slots: (row, col, upper copy); the upper copy only exists on the cut row.
    let mut slot = vec![[u32::MAX; 2]; (rows + 1) * (cols + 1)];
    let mut mesh = GridMesh { pos: Vec::new(), indices: Vec::new(), upper: Vec::new() };
    let mut vertex = |mesh: &mut GridMesh, r: usize, c: usize, upper_cell: bool| -> u16 {
        let on_cut = cut == Some(r);
        let upper = cut.is_some_and(|k| r < k || (r == k && upper_cell));
        let copy = usize::from(on_cut && upper_cell);
        let id = &mut slot[r * (cols + 1) + c][copy];
        if *id == u32::MAX {
            *id = mesh.pos.len() as u32;
            mesh.pos.push([xs[c], ys[r]]);
            mesh.upper.push(upper);
        }
        // At most 257 x 258 lattice points, far below u16::MAX for our cell caps.
        *id as u16
    };
    for r in 0..rows {
        let upper_cell = cut.is_some_and(|k| r < k);
        for c in 0..cols {
            if !keep(Bounds::new(xs[c], ys[r], xs[c + 1], ys[r + 1])) {
                continue;
            }
            let tl = vertex(&mut mesh, r, c, upper_cell);
            let tr = vertex(&mut mesh, r, c + 1, upper_cell);
            let bl = vertex(&mut mesh, r + 1, c, upper_cell);
            let br = vertex(&mut mesh, r + 1, c + 1, upper_cell);
            mesh.indices.extend([bl, br, tl, tl, br, tr]);
        }
    }
    (!mesh.indices.is_empty()).then_some(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};

    #[test]
    fn empty_cells_are_dropped_with_their_vertices() {
        // Paint x 0..9 of a 40 x 10 box: pixel 8 is within 2 px of the second
        // column of 10 px cells, nothing reaches the third.
        let mut img = RgbaImage::new(40, 10);
        for y in 0..10 {
            for x in 0..9 {
                img.put_pixel(x, y, Rgba([1, 2, 3, 255]));
            }
        }
        let cov = Coverage::new(&img, 8);
        let cells = Cells { per_hh: 1.0, min: 4, max: 4 };
        let mesh = part_mesh(&cov, Bounds::new(0.0, 0.0, 40.0, 10.0), cells, 10.0).unwrap();
        assert!(mesh.pos.iter().all(|p| p[0] <= 20.0), "{:?}", mesh.pos);
        assert_eq!(mesh.indices.len(), 2 * 4 * 6);
        assert!(mesh.indices.iter().all(|&i| usize::from(i) < mesh.pos.len()));
    }

    #[test]
    fn the_lip_row_snaps_or_is_added() {
        let mut ys = vec![0.0, 10.0, 20.0, 30.0];
        assert_eq!(lip_row(&mut ys, 11.0), Some(1));
        assert_eq!(ys, vec![0.0, 11.0, 20.0, 30.0]);
        let mut ys = vec![0.0, 10.0, 20.0];
        assert_eq!(lip_row(&mut ys, 15.0), Some(2));
        assert_eq!(ys, vec![0.0, 10.0, 15.0, 20.0]);
        let mut ys = vec![0.0, 10.0];
        assert_eq!(lip_row(&mut ys, 4.0), Some(1));
        assert_eq!(lip_row(&mut vec![0.0, 10.0], 10.0), None);
    }

    #[test]
    fn a_cut_mesh_has_two_islands_sharing_no_vertex() {
        let xs = lines(0.0, 20.0, 2);
        let ys = vec![0.0, 5.0, 10.0];
        let mesh = lattice_mesh(&xs, &ys, Some(1), |_| true).unwrap();
        // 3 x 3 lattice plus 3 duplicated points on the cut row.
        assert_eq!(mesh.pos.len(), 12);
        for tri in mesh.indices.chunks(3) {
            let ups: Vec<bool> = tri.iter().map(|&i| mesh.upper[usize::from(i)]).collect();
            assert!(ups.iter().all(|&u| u == ups[0]), "a triangle spans both islands");
        }
        assert_eq!(mesh.upper.iter().filter(|&&u| u).count(), 6);
    }
}
