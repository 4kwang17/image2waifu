//! The bangs and their side locks (`docs/design/rig.md` 3.6): a decomposed
//! `hair_front` is one layer, but the locks hanging beside the face swing
//! on their own pendulums, not with the bangs. Columns whose paint reaches
//! well below the eye row belong to a lock (the bangs end near the eyes);
//! their runs, left and right of the face's axis, are the locks. Each vertex
//! of the layer's single mesh gets a share of each region's sway, blended
//! across a band so that a lock swinging toward the bangs never folds the
//! triangles that bridge them, and growing from the lock's root, where it
//! leaves the bangs, so nothing tears there.
//!
//! This design's own: Iki rigs side locks only from their own layers.

use image::RgbaImage;
use vts_layers::Side;

use crate::geom::{Bounds, smoothstep};
use crate::measure::Measure;
use crate::profile::{
    LOCK_BLEND, LOCK_DROP, LOCK_GAP, LOCK_MIN_WIDTH, LOCK_ROOT, LOCK_TIP_FROM, OPAQUE_ALPHA, SWAY_CURVE,
};

/// One side lock: its columns and rows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Lock {
    pub x0: f32,
    pub x1: f32,
    /// Where it starts to swing (it is still the bangs' above).
    pub root: f32,
    pub bottom: f32,
}

/// How `hair_front` divides into bangs and locks.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FrontSplit {
    pub top: f32,
    /// The lowest paint outside the locks.
    pub bangs_bottom: f32,
    /// `[left, right]`: the character's left lock is on the viewer's right.
    pub locks: [Option<Lock>; 2],
    /// How far a lock's sway reaches past its columns, pixels.
    blend: f32,
}

impl FrontSplit {
    /// Splits the layer `img` (crop box `crop`).
    pub fn new(img: &RgbaImage, crop: Bounds, m: &Measure) -> Self {
        let hh = m.hh;
        let (x0, x1) = (crop.x0.max(0.0) as u32, (crop.x1 as u32).min(img.width()));
        let (y0, y1) = (crop.y0.max(0.0) as u32, (crop.y1 as u32).min(img.height()));
        // The lowest opaque pixel of each column.
        let bottoms: Vec<Option<f32>> = (x0..x1)
            .map(|x| (y0..y1).rev().find(|&y| img.get_pixel(x, y)[3] >= OPAQUE_ALPHA).map(|y| y as f32 + 1.0))
            .collect();
        let deep = m.eye_y + LOCK_DROP * hh;
        // Runs of lock columns, short gaps bridged, narrow runs dropped.
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for (i, b) in bottoms.iter().enumerate() {
            if !b.is_some_and(|b| b > deep) {
                continue;
            }
            let x = x0 + i as u32;
            match runs.last_mut() {
                Some(run) if (x - run.1) as f32 <= LOCK_GAP * hh + 1.0 => run.1 = x,
                _ => runs.push((x, x)),
            }
        }
        runs.retain(|&(a, b)| (b + 1 - a) as f32 >= LOCK_MIN_WIDTH * hh);
        let root = (m.eye_y - LOCK_ROOT * hh).max(crop.y0);
        let lock = |on_side: &dyn Fn(f32) -> bool| -> Option<Lock> {
            let mine: Vec<(u32, u32)> =
                runs.iter().copied().filter(|&(a, b)| on_side((a + b + 1) as f32 / 2.0)).collect();
            let (a, b) = (mine.iter().map(|r| r.0).min()?, mine.iter().map(|r| r.1).max()?);
            let bottom = (a..=b).filter_map(|x| bottoms[(x - x0) as usize]).fold(root + 1.0, f32::max);
            Some(Lock { x0: a as f32, x1: (b + 1) as f32, root, bottom })
        };
        let locks = [lock(&|cx| cx > m.axis_x), lock(&|cx| cx < m.axis_x)];
        let in_lock = |x: f32| locks.iter().flatten().any(|l| x >= l.x0 && x < l.x1);
        let bangs_bottom = (x0..x1)
            .zip(&bottoms)
            .filter(|(x, _)| !in_lock(*x as f32 + 0.5))
            .filter_map(|(_, b)| *b)
            .fold(crop.y0 + 1.0, f32::max);
        Self { top: crop.y0, bangs_bottom, locks, blend: LOCK_BLEND * hh }
    }

    /// How much of lock `side`'s columns `x` is in: 1 inside, easing to 0
    /// over `LOCK_BLEND` hh outside.
    fn member(&self, side: Side, x: f32) -> f32 {
        let Some(l) = self.locks[crate::measure::si(side)] else { return 0.0 };
        if x < l.x0 {
            smoothstep(l.x0 - self.blend, l.x0, x)
        } else if x > l.x1 {
            smoothstep(l.x1 + self.blend, l.x1, x)
        } else {
            1.0
        }
    }

    /// The bangs' share of their sway at `p`: growing from the layer's top
    /// to the bangs' tips, less what the locks take.
    pub fn bangs(&self, p: [f32; 2]) -> f32 {
        let t = ((p[1] - self.top) / (self.bangs_bottom - self.top).max(1.0)).clamp(0.0, 1.0);
        let locks = self.member(Side::Left, p[0]) + self.member(Side::Right, p[0]);
        t.powf(SWAY_CURVE) * (1.0 - locks).max(0.0)
    }

    /// Lock `side`'s share of its own sway at `p` (`tip`: of its lower
    /// segment's, from `LOCK_TIP_FROM` of its length down).
    pub fn lock(&self, side: Side, p: [f32; 2], tip: bool) -> f32 {
        let Some(l) = self.locks[crate::measure::si(side)] else { return 0.0 };
        let t = ((p[1] - l.root) / (l.bottom - l.root).max(1.0)).clamp(0.0, 1.0);
        let t = if tip { ((t - LOCK_TIP_FROM) / (1.0 - LOCK_TIP_FROM)).max(0.0) } else { t };
        t.powf(SWAY_CURVE) * self.member(side, p[0])
    }
}

#[cfg(test)]
mod tests {
    use image::Rgba;

    use super::*;
    use crate::measure::Layers;
    use crate::tests::{H, W, full_set};

    /// Bangs over the face (x 120..280 down to y 200) with a lock on each
    /// side falling to y 420 (x 90..120 and 280..310).
    fn bangs_with_locks() -> RgbaImage {
        RgbaImage::from_fn(W, H, |x, y| {
            let bangs = (120..280).contains(&x) && (60..200).contains(&y);
            let lock = ((90..120).contains(&x) || (280..310).contains(&x)) && (60..420).contains(&y);
            if bangs || lock { Rgba([70, 50, 40, 255]) } else { Rgba([0, 0, 0, 0]) }
        })
    }

    #[test]
    fn locks_are_the_columns_hanging_below_the_eyes() {
        let set = full_set();
        let mut dropped = Vec::new();
        let layers = Layers::collect(&set, &mut dropped).unwrap();
        let m = Measure::new(&layers).unwrap();
        let img = bangs_with_locks();
        let split = FrontSplit::new(&img, Bounds::new(90.0, 60.0, 310.0, 420.0), &m);
        let [left, right] = split.locks.map(|l| l.expect("a lock each side"));
        assert_eq!((left.x0, left.x1, left.bottom), (280.0, 310.0, 420.0));
        assert_eq!((right.x0, right.x1), (90.0, 120.0));
        assert_eq!(split.bangs_bottom, 200.0);
        // A lock's tip sways all its own; the bangs' middle none of it.
        assert_eq!(split.lock(Side::Left, [295.0, 420.0], false), 1.0);
        assert_eq!(split.lock(Side::Left, [200.0, 300.0], false), 0.0);
        assert!(split.lock(Side::Left, [295.0, left.root], false) == 0.0, "nothing moves at the root");
        assert!(split.lock(Side::Left, [295.0, 300.0], true) < split.lock(Side::Left, [295.0, 300.0], false));
        assert_eq!(split.bangs([200.0, 200.0]), 1.0);
        assert_eq!(split.bangs([295.0, 400.0]), 0.0);
    }

    #[test]
    fn bangs_without_long_locks_have_none() {
        let set = full_set();
        let mut dropped = Vec::new();
        let layers = Layers::collect(&set, &mut dropped).unwrap();
        let m = Measure::new(&layers).unwrap();
        let img = RgbaImage::from_fn(W, H, |x, y| {
            if (90..310).contains(&x) && (60..140).contains(&y) { Rgba([70, 50, 40, 255]) } else { Rgba([0; 4]) }
        });
        let split = FrontSplit::new(&img, Bounds::new(90.0, 60.0, 310.0, 140.0), &m);
        assert_eq!(split.locks, [None, None]);
        assert_eq!(split.bangs([200.0, 140.0]), 1.0);
    }
}
