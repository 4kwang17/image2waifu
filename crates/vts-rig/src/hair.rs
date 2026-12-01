//! The bangs and their side locks (`docs/design/rig.md` 3.6): a decomposed
//! `hair_front` is one layer, but the locks hanging beside the face swing
//! on their own pendulums, not with the bangs. Columns whose paint reaches
//! well below the eye row belong to a lock (the bangs end near the eyes);
//! their runs, left and right of the face's axis, are the locks. Each vertex
//! of the layer's single mesh gets a share of each region's sway, blended
//! across a band so that a lock swinging against the bangs never folds the
//! triangles that bridge them, and growing from the lock's root, where it
//! leaves the bangs, so nothing tears there.
//!
//! The band widens down the lock with how far the lock's two links and the
//! bangs can swing apart at that row, so the sway's slope across it stays
//! under `LOCK_SHEAR`: a sway moves every point sideways only, so a
//! triangle's area changes only with that slope (its change down the lock
//! is a shear, which keeps the area). Where two locks' bands overlap, their
//! shares are scaled to sum to 1.
//!
//! This design's own: Iki rigs side locks only from their own layers.

use image::RgbaImage;
use vts_layers::Side;

use crate::geom::{Bounds, smoothstep};
use crate::measure::Measure;
use crate::profile::{
    CROP_ALPHA, LOCK_BLEND, LOCK_DROP, LOCK_GAP, LOCK_MIN_WIDTH, LOCK_ROOT, LOCK_SHEAR, LOCK_TIP_FROM, OPAQUE_ALPHA,
    SWAY_BANGS, SWAY_CURVE, SWAY_LOCK, SWAY_LOCK_TIP,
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

impl Lock {
    /// How far down its swinging length `y` lies, `0..=1`.
    fn t(&self, y: f32) -> f32 {
        ((y - self.root) / (self.bottom - self.root).max(1.0)).clamp(0.0, 1.0)
    }
}

/// How far down a lock's lower link `t` (down the whole lock) lies, `0..=1`.
fn tip(t: f32) -> f32 {
    ((t - LOCK_TIP_FROM) / (1.0 - LOCK_TIP_FROM)).max(0.0)
}

/// How `hair_front` divides into bangs and locks.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FrontSplit {
    pub top: f32,
    /// The lowest paint outside the locks.
    pub bangs_bottom: f32,
    /// `[left, right]`: the character's left lock is on the viewer's right.
    pub locks: [Option<Lock>; 2],
    hh: f32,
}

impl FrontSplit {
    /// Splits the layer `img` (crop box `crop`).
    pub fn new(img: &RgbaImage, crop: Bounds, m: &Measure) -> Self {
        let hh = m.hh;
        let (x0, x1) = (crop.x0.max(0.0) as u32, (crop.x1 as u32).min(img.width()));
        let (y0, y1) = (crop.y0.max(0.0) as u32, (crop.y1 as u32).min(img.height()));
        // The lowest pixel of each column at least `alpha` opaque.
        let bottoms = |alpha: u8| -> Vec<Option<f32>> {
            (x0..x1)
                .map(|x| (y0..y1).rev().find(|&y| img.get_pixel(x, y)[3] >= alpha).map(|y| y as f32 + 1.0))
                .collect()
        };
        let (opaque, faint) = (bottoms(OPAQUE_ALPHA), bottoms(CROP_ALPHA));
        let deep = m.eye_y + LOCK_DROP * hh;
        // Runs of lock columns, short gaps bridged, narrow runs dropped.
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for (i, b) in opaque.iter().enumerate() {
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
            let bottom = (a..=b).filter_map(|x| opaque[(x - x0) as usize]).fold(root + 1.0, f32::max);
            Some(Lock { x0: a as f32, x1: (b + 1) as f32, root, bottom })
        };
        // A run centred on the axis is the left lock's (not dropped).
        let locks = [lock(&|cx| cx >= m.axis_x), lock(&|cx| cx < m.axis_x)];
        let in_lock = |x: f32| locks.iter().flatten().any(|l| x >= l.x0 && x < l.x1);
        // The bangs' tips: their lowest opaque paint, or, for bangs drawn
        // translucent all over, their lowest paint at all (else the whole
        // layer below its top row would sway as one block).
        let lowest = |bottoms: &[Option<f32>]| {
            (x0..x1).zip(bottoms).filter(|(x, _)| !in_lock(*x as f32 + 0.5)).filter_map(|(_, b)| *b).reduce(f32::max)
        };
        let bangs_bottom = lowest(&opaque).or_else(|| lowest(&faint)).unwrap_or(crop.y1).max(crop.y0 + 1.0);
        Self { top: crop.y0, bangs_bottom, locks, hh }
    }

    /// How far down the bangs `y` lies, `0..=1`.
    fn t_bangs(&self, y: f32) -> f32 {
        ((y - self.top) / (self.bangs_bottom - self.top).max(1.0)).clamp(0.0, 1.0)
    }

    /// How wide lock `l`'s band is at row `y`: at least `LOCK_BLEND` hh,
    /// and wide enough that the sway's slope across it (smoothstep's
    /// steepest, 1.5 over its width, times how far the lock's two links and
    /// the bangs can swing apart there, all at full and opposite) stays
    /// under `LOCK_SHEAR`.
    fn band(&self, l: &Lock, y: f32) -> f32 {
        let t = l.t(y);
        let apart = SWAY_LOCK * t.powf(SWAY_CURVE)
            + SWAY_LOCK_TIP * tip(t).powf(SWAY_CURVE)
            + SWAY_BANGS * self.t_bangs(y).powf(SWAY_CURVE);
        (LOCK_BLEND * self.hh).max(1.5 * apart * self.hh / LOCK_SHEAR)
    }

    /// How much of lock `side`'s columns `p` is in: 1 inside, easing to 0
    /// over the lock's band at `p`'s row outside.
    fn reach(&self, side: Side, p: [f32; 2]) -> f32 {
        let Some(l) = self.locks[crate::measure::si(side)] else { return 0.0 };
        let x = p[0];
        if x < l.x0 {
            smoothstep(l.x0 - self.band(&l, p[1]), l.x0, x)
        } else if x > l.x1 {
            smoothstep(l.x1 + self.band(&l, p[1]), l.x1, x)
        } else {
            1.0
        }
    }

    /// `[left, right]` locks' shares of `p`, scaled to sum to at most 1
    /// where their bands overlap (each lock's sway would count twice).
    fn members(&self, p: [f32; 2]) -> [f32; 2] {
        let m = [self.reach(Side::Left, p), self.reach(Side::Right, p)];
        let sum = m[0] + m[1];
        if sum > 1.0 { m.map(|v| v / sum) } else { m }
    }

    /// The bangs' share of their sway at `p`: growing from the layer's top
    /// to the bangs' tips, less what the locks take.
    pub fn bangs(&self, p: [f32; 2]) -> f32 {
        let [l, r] = self.members(p);
        self.t_bangs(p[1]).powf(SWAY_CURVE) * (1.0 - l - r).max(0.0)
    }

    /// Lock `side`'s share of its own sway at `p` (`tip`: of its lower
    /// segment's, from `LOCK_TIP_FROM` of its length down).
    pub fn lock(&self, side: Side, p: [f32; 2], tip: bool) -> f32 {
        let Some(l) = self.locks[crate::measure::si(side)] else { return 0.0 };
        let t = l.t(p[1]);
        let t = if tip { self::tip(t) } else { t };
        t.powf(SWAY_CURVE) * self.members(p)[crate::measure::si(side)]
    }
}

#[cfg(test)]
mod tests {
    use image::Rgba;

    use super::*;
    use crate::measure::Layers;
    use crate::profile::{LOCK_BLEND, SWAY_BANGS, SWAY_LOCK, SWAY_LOCK_TIP};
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

    fn measured() -> Measure {
        let set = full_set();
        let mut dropped = Vec::new();
        let layers = Layers::collect(&set, &mut dropped).unwrap();
        Measure::new(&layers).unwrap()
    }

    fn paint(rects: &[(u32, u32, u32, u32, u8)]) -> RgbaImage {
        RgbaImage::from_fn(W, H, |x, y| {
            let a = rects.iter().find(|r| (r.0..r.2).contains(&x) && (r.1..r.3).contains(&y)).map_or(0, |r| r.4);
            Rgba([70, 50, 40, a])
        })
    }

    #[test]
    fn the_band_widens_down_the_lock_so_its_sway_never_folds_beside_it() {
        // Regression: a fixed 0.35 hh band was too narrow for a lock's two
        // links swinging against the bangs. At every row the sway's slope
        // across the band (lock and bangs at full, opposite) stays under
        // LOCK_SHEAR (0.75; the old band reached about 2), so no cell beside
        // the lock narrows below a quarter of its width.
        let m = measured();
        let img = bangs_with_locks();
        let split = FrontSplit::new(&img, Bounds::new(90.0, 60.0, 310.0, 420.0), &m);
        let hh = m.hh;
        let dx = |p: [f32; 2]| {
            let lock = SWAY_LOCK * split.lock(Side::Left, p, false) + SWAY_LOCK_TIP * split.lock(Side::Left, p, true);
            (lock - SWAY_BANGS * split.bangs(p)) * hh
        };
        let mut steepest = 0.0f32;
        for y in (60..=420).step_by(4) {
            for x in 150..280 {
                let (a, b) = (dx([x as f32, y as f32]), dx([x as f32 + 1.0, y as f32]));
                steepest = steepest.max((b - a).abs());
            }
        }
        assert!(steepest <= 0.76, "the sway's slope reaches {steepest}");
        // Near the root the band stays narrow, so the bangs keep their sway.
        let root = split.locks[0].unwrap().root;
        assert_eq!(split.lock(Side::Left, [280.0 - LOCK_BLEND * hh - 1.0, root + 2.0], false), 0.0);
    }

    #[test]
    fn close_locks_share_the_hair_between_them() {
        // Regression: two locks' bands overlapping counted both sways
        // there. Locks 20 px apart either side of the axis.
        let m = measured();
        let img = paint(&[(120, 60, 280, 200, 255), (150, 60, 190, 420, 255), (210, 60, 250, 420, 255)]);
        let split = FrontSplit::new(&img, Bounds::new(120.0, 60.0, 280.0, 420.0), &m);
        assert!(split.locks.iter().all(Option::is_some), "{:?}", split.locks);
        for x in 185..215 {
            let p = [x as f32, 410.0];
            let shares = split.lock(Side::Left, p, false) + split.lock(Side::Right, p, false) + split.bangs(p);
            assert!(shares <= 1.0 + 1e-4, "x {x}: shares sum to {shares}");
        }
    }

    #[test]
    fn a_lock_centred_on_the_axis_is_kept_and_faint_bangs_still_taper() {
        // A deep run centred exactly on the axis (x 200) is a lock, not
        // dropped; bangs drawn translucent all over still sway from their
        // top to their tips, not as one block below the top row.
        let m = measured();
        assert_eq!(m.axis_x, 200.0);
        let img = paint(&[(100, 60, 160, 200, 100), (240, 60, 300, 200, 100), (185, 60, 215, 420, 255)]);
        let split = FrontSplit::new(&img, Bounds::new(100.0, 60.0, 300.0, 420.0), &m);
        assert!(split.locks[0].is_some_and(|l| l.x0 == 185.0 && l.x1 == 215.0), "{:?}", split.locks);
        assert_eq!(split.bangs_bottom, 200.0);
        assert!(split.bangs([120.0, 130.0]) < 0.6, "{}", split.bangs([120.0, 130.0]));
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
