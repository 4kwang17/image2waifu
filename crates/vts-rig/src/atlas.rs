//! Atlas pages (`docs/design/rig.md` 3.3): every part's sprite shelf-packed,
//! tallest first, into pages of at most `MAX_PAGE` pixels a side. Each
//! sprite's origin and padded size are multiples of `ATLAS_ALIGN` and every
//! sprite keeps at least `ATLAS_ALIGN` pixels of transparent gap to its
//! neighbours, so the renderer's mip levels (down to 1/8) never blend two
//! sprites (section 4).

use image::{RgbaImage, imageops};

use crate::geom::Bounds;
use crate::profile::{ATLAS_ALIGN, MAX_PAGE};
use crate::raster;

/// What a part samples: its pixels at canvas resolution and the canvas box
/// they span (a crop box, or the mouth interior's open box).
#[derive(Debug, Clone)]
pub(crate) struct Sprite {
    pub image: RgbaImage,
    pub canvas: Bounds,
}

/// Where a sprite's content sits: page and texel rect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Placement {
    pub page: u32,
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct Atlas {
    pub pages: Vec<RgbaImage>,
    /// One per sprite, in the order given.
    pub placed: Vec<Placement>,
    canvas: Vec<Bounds>,
}

fn align_up(v: u32) -> u32 {
    v.div_ceil(ATLAS_ALIGN) * ATLAS_ALIGN
}

/// The texel size a sprite of canvas size `w × h` gets at `scale`, shrunk
/// uniformly if it would not fit a page.
fn texel_size(w: u32, h: u32, scale: f32) -> (u32, u32) {
    let at = |v: u32, s: f32| ((v as f32 * s).round() as u32).max(1);
    let (tw, th) = (at(w, scale), at(h, scale));
    if tw <= MAX_PAGE && th <= MAX_PAGE {
        return (tw, th);
    }
    let fit = (MAX_PAGE as f32 / tw as f32).min(MAX_PAGE as f32 / th as f32);
    // The small bias keeps a side that should land exactly on the page from
    // rounding one texel short.
    let shrink = |v: u32| ((v as f32 * fit + 1e-3).floor() as u32).clamp(1, MAX_PAGE);
    (shrink(tw), shrink(th))
}

/// Packs `sprites` at texture `scale` (positions stay canvas pixels; only
/// the texel resolution changes).
pub(crate) fn pack(sprites: &[Sprite], scale: f32) -> Atlas {
    let sized: Vec<(u32, u32)> = sprites.iter().map(|s| texel_size(s.image.width(), s.image.height(), scale)).collect();
    // Tallest first; ties keep part order, so a re-rig is byte-stable.
    let mut order: Vec<usize> = (0..sprites.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(align_up(sized[i].1)));

    let mut placed = vec![Placement { page: 0, x: 0, y: 0, w: 0, h: 0 }; sprites.len()];
    let (mut page, mut x, mut y, mut shelf) = (0u32, 0u32, 0u32, 0u32);
    let mut extents: Vec<(u32, u32)> = vec![(0, 0)];
    for i in order {
        let (w, h) = sized[i];
        let (pw, ph) = (align_up(w), align_up(h));
        if x > 0 && x + pw > MAX_PAGE {
            // Next shelf.
            x = 0;
            y += shelf + ATLAS_ALIGN;
            shelf = 0;
        }
        if y > 0 && y + ph > MAX_PAGE {
            page += 1;
            extents.push((0, 0));
            (x, y, shelf) = (0, 0, 0);
        }
        placed[i] = Placement { page, x, y, w, h };
        let e = &mut extents[page as usize];
        *e = (e.0.max(x + pw), e.1.max(y + ph));
        shelf = shelf.max(ph);
        x += pw + ATLAS_ALIGN;
    }

    let mut pages: Vec<RgbaImage> = extents.iter().map(|&(w, h)| RgbaImage::new(w.max(1), h.max(1))).collect();
    for (s, p) in sprites.iter().zip(&placed) {
        let texels = raster::resize(&s.image, p.w, p.h);
        imageops::replace(&mut pages[p.page as usize], &texels, i64::from(p.x), i64::from(p.y));
    }
    Atlas { pages, placed, canvas: sprites.iter().map(|s| s.canvas).collect() }
}

impl Atlas {
    /// The UV of canvas point `p` on sprite `i`:
    /// `u = (sx + (px − cx0)·sw/cw) / W`, likewise `v`, clamped to `0..=1`.
    pub fn uv(&self, i: usize, p: [f32; 2]) -> [f32; 2] {
        let s = self.placed[i];
        let c = self.canvas[i];
        let page = &self.pages[s.page as usize];
        let (pw, ph) = (page.width() as f32, page.height() as f32);
        let u = (s.x as f32 + (p[0] - c.x0) * s.w as f32 / c.w().max(1e-6)) / pw;
        let v = (s.y as f32 + (p[1] - c.y0) * s.h as f32 / c.h().max(1e-6)) / ph;
        [u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    fn sprite(w: u32, h: u32) -> Sprite {
        Sprite {
            image: RgbaImage::from_pixel(w, h, Rgba([9, 9, 9, 255])),
            canvas: Bounds::new(0.0, 0.0, w as f32, h as f32),
        }
    }

    /// The padded rect a placement claims.
    fn claim(p: &Placement) -> (u32, u32, u32, u32) {
        (p.x, p.y, p.x + align_up(p.w), p.y + align_up(p.h))
    }

    #[test]
    fn sprites_are_aligned_and_gapped() {
        let sprites: Vec<Sprite> =
            [(30, 50), (101, 7), (64, 64), (1, 1), (500, 20), (13, 99)].iter().map(|&(w, h)| sprite(w, h)).collect();
        let atlas = pack(&sprites, 1.0);
        for (i, a) in atlas.placed.iter().enumerate() {
            assert_eq!((a.x % 8, a.y % 8), (0, 0));
            for b in &atlas.placed[i + 1..] {
                if a.page != b.page {
                    continue;
                }
                let (ax0, ay0, ax1, ay1) = claim(a);
                let (bx0, by0, bx1, by1) = claim(b);
                let apart = ax1 + 8 <= bx0 || bx1 + 8 <= ax0 || ay1 + 8 <= by0 || by1 + 8 <= ay0;
                assert!(apart, "{a:?} and {b:?} are closer than 8 px");
            }
        }
        // Content lands where it was placed, gaps stay clear.
        let p = atlas.placed[2];
        let page = &atlas.pages[p.page as usize];
        assert_eq!(page.get_pixel(p.x, p.y)[3], 255);
        assert_eq!(page.get_pixel(p.x + p.w + 4, p.y)[3], 0);
    }

    #[test]
    fn many_sprites_spill_onto_more_pages_and_big_ones_shrink() {
        let sprites: Vec<Sprite> = (0..5).map(|_| sprite(1500, 1500)).chain([sprite(5000, 100)]).collect();
        let atlas = pack(&sprites, 1.0);
        assert!(atlas.pages.len() >= 5);
        assert!(atlas.pages.iter().all(|p| p.width() <= MAX_PAGE && p.height() <= MAX_PAGE));
        // Pages are trimmed to what they use, still in whole 8 px blocks, so
        // the renderer's mip levels divide them evenly.
        for atlas in [&atlas, &pack(&[sprite(30, 50), sprite(101, 7), sprite(13, 99)], 0.7)] {
            for page in &atlas.pages {
                assert_eq!((page.width() % 8, page.height() % 8), (0, 0), "{:?}", page.dimensions());
            }
        }
        let big = atlas.placed[5];
        assert_eq!(big.w, 2048);
        assert_eq!(big.h, 40);
    }

    #[test]
    fn scale_changes_texels_but_not_uvs_of_the_corners() {
        let sprites = vec![sprite(100, 60)];
        let full = pack(&sprites, 1.0);
        let half = pack(&sprites, 0.5);
        assert_eq!((half.placed[0].w, half.placed[0].h), (50, 30));
        for atlas in [&full, &half] {
            assert_eq!(atlas.uv(0, [0.0, 0.0]), [0.0, 0.0]);
            let [u, v] = atlas.uv(0, [100.0, 60.0]);
            let page = &atlas.pages[0];
            assert!((u * page.width() as f32 - atlas.placed[0].w as f32).abs() < 1e-3);
            assert!((v * page.height() as f32 - atlas.placed[0].h as f32).abs() < 1e-3);
        }
    }
}
