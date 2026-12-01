//! CPU pixel work: premultiplying atlas pages, their mip chains, and undoing
//! the premultiplication on read-back.

/// Mip levels per atlas page, the base included. The rigger leaves 8 px of
/// transparent gap between sprites, so three halvings never blend two of
/// them (docs/design/rig.md 3.3); the sampler's `lod_max_clamp` matches.
pub(crate) const MIP_LEVELS: u32 = 4;

/// Converts straight-alpha RGBA8 to premultiplied, in place:
/// `c = round(c · a / 255)`.
pub(crate) fn premultiply(rgba: &mut [u8]) {
    for px in rgba.as_chunks_mut::<4>().0 {
        let a = u32::from(px[3]);
        for c in &mut px[..3] {
            *c = ((u32::from(*c) * a + 127) / 255) as u8;
        }
    }
}

/// Converts premultiplied RGBA8 to straight alpha, in place:
/// `c = round(c · 255 / a)`, at most 255. Alpha 0 becomes transparent black.
/// Only read-back uses it, and the web has none.
#[cfg_attr(target_arch = "wasm32", expect(dead_code, reason = "only the native offscreen path reads back"))]
pub(crate) fn unpremultiply(rgba: &mut [u8]) {
    for px in rgba.as_chunks_mut::<4>().0 {
        let a = u32::from(px[3]);
        if a == 0 {
            px.fill(0);
            continue;
        }
        for c in &mut px[..3] {
            *c = ((u32::from(*c) * 255 + a / 2) / a).min(255) as u8;
        }
    }
}

/// How many mip levels a `width × height` page gets: [`MIP_LEVELS`], or
/// fewer when the page reaches 1 px first.
pub(crate) fn mip_count(width: u32, height: u32) -> u32 {
    let full = u32::BITS - width.max(height).max(1).leading_zeros();
    full.min(MIP_LEVELS)
}

/// The next mip level of a premultiplied RGBA8 image: each side halves
/// (rounding down, at least 1 px) and each texel is the box average of the
/// 2 × 2 texels under it. When a side is odd, its last row or column is
/// averaged into the last output texel (a 3-texel span), so no texel is
/// dropped.
pub(crate) fn downsample(src: &[u8], width: u32, height: u32) -> (Vec<u8>, u32, u32) {
    debug_assert_eq!(src.len(), width as usize * height as usize * 4);
    let (w, h) = (width as usize, height as usize);
    let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
    // Source span [start, end) of output index `i` of `n` over `len` texels.
    let span = |i: usize, n: usize, len: usize| (2 * i).min(len - 1)..if i + 1 == n { len } else { 2 * i + 2 };
    let mut out = vec![0u8; nw * nh * 4];
    for oy in 0..nh {
        let ys = span(oy, nh, h);
        for ox in 0..nw {
            let xs = span(ox, nw, w);
            let mut sum = [0u32; 4];
            for y in ys.clone() {
                for x in xs.clone() {
                    let i = (y * w + x) * 4;
                    for (s, &v) in sum.iter_mut().zip(&src[i..i + 4]) {
                        *s += u32::from(v);
                    }
                }
            }
            let n = (ys.len() * xs.len()) as u32;
            let o = (oy * nw + ox) * 4;
            for (d, s) in out[o..o + 4].iter_mut().zip(sum) {
                *d = ((s + n / 2) / n) as u8;
            }
        }
    }
    (out, nw as u32, nh as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn premultiplies_and_back() {
        let mut px = vec![255, 128, 0, 128, 10, 20, 30, 0, 200, 100, 50, 255];
        premultiply(&mut px);
        assert_eq!(px, vec![128, 64, 0, 128, 0, 0, 0, 0, 200, 100, 50, 255]);
        unpremultiply(&mut px);
        assert_eq!(px, vec![255, 128, 0, 128, 0, 0, 0, 0, 200, 100, 50, 255]);
        // Colour above alpha (not a valid premultiplied texel) saturates.
        let mut bad = vec![200, 0, 0, 100];
        unpremultiply(&mut bad);
        assert_eq!(bad, vec![255, 0, 0, 100]);
    }

    #[test]
    fn counts_mip_levels() {
        assert_eq!(mip_count(1, 1), 1);
        assert_eq!(mip_count(2, 1), 2);
        assert_eq!(mip_count(5, 3), 3);
        assert_eq!(mip_count(8, 8), 4);
        assert_eq!(mip_count(2048, 16), 4);
    }

    fn grey(w: usize, h: usize, f: impl Fn(usize, usize) -> u8) -> Vec<u8> {
        let f = &f;
        (0..h).flat_map(|y| (0..w).flat_map(move |x| [f(x, y), 0, 0, 255])).collect()
    }

    #[test]
    fn box_filters_even_sides() {
        let src = grey(4, 2, |x, _| [0, 100, 200, 255][x]);
        let (out, w, h) = downsample(&src, 4, 2);
        assert_eq!((w, h), (2, 1));
        assert_eq!(out, vec![50, 0, 0, 255, 228, 0, 0, 255]);
    }

    #[test]
    fn averages_an_odd_last_row_and_column_in() {
        // 3 × 3: the single output texel averages all nine.
        let src = grey(3, 3, |x, y| (x * 10 + y * 30) as u8);
        let (out, w, h) = downsample(&src, 3, 3);
        assert_eq!((w, h), (1, 1));
        assert_eq!(out, vec![40, 0, 0, 255]);
        // 5 × 1: columns 0..2 and 2..5; height stays 1.
        let src = grey(5, 1, |x, _| [0, 10, 20, 30, 40][x]);
        let (out, w, h) = downsample(&src, 5, 1);
        assert_eq!((w, h), (2, 1));
        assert_eq!(out, vec![5, 0, 0, 255, 30, 0, 0, 255]);
    }

    #[test]
    fn transparent_texels_stay_out_of_the_average() {
        // Premultiplied: a transparent texel is all zero, so the average of
        // one opaque red and three transparent texels is a quarter-alpha red,
        // not a darkened one.
        let src = [255, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let (out, _, _) = downsample(&src, 2, 2);
        assert_eq!(out, vec![64, 0, 0, 64]);
    }
}
