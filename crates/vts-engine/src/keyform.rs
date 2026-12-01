//! Keyform interpolation: where a parameter value falls between an axis's
//! stops, and the weights of the keys around it.
//!
//! The clamp-then-lerp bracket and the row-major bilinear blend are ported
//! from Iki's `packages/engine/src/warp.ts` (`accumulateKeyformOffsets`,
//! `accumulate2DKeyformOffsets`); MIT, see `third_party/licenses/iki-LICENSE.txt`.

use vts_model::MAX_AXES;

/// The most keys one interpolation blends: two per axis.
const MAX_CORNERS: usize = 1 << MAX_AXES;

/// The keys a keyform grid blends at one parameter point, with their weights.
/// Weights are non-negative and sum to 1; zero-weight keys are left out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Weights {
    items: [(usize, f32); MAX_CORNERS],
    len: usize,
}

impl Weights {
    pub fn iter(&self) -> impl Iterator<Item = (usize, f32)> + '_ {
        self.items[..self.len].iter().copied()
    }
}

/// Where `value` falls on `stops` (strictly ascending, at least two): the
/// lower stop's index `i` and the fraction `t` toward stop `i + 1`. Values
/// outside the stops clamp to the end keys: no extrapolation.
pub(crate) fn bracket(stops: &[f32], value: f32) -> (usize, f32) {
    let last = stops.len() - 1;
    if value <= stops[0] {
        return (0, 0.0);
    }
    if value >= stops[last] {
        return (last - 1, 1.0);
    }
    // Stops are few; a linear scan beats a binary search here.
    let i = stops[1..last].iter().take_while(|&&s| s <= value).count();
    // In f64 so no span of valid stops can overflow into a NaN fraction.
    let t = (f64::from(value) - f64::from(stops[i])) / (f64::from(stops[i + 1]) - f64::from(stops[i]));
    (i, t as f32)
}

/// Multilinear weights over a keyform grid whose axes have `stops` and are
/// at `values`; the first axis varies fastest in the key index.
pub(crate) fn weights<'a>(axes: impl Iterator<Item = (&'a [f32], f32)>) -> Weights {
    let mut lower = [0usize; MAX_AXES];
    let mut frac = [0f32; MAX_AXES];
    let mut stride = [0usize; MAX_AXES];
    let mut n = 0;
    let mut step = 1;
    for (stops, value) in axes.take(MAX_AXES) {
        let (i, t) = bracket(stops, value);
        lower[n] = i;
        frac[n] = t;
        stride[n] = step;
        step *= stops.len();
        n += 1;
    }
    let mut out = Weights { items: [(0, 0.0); MAX_CORNERS], len: 0 };
    for corner in 0..(1usize << n) {
        let mut key = 0;
        let mut w = 1.0;
        for a in 0..n {
            let upper = corner >> a & 1 == 1;
            key += (lower[a] + usize::from(upper)) * stride[a];
            w *= if upper { frac[a] } else { 1.0 - frac[a] };
        }
        if w > 0.0 {
            out.items[out.len] = (key, w);
            out.len += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect(w: Weights) -> Vec<(usize, f32)> {
        w.iter().collect()
    }

    #[test]
    fn bracket_clamps_and_interpolates() {
        let stops = [-30.0, 0.0, 30.0];
        assert_eq!(bracket(&stops, -99.0), (0, 0.0));
        assert_eq!(bracket(&stops, -30.0), (0, 0.0));
        assert_eq!(bracket(&stops, -15.0), (0, 0.5));
        assert_eq!(bracket(&stops, 0.0), (1, 0.0));
        assert_eq!(bracket(&stops, 7.5), (1, 0.25));
        assert_eq!(bracket(&stops, 30.0), (1, 1.0));
        assert_eq!(bracket(&stops, 99.0), (1, 1.0));
        assert_eq!(bracket(&[0.0, 1.0], 0.25), (0, 0.25));
    }

    #[test]
    fn one_axis_blends_the_two_keys_around_the_value() {
        let stops = [0.0, 0.5, 1.0];
        assert_eq!(collect(weights([(&stops[..], 0.75)].into_iter())), vec![(1, 0.5), (2, 0.5)]);
        assert_eq!(collect(weights([(&stops[..], 0.5)].into_iter())), vec![(1, 1.0)]);
        assert_eq!(collect(weights([(&stops[..], -1.0)].into_iter())), vec![(0, 1.0)]);
        assert_eq!(collect(weights([(&stops[..], 2.0)].into_iter())), vec![(2, 1.0)]);
    }

    #[test]
    fn two_axes_blend_bilinearly_with_the_first_axis_fastest() {
        let x = [-30.0, 0.0, 30.0];
        let y = [-30.0, 0.0, 30.0];
        // (15, -15): halfway between x stops 1 and 2, halfway between y stops 0 and 1.
        let w = collect(weights([(&x[..], 15.0), (&y[..], -15.0)].into_iter()));
        assert_eq!(w, vec![(1, 0.25), (2, 0.25), (4, 0.25), (5, 0.25)]);
        // A stop on both axes is exactly one key: x stop 2, y stop 2 → 2 + 3 * 2.
        assert_eq!(collect(weights([(&x[..], 30.0), (&y[..], 30.0)].into_iter())), vec![(8, 1.0)]);
        // Uneven grids: 2 x stops, 3 y stops.
        let w = collect(weights([(&[0.0, 1.0][..], 0.25), (&y[..], 30.0)].into_iter()));
        assert_eq!(w, vec![(4, 0.75), (5, 0.25)]);
    }

    #[test]
    fn weights_sum_to_one() {
        let x = [-1.0, -0.2, 0.7, 1.0];
        let y = [0.0, 1.0];
        for (vx, vy) in [(-0.9, 0.1), (0.0, 0.5), (0.8, 0.99), (0.33, 0.0)] {
            let sum: f32 = weights([(&x[..], vx), (&y[..], vy)].into_iter()).iter().map(|(_, w)| w).sum();
            assert!((sum - 1.0).abs() < 1e-6, "{sum}");
        }
    }
}
