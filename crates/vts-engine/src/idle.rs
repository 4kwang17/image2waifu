//! Idle motion: the life a puppet shows when nothing else moves it.
//!
//! The behaviour and its tuning are ported from Iki's
//! `packages/engine/src/idle-motion.ts` (MIT, see
//! `third_party/licenses/iki-LICENSE.txt`): blinks at random intervals with
//! occasional doubles, an asymmetric breath, gaze saccades on stiff springs
//! with the head following on soft ones, seeded value-noise head drift and an
//! ambient sway for hair physics. Time comes from a caller-supplied `dt` and
//! randomness from a seeded generator, so a run is reproducible.

use vts_model::param;

use crate::ParamStore;
use crate::physics::MAX_DT;

// Blink: close fast, hold, open slower; 1.5–6 s apart, some in pairs.
const BLINK_INTERVAL: (f64, f64) = (1.5, 6.0);
const BLINK_CLOSE: f64 = 0.060;
const BLINK_HOLD: f64 = 0.020;
const BLINK_OPEN: f64 = 0.100;
const BLINK_DURATION: f64 = BLINK_CLOSE + BLINK_HOLD + BLINK_OPEN;
const DOUBLE_BLINK_P: f32 = 0.18;
const DOUBLE_BLINK_GAP: f64 = 0.070;
/// How far the brows dip (BrowY units) with the lids shut.
const BROW_BLINK_DIP: f32 = 0.06;

// Breath: rise over the first 40 % of a cycle, fall by 88 %, rest; each cycle
// draws its own length.
const BREATH_IN_END: f64 = 0.4;
const BREATH_OUT_END: f64 = 0.88;
const BREATH_PERIOD: (f64, f64) = (3.2, 4.6);
/// Degrees the head lifts at full breath.
const BREATH_PITCH_DEG: f32 = 1.0;

// Gaze: hold a point, then jump; 40 % of jumps come back to the viewer.
const GAZE_RETARGET: (f64, f64) = (0.8, 3.3);
const GAZE_EYE_CONTACT_P: f32 = 0.4;
const GAZE_X_MAX: f32 = 0.8;
const GAZE_Y_MAX: f32 = 0.5;
const EYE_SPRING: (f32, f32) = (16.0, 0.9);
/// Head degrees per unit of gaze target: the head follows where the eyes go.
const HEAD_FOLLOW_DEG: (f32, f32) = (10.0, 10.0);

// Head drift: each axis a soft spring chasing two-octave value noise.
const HEAD_NOISE_AMP_DEG: [f32; 3] = [6.0, 4.0, 4.0];
const HEAD_NOISE_RATE_HZ: [f64; 3] = [0.18, 0.15, 0.12];
const HEAD_SPRING: (f32, f32) = (7.4, 0.72);
/// The noise fades in over this long so the head does not lurch on load.
const HEAD_NOISE_EASE_IN: f64 = 4.0;
/// Longest spring integration slice, seconds.
const SPRING_SUBSTEP: f32 = 0.008;

// Ambient sway: two slow near-coprime sines summing to ±1.
const AMBIENT: [(f32, f64); 2] = [(0.6, 2.9), (0.4, 4.3)];

/// Which idle channels run. All on by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IdleChannels {
    pub blink: bool,
    pub breath: bool,
    pub gaze: bool,
    /// Head drift and the head's follow of the gaze and breath.
    pub head: bool,
    pub ambient: bool,
}

impl Default for IdleChannels {
    fn default() -> Self {
        Self { blink: true, breath: true, gaze: true, head: true, ambient: true }
    }
}

/// The standard parameters idle motion drives, resolved for one model.
#[derive(Debug, Clone, Copy)]
struct Targets {
    eye_open: [Option<usize>; 2],
    brow_y: [Option<usize>; 2],
    breath: Option<usize>,
    eye_ball: [Option<usize>; 2],
    angle: [Option<usize>; 3],
    ambient: Option<usize>,
}

/// The idle driver. [`Idle::update`] advances it by `dt`; [`Idle::apply`]
/// composes its current values onto a parameter store:
///
/// - `EyeLOpen/EyeROpen` are multiplied by the blink (1 open, 0 shut), so a
///   host's half-closed eyes still blink;
/// - `BrowLY/BrowRY` dip a little with the blink (added);
/// - `EyeBallX/Y` and `AngleX/Y/Z` get the gaze and head motion added, so a
///   host can aim the head and the idle keeps it alive;
/// - `Breath` and `AmbientSway` are replaced.
///
/// Parameters the model lacks are skipped. Same seed and same `dt` sequence,
/// same motion.
#[derive(Debug, Clone)]
pub struct Idle {
    targets: Targets,
    channels: IdleChannels,
    rng: Rng,
    clock: f64,

    next_blink: f64,
    blink_start: Option<f64>,
    blink_is_second: bool,

    gaze_target: [f32; 2],
    next_gaze: f64,
    host_gaze: Option<[f32; 2]>,
    eye: [Spring; 2],

    breath_start: f64,
    breath_period: f64,

    head_seeds: [u32; 3],
    head: [Spring; 3],

    // Values as of the last update.
    blink: f32,
    breath: f32,
}

impl Idle {
    /// An idle driver for the model behind `params`, seeded with `seed`.
    pub fn new(params: &ParamStore, seed: u64) -> Self {
        let find = |id: &str| params.index(id);
        let targets = Targets {
            eye_open: [find(param::EYE_L_OPEN), find(param::EYE_R_OPEN)],
            brow_y: [find(param::BROW_L_Y), find(param::BROW_R_Y)],
            breath: find(param::BREATH),
            eye_ball: [find(param::EYE_BALL_X), find(param::EYE_BALL_Y)],
            angle: [find(param::ANGLE_X), find(param::ANGLE_Y), find(param::ANGLE_Z)],
            ambient: find(param::AMBIENT_SWAY),
        };
        let mut rng = Rng::new(seed);
        let next_blink = rng.range(BLINK_INTERVAL);
        let next_gaze = rng.range(GAZE_RETARGET);
        let head_seeds = [rng.next_u32(), rng.next_u32(), rng.next_u32()];
        let breath_period = rng.range(BREATH_PERIOD);
        let eye = Spring::new(EYE_SPRING);
        let head = Spring::new(HEAD_SPRING);
        Self {
            targets,
            channels: IdleChannels::default(),
            rng,
            clock: 0.0,
            next_blink,
            blink_start: None,
            blink_is_second: false,
            gaze_target: [0.0, 0.0],
            next_gaze,
            host_gaze: None,
            eye: [eye; 2],
            breath_start: 0.0,
            breath_period,
            head_seeds,
            head: [head; 3],
            blink: 1.0,
            breath: 0.0,
        }
    }

    pub fn channels(&self) -> IdleChannels {
        self.channels
    }

    pub fn set_channels(&mut self, channels: IdleChannels) {
        self.channels = channels;
    }

    /// Holds the gaze on a point in `EyeBallX/Y` units (+ is the viewer's
    /// right and up), each clamped to `-1..=1`, until cleared with `None`.
    /// The eyes and the head follow it as they follow a scheduled jump; the
    /// schedule keeps running underneath, so the random sequence does not
    /// depend on host calls. A non-finite point is ignored.
    pub fn set_gaze_target(&mut self, target: Option<[f32; 2]>) {
        match target {
            Some([x, y]) if x.is_finite() && y.is_finite() => {
                self.host_gaze = Some([x.clamp(-1.0, 1.0), y.clamp(-1.0, 1.0)]);
            }
            Some(_) => {}
            None => self.host_gaze = None,
        }
    }

    /// Seconds of idle time so far.
    pub fn time(&self) -> f64 {
        self.clock
    }

    /// Advances the idle clock by `dt` seconds, clamped to `0..=MAX_DT` so
    /// a long pause cannot snap a blink shut or teleport the gaze. A
    /// non-finite `dt` is ignored.
    pub fn update(&mut self, dt: f32) {
        if !dt.is_finite() {
            return;
        }
        let dt = dt.clamp(0.0, MAX_DT);
        self.clock += f64::from(dt);
        self.blink = self.advance_blink();
        self.breath = self.advance_breath();
        self.advance_gaze(dt);
        self.advance_head(dt);
    }

    /// Composes the current idle values onto `params` (see [`Idle`]).
    pub fn apply(&self, params: &mut ParamStore) {
        let t = self.targets;
        let c = self.channels;
        let add = |params: &mut ParamStore, i: Option<usize>, v: f32| {
            if let Some(i) = i {
                params.set(i, params.get(i) + v);
            }
        };
        if c.blink {
            for i in t.eye_open.into_iter().flatten() {
                params.set(i, params.get(i) * self.blink);
            }
            for i in t.brow_y {
                add(params, i, BROW_BLINK_DIP * (self.blink - 1.0));
            }
        }
        if c.breath
            && let Some(i) = t.breath
        {
            params.set(i, self.breath);
        }
        if c.gaze {
            add(params, t.eye_ball[0], self.eye[0].value);
            add(params, t.eye_ball[1], self.eye[1].value);
        }
        if c.head {
            for (i, spring) in t.angle.into_iter().zip(&self.head) {
                add(params, i, spring.value);
            }
        }
        if c.ambient
            && let Some(i) = t.ambient
        {
            params.set(i, self.ambient());
        }
    }

    /// The eye-open factor, advancing the blink schedule.
    fn advance_blink(&mut self) -> f32 {
        let now = self.clock;
        if let Some(start) = self.blink_start {
            let phase = (now - start) / BLINK_DURATION;
            if phase < 1.0 {
                return blink_envelope(phase);
            }
            // Finished: the second of a pair after a short beat, else after
            // the usual interval. Only a first blink draws the coin.
            self.blink_start = None;
            self.blink_is_second = !self.blink_is_second && self.rng.next_f32() < DOUBLE_BLINK_P;
            self.next_blink =
                now + if self.blink_is_second { DOUBLE_BLINK_GAP } else { self.rng.range(BLINK_INTERVAL) };
            return 1.0;
        }
        if now >= self.next_blink {
            self.blink_start = Some(now);
        }
        1.0
    }

    fn advance_breath(&mut self) -> f32 {
        if self.clock - self.breath_start >= self.breath_period {
            self.breath_start += self.breath_period;
            self.breath_period = self.rng.range(BREATH_PERIOD);
        }
        breath_envelope((self.clock - self.breath_start) / self.breath_period)
    }

    fn advance_gaze(&mut self, dt: f32) {
        if self.clock >= self.next_gaze {
            self.gaze_target = if self.rng.next_f32() < GAZE_EYE_CONTACT_P {
                [0.0, 0.0]
            } else {
                let x = lerp(-GAZE_X_MAX, GAZE_X_MAX, self.rng.next_f32());
                let y = lerp(-GAZE_Y_MAX, GAZE_Y_MAX, self.rng.next_f32());
                [x, y]
            };
            self.next_gaze = self.clock + self.rng.range(GAZE_RETARGET);
        }
        let target = self.host_gaze.unwrap_or(self.gaze_target);
        self.eye[0].step(target[0], dt);
        self.eye[1].step(target[1], dt);
    }

    fn advance_head(&mut self, dt: f32) {
        let seconds = self.clock;
        let ease = smoothstep((seconds / HEAD_NOISE_EASE_IN) as f32);
        let gaze = self.host_gaze.unwrap_or(self.gaze_target);
        for axis in 0..3 {
            let noise = fbm(self.head_seeds[axis], seconds * HEAD_NOISE_RATE_HZ[axis]);
            let mut target = ease * HEAD_NOISE_AMP_DEG[axis] * noise;
            match axis {
                0 => target += HEAD_FOLLOW_DEG.0 * gaze[0],
                1 => target += HEAD_FOLLOW_DEG.1 * gaze[1] + BREATH_PITCH_DEG * self.breath,
                _ => {}
            }
            self.head[axis].step(target, dt);
        }
    }

    fn ambient(&self) -> f32 {
        AMBIENT.iter().map(|&(amp, period)| amp * (std::f64::consts::TAU * self.clock / period).sin() as f32).sum()
    }
}

/// Eye-open value over one blink, `phase` in `0..=1`: 1 at both ends and 0
/// across the hold; a smoothstep close and a quadratic ease-out open.
pub(crate) fn blink_envelope(phase: f64) -> f32 {
    let t = phase * BLINK_DURATION;
    if t <= 0.0 {
        1.0
    } else if t < BLINK_CLOSE {
        1.0 - smoothstep((t / BLINK_CLOSE) as f32)
    } else if t <= BLINK_CLOSE + BLINK_HOLD {
        0.0
    } else if t < BLINK_DURATION {
        let u = ((t - BLINK_CLOSE - BLINK_HOLD) / BLINK_OPEN) as f32;
        1.0 - (1.0 - u) * (1.0 - u)
    } else {
        1.0
    }
}

/// Breath over one cycle, `phase` in `0..1`: smoothstep up, smoothstep down,
/// then empty.
pub(crate) fn breath_envelope(phase: f64) -> f32 {
    if phase < BREATH_IN_END {
        smoothstep((phase / BREATH_IN_END) as f32)
    } else {
        1.0 - smoothstep(((phase - BREATH_IN_END) / (BREATH_OUT_END - BREATH_IN_END)) as f32)
    }
}

/// A damped spring chasing a moving target.
#[derive(Debug, Clone, Copy)]
struct Spring {
    omega: f32,
    zeta: f32,
    value: f32,
    velocity: f32,
}

impl Spring {
    fn new((omega, zeta): (f32, f32)) -> Self {
        Self { omega, zeta, value: 0.0, velocity: 0.0 }
    }

    /// Semi-implicit Euler in slices of at most `SPRING_SUBSTEP`.
    fn step(&mut self, target: f32, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        let slices = (dt / SPRING_SUBSTEP).ceil().max(1.0);
        let h = dt / slices;
        for _ in 0..slices as u32 {
            let accel = self.omega * self.omega * (target - self.value) - 2.0 * self.zeta * self.omega * self.velocity;
            self.velocity += accel * h;
            self.value += self.velocity * h;
        }
    }
}

/// SplitMix64: small, fast, seedable and identical on every platform.
#[derive(Debug, Clone)]
pub(crate) struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Uniform in `0..1`.
    pub fn next_f32(&mut self) -> f32 {
        // 24 random mantissa bits.
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Uniform in `lo..hi`.
    fn range(&mut self, (lo, hi): (f64, f64)) -> f64 {
        lo + (hi - lo) * f64::from(self.next_f32())
    }
}

/// A lattice value in `-1..1` for integer `i`: an integer hash of seed and index.
fn lattice_value(seed: u32, i: i64) -> f32 {
    let mut h = (i as u32).wrapping_mul(0x27d4_eb2d) ^ seed;
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    (f64::from(h) / f64::from(0x8000_0000u32) - 1.0) as f32
}

/// 1D value noise in `-1..1`, eased with smoothstep so its slope is zero at
/// every lattice point.
fn value_noise(seed: u32, x: f64) -> f32 {
    let i = x.floor();
    let t = smoothstep((x - i) as f32);
    let i = i as i64;
    lerp(lattice_value(seed, i), lattice_value(seed, i + 1), t)
}

/// Two octaves of value noise, normalized to stay within ±1.
fn fbm(seed: u32, x: f64) -> f32 {
    (value_noise(seed, x) + 0.5 * value_noise(seed ^ 0x5bd1_e995, 2.0 * x)) / 1.5
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn smoothstep(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_model::standard_params;

    /// Runs `seconds` of idle at `dt` and returns every frame's composed values.
    fn trace(seed: u64, seconds: f32, dt: f32) -> Vec<Vec<f32>> {
        let base = standard_params();
        let mut idle = Idle::new(&base, seed);
        let mut out = Vec::new();
        let mut t = 0.0;
        while t < seconds {
            idle.update(dt);
            let mut params = base.clone();
            idle.apply(&mut params);
            out.push(params.values().to_vec());
            t += dt;
        }
        out
    }

    #[test]
    fn the_same_seed_and_dt_sequence_repeat_exactly() {
        assert_eq!(trace(7, 20.0, 1.0 / 60.0), trace(7, 20.0, 1.0 / 60.0));
        assert_ne!(trace(7, 20.0, 1.0 / 60.0), trace(8, 20.0, 1.0 / 60.0));
    }

    #[test]
    fn blinks_breathes_and_moves_within_range() {
        let base = standard_params();
        let eye = base.index(param::EYE_L_OPEN).unwrap();
        let breath = base.index(param::BREATH).unwrap();
        let angle_x = base.index(param::ANGLE_X).unwrap();
        let gaze_x = base.index(param::EYE_BALL_X).unwrap();
        let frames = trace(42, 30.0, 1.0 / 60.0);
        let min_eye = frames.iter().map(|f| f[eye]).fold(1.0, f32::min);
        let max_breath = frames.iter().map(|f| f[breath]).fold(0.0, f32::max);
        assert!(min_eye < 0.05, "never blinked: {min_eye}");
        assert!(max_breath > 0.95, "never breathed in: {max_breath}");
        let blinks = frames.windows(2).filter(|w| w[0][eye] >= 0.5 && w[1][eye] < 0.5).count();
        assert!((4..=20).contains(&blinks), "{blinks} blinks in 30 s");
        for f in &frames {
            assert!(f[angle_x].abs() < 20.0 && f[gaze_x].abs() <= 1.0);
            assert!(f.iter().all(|v| v.is_finite()));
        }
        assert!(frames.iter().any(|f| f[angle_x].abs() > 1.0), "head never moved");
        assert!(frames.iter().any(|f| f[gaze_x].abs() > 0.2), "eyes never moved");
    }

    #[test]
    fn composes_onto_host_values() {
        let mut base = standard_params();
        base.set_id(param::ANGLE_X, 12.0);
        base.set_id(param::EYE_L_OPEN, 0.5);
        let mut idle = Idle::new(&base, 1);
        idle.set_channels(IdleChannels { head: false, ..IdleChannels::default() });
        let mut frames = Vec::new();
        for _ in 0..(60 * 12) {
            idle.update(1.0 / 60.0);
            let mut p = base.clone();
            idle.apply(&mut p);
            frames.push((p.get_id(param::ANGLE_X).unwrap(), p.get_id(param::EYE_L_OPEN).unwrap()));
        }
        // Head channel off: the host's angle stands. Eyes: half open, blinking to 0.
        assert!(frames.iter().all(|&(a, _)| a == 12.0));
        assert!(frames.iter().all(|&(_, e)| e <= 0.5));
        assert!(frames.iter().any(|&(_, e)| e < 0.05));
    }

    #[test]
    fn a_host_gaze_target_is_followed_and_clamped() {
        let base = standard_params();
        let mut idle = Idle::new(&base, 3);
        idle.set_gaze_target(Some([5.0, -0.5]));
        idle.set_gaze_target(Some([f32::NAN, 0.0]));
        for _ in 0..120 {
            idle.update(1.0 / 60.0);
        }
        let mut p = base.clone();
        idle.apply(&mut p);
        assert!((p.get_id(param::EYE_BALL_X).unwrap() - 1.0).abs() < 0.02);
        assert!((p.get_id(param::EYE_BALL_Y).unwrap() + 0.5).abs() < 0.02);
        idle.set_gaze_target(None);
        assert!(idle.host_gaze.is_none());
    }

    #[test]
    fn long_or_bad_dt_cannot_jump_the_clock() {
        let base = standard_params();
        let mut idle = Idle::new(&base, 9);
        idle.update(1000.0);
        idle.update(f32::NAN);
        idle.update(-5.0);
        assert!((idle.time() - f64::from(MAX_DT)).abs() < 1e-9);
    }

    #[test]
    fn envelopes_have_their_shape() {
        assert_eq!(blink_envelope(0.0), 1.0);
        assert_eq!(blink_envelope(1.0), 1.0);
        assert_eq!(blink_envelope((BLINK_CLOSE + 0.01) / BLINK_DURATION), 0.0);
        assert!(blink_envelope(0.9) > 0.5);
        assert_eq!(breath_envelope(0.0), 0.0);
        assert_eq!(breath_envelope(BREATH_IN_END), 1.0);
        assert_eq!(breath_envelope(0.95), 0.0);
    }

    #[test]
    fn noise_and_rng_are_bounded() {
        let mut rng = Rng::new(0);
        for _ in 0..10_000 {
            let f = rng.next_f32();
            assert!((0.0..1.0).contains(&f));
        }
        for i in 0..2000 {
            let n = fbm(123, f64::from(i) * 0.037);
            assert!((-1.0..=1.0).contains(&n), "{n}");
        }
    }
}
