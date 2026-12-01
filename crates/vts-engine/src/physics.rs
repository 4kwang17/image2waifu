//! Spring secondary motion, stepped on a fixed sub-step by a caller-supplied dt.
//!
//! Ported from Iki's `packages/engine/src/physics-motion.ts` and
//! `frame-clock.ts` (MIT, see `third_party/licenses/iki-LICENSE.txt`): the
//! follow/lag input model, the semi-implicit Euler sub-step, the seeded first
//! frame and the extrapolation by the accumulator's remainder. The host-time
//! clock is replaced by an explicit `dt`.

use vts_model::InputMode;

use crate::{ParamStore, Rig};

/// The integration sub-step, seconds.
pub const FIXED_DT: f32 = 1.0 / 60.0;

/// The longest frame one step accounts for, seconds; a longer gap (a
/// backgrounded tab, a debugger pause) is treated as this long.
pub const MAX_DT: f32 = 0.1;

/// The most sub-steps one frame runs.
pub const MAX_SUBSTEPS: u32 = 6;

#[derive(Debug, Clone)]
struct Spring {
    inputs: Vec<(usize, f32, bool)>,
    output: usize,
    scale: f32,
    /// `stiffness / mass` and `damping / mass`, formed once so extreme but
    /// valid constants cannot overflow mid-step.
    omega2: f32,
    gamma: f32,
}

#[derive(Debug, Clone, Copy, Default)]
struct State {
    /// Spring position and velocity, in normalized input units.
    x: f32,
    v: f32,
    /// The lag inputs' share of the target, as last read.
    lag: f32,
}

/// The physics state of one puppet: one spring per rig of the model.
///
/// Each [`Physics::step`] reads the rigs' input parameters, advances the
/// springs by `dt` in fixed sub-steps and writes their outputs. No wall
/// clock, no threads: the same inputs and dt sequence give the same motion.
#[derive(Debug, Clone)]
pub struct Physics {
    springs: Vec<Spring>,
    state: Vec<State>,
    accumulator: f32,
    seeded: bool,
}

impl Physics {
    pub fn new(rig: &Rig) -> Self {
        let params = rig.params();
        // Validation guarantees every reference resolves.
        let index = |id: &str| params.index(id).expect("validated parameter id");
        let springs: Vec<Spring> = rig
            .model()
            .physics
            .iter()
            .map(|r| Spring {
                inputs: r.inputs.iter().map(|i| (index(&i.param), i.weight, i.mode == InputMode::Lag)).collect(),
                output: index(&r.output.param),
                scale: r.output.scale,
                omega2: r.stiffness / r.mass,
                gamma: r.damping / r.mass,
            })
            .collect();
        let state = vec![State::default(); springs.len()];
        Self { springs, state, accumulator: 0.0, seeded: false }
    }

    /// The parameters physics writes.
    pub fn outputs(&self) -> impl Iterator<Item = usize> + '_ {
        self.springs.iter().map(|s| s.output)
    }

    /// Forgets all motion; the next step starts at rest on its inputs.
    pub fn reset(&mut self) {
        self.seeded = false;
        self.accumulator = 0.0;
    }

    /// Advances every spring by `dt` seconds and writes the outputs into
    /// `params`. Rigs step in model order, so a rig may read an earlier
    /// rig's output of the same frame.
    ///
    /// The first step after creation or [`Physics::reset`] places each spring
    /// at rest on its current target, so a model loaded mid-motion does not
    /// kick. `dt` is clamped to `0..=MAX_DT`; a non-finite `dt` re-emits the
    /// last outputs.
    pub fn step(&mut self, params: &mut ParamStore, dt: f32) {
        if !self.seeded {
            self.seeded = true;
            for (spring, st) in self.springs.iter().zip(&mut self.state) {
                let (target, lag) = target(spring, params);
                *st = State { x: target, v: 0.0, lag };
                emit(spring, st, 0.0, params);
            }
            return;
        }
        if !dt.is_finite() {
            for (spring, st) in self.springs.iter().zip(&self.state) {
                emit(spring, st, self.accumulator, params);
            }
            return;
        }
        self.accumulator += dt.clamp(0.0, MAX_DT);
        let mut steps = 0;
        while self.accumulator >= FIXED_DT && steps < MAX_SUBSTEPS {
            self.accumulator -= FIXED_DT;
            steps += 1;
        }
        self.accumulator = self.accumulator.min(FIXED_DT);

        for (spring, st) in self.springs.iter().zip(&mut self.state) {
            let (target, lag) = target(spring, params);
            for _ in 0..steps {
                let accel = spring.omega2 * (target - st.x) - spring.gamma * st.v;
                st.v += accel * FIXED_DT;
                st.x += st.v * FIXED_DT;
            }
            if !(st.x.is_finite() && st.v.is_finite()) {
                *st = State { x: if target.is_finite() { target } else { 0.0 }, v: 0.0, lag };
            }
            st.lag = lag;
            emit(spring, st, self.accumulator, params);
        }
    }
}

/// The spring target `T = Σ wᵢ·nᵢ` and the lag inputs' share of it.
fn target(spring: &Spring, params: &ParamStore) -> (f32, f32) {
    let mut target = 0.0;
    let mut lag = 0.0;
    for &(param, weight, is_lag) in &spring.inputs {
        let share = params.signed(param) * weight;
        target += share;
        if is_lag {
            lag += share;
        }
    }
    (target, lag)
}

/// Writes `default + scale·(x − L)`, with `x` carried forward by the time
/// since its last sub-step so the output follows the frame's time.
fn emit(spring: &Spring, st: &State, remainder: f32, params: &mut ParamStore) {
    let x = st.x + st.v * remainder;
    let rest = params.info(spring.output).default;
    let value = rest + spring.scale * (x - st.lag);
    params.set(spring.output, if value.is_finite() { value } else { rest });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_model::{hair_model, param_index};
    use vts_model::param;

    fn run(physics: &mut Physics, params: &mut ParamStore, seconds: f32, dt: f32) {
        let mut t = 0.0;
        while t < seconds {
            physics.step(params, dt);
            t += dt;
        }
    }

    #[test]
    fn first_step_seeds_at_rest_without_a_kick() {
        let rig = hair_model(InputMode::Follow);
        let mut params = rig.params();
        params.set_id(param::ANGLE_X, 30.0);
        let mut physics = Physics::new(&rig);
        physics.step(&mut params, 1.0 / 60.0);
        // A follow input already displaced: the output starts there, settled.
        let out = param_index(&rig, param::HAIR_FRONT);
        let first = params.get(out);
        assert!((first - 0.5).abs() < 1e-6, "{first}");
        run(&mut physics, &mut params, 1.0, 1.0 / 60.0);
        assert!((params.get(out) - first).abs() < 1e-4);
    }

    #[test]
    fn follow_settles_displaced_and_lag_returns_to_rest() {
        for (mode, settled) in [(InputMode::Follow, 0.5), (InputMode::Lag, 0.0)] {
            let rig = hair_model(mode);
            let out = param_index(&rig, param::HAIR_FRONT);
            let mut params = rig.params();
            let mut physics = Physics::new(&rig);
            physics.step(&mut params, 0.0);
            params.set_id(param::ANGLE_X, 30.0);
            let mut peak = 0.0f32;
            for _ in 0..120 {
                physics.step(&mut params, 1.0 / 60.0);
                peak = peak.max(params.get(out).abs());
                params.set_id(param::ANGLE_X, 30.0);
            }
            assert!(peak > 0.1, "{mode:?} never moved");
            run(&mut physics, &mut params, 5.0, 1.0 / 60.0);
            assert!((params.get(out) - settled).abs() < 1e-3, "{mode:?}: {}", params.get(out));
        }
    }

    #[test]
    fn motion_does_not_depend_on_the_frame_rate() {
        let rig = hair_model(InputMode::Lag);
        let out = param_index(&rig, param::HAIR_FRONT);
        let trace = |dt: f32| {
            let mut params = rig.params();
            let mut physics = Physics::new(&rig);
            physics.step(&mut params, 0.0);
            params.set_id(param::ANGLE_X, 20.0);
            let mut samples = Vec::new();
            let mut t = 0.0f32;
            let mut next = 0.1f32;
            while t < 1.0 {
                physics.step(&mut params, dt);
                t += dt;
                if t >= next - 1e-4 {
                    samples.push(params.get(out));
                    next += 0.1;
                }
            }
            samples
        };
        let a = trace(1.0 / 60.0);
        let b = trace(1.0 / 144.0);
        let c = trace(1.0 / 30.0);
        for ((x, y), z) in a.iter().zip(&b).zip(&c) {
            assert!((x - y).abs() < 0.03 && (x - z).abs() < 0.03, "{a:?}\n{b:?}\n{c:?}");
        }
    }

    #[test]
    fn stays_stable_through_hitches_and_bad_dt() {
        let rig = hair_model(InputMode::Lag);
        let out = param_index(&rig, param::HAIR_FRONT);
        let mut params = rig.params();
        let mut physics = Physics::new(&rig);
        physics.step(&mut params, 0.0);
        for (i, dt) in
            [0.016, 5.0, -1.0, f32::NAN, f32::INFINITY, 0.0, 0.3, 1e-6].into_iter().cycle().take(400).enumerate()
        {
            params.set_id(param::ANGLE_X, if i % 7 < 3 { -30.0 } else { 30.0 });
            physics.step(&mut params, dt);
            let v = params.get(out);
            assert!(v.is_finite() && (-1.0..=1.0).contains(&v), "step {i}: {v}");
        }
    }

    #[test]
    fn the_stiffest_valid_spring_stays_bounded() {
        let mut model = crate::test_model::base_model(&[param::ANGLE_X, param::HAIR_FRONT]);
        model.parts.push(crate::test_model::part("hair", crate::test_model::quad(0.0, 0.0, 4.0, 4.0)));
        model.physics.push(vts_model::PhysicsRig {
            id: "stiff".to_owned(),
            inputs: vec![vts_model::PhysicsInput {
                param: param::ANGLE_X.to_owned(),
                weight: 1.0,
                mode: InputMode::Lag,
            }],
            output: vts_model::PhysicsOutput { param: param::HAIR_FRONT.to_owned(), scale: 0.001 },
            mass: 1.0,
            stiffness: vts_model::MAX_PHYSICS_RATE * vts_model::MAX_PHYSICS_RATE,
            damping: 0.0,
        });
        let rig = Rig::new(model).unwrap();
        let mut params = rig.params();
        let mut physics = Physics::new(&rig);
        physics.step(&mut params, 0.0);
        params.set_id(param::ANGLE_X, 30.0);
        let mut peak = 0.0f32;
        for i in 0..6000 {
            physics.step(&mut params, [0.004, 0.016, 0.033, 0.1][i % 4]);
            peak = peak.max(physics.state[0].x.abs());
        }
        // Undamped at the stability limit: it rings, but never grows past
        // its first swing (|x − T| ≤ 1 around T = 1, plus the extrapolation).
        assert!(peak.is_finite() && peak < 3.0, "{peak}");
    }

    #[test]
    fn reset_reseeds() {
        let rig = hair_model(InputMode::Lag);
        let out = param_index(&rig, param::HAIR_FRONT);
        let mut params = rig.params();
        let mut physics = Physics::new(&rig);
        physics.step(&mut params, 0.0);
        params.set_id(param::ANGLE_X, 30.0);
        physics.step(&mut params, 0.05);
        assert!(params.get(out).abs() > 0.0);
        physics.reset();
        physics.step(&mut params, 0.05);
        assert_eq!(params.get(out), 0.0);
        assert_eq!(physics.outputs().collect::<Vec<_>>(), vec![out]);
    }
}
