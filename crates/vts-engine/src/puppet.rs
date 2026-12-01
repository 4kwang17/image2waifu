use vts_model::{Model, param};

use crate::{EngineError, Expressions, Frame, Idle, ParamStore, Physics, Rig};

/// Everything a host needs to bring one model to life, composed in a fixed
/// order every [`Puppet::update`]:
///
/// 1. the host's base values ([`Puppet::set_param`], sliders, a tracker);
/// 2. idle motion, when enabled ([`Idle`]: blink, breath, gaze, head drift);
/// 3. the expression blend ([`Expressions`]);
/// 4. lip-sync, which overwrites the mouth ([`Puppet::set_lip_sync`]);
/// 5. physics, which reads the result and writes its outputs ([`Physics`]);
/// 6. evaluation into the [`Frame`] a renderer draws.
#[derive(Debug, Clone)]
pub struct Puppet {
    rig: Rig,
    base: ParamStore,
    live: ParamStore,
    idle: Idle,
    idle_enabled: bool,
    expressions: Expressions,
    physics: Physics,
    mouth: [Option<usize>; 2],
    lip_sync: [Option<f32>; 2],
    frame: Frame,
}

impl Puppet {
    /// Validates `model` and sets it up at rest; `seed` seeds the idle motion.
    pub fn new(model: Model, seed: u64) -> Result<Self, EngineError> {
        let rig = Rig::new(model)?;
        let base = rig.params();
        let mouth = [base.index(param::MOUTH_OPEN), base.index(param::MOUTH_FORM)];
        Ok(Self {
            idle: Idle::new(&base, seed),
            idle_enabled: true,
            expressions: Expressions::new(&rig),
            physics: Physics::new(&rig),
            live: base.clone(),
            frame: rig.new_frame(),
            base,
            mouth,
            lip_sync: [None, None],
            rig,
        })
    }

    pub fn rig(&self) -> &Rig {
        &self.rig
    }

    /// The host's base values, before idle, expressions, lip-sync and physics.
    pub fn base(&self) -> &ParamStore {
        &self.base
    }

    pub fn base_mut(&mut self) -> &mut ParamStore {
        &mut self.base
    }

    /// Sets a base value by id; false when the model has no such parameter.
    pub fn set_param(&mut self, id: &str, value: f32) -> bool {
        self.base.set_id(id, value)
    }

    /// The values the last update evaluated.
    pub fn params(&self) -> &ParamStore {
        &self.live
    }

    pub fn idle_enabled(&self) -> bool {
        self.idle_enabled
    }

    pub fn set_idle_enabled(&mut self, on: bool) {
        self.idle_enabled = on;
    }

    pub fn idle_mut(&mut self) -> &mut Idle {
        &mut self.idle
    }

    pub fn expressions(&self) -> &Expressions {
        &self.expressions
    }

    /// Fades an expression in; false when the model has no such expression.
    pub fn play_expression(&mut self, id: &str) -> bool {
        self.expressions.play(id)
    }

    pub fn stop_expression(&mut self) {
        self.expressions.stop();
    }

    /// Drives the mouth from speech: `open` (0 closed, 1 open) overwrites
    /// `ParamMouthOpenY` after the expressions; `None` hands the mouth back.
    pub fn set_lip_sync(&mut self, open: Option<f32>) {
        self.lip_sync[0] = open;
    }

    /// Optionally also drives `ParamMouthForm` (−1 frown .. 1 smile), e.g. a
    /// vowel's width; `None` leaves it to the expressions.
    pub fn set_mouth_form(&mut self, form: Option<f32>) {
        self.lip_sync[1] = form;
    }

    /// The physics state; [`Physics::outputs`] lists the parameters it drives.
    pub fn physics(&self) -> &Physics {
        &self.physics
    }

    /// Restarts physics from rest on the next update.
    pub fn reset_physics(&mut self) {
        self.physics.reset();
    }

    /// Advances everything by `dt` seconds and evaluates the frame.
    pub fn update(&mut self, dt: f32) -> &Frame {
        self.live.copy_from(&self.base);
        if self.idle_enabled {
            self.idle.update(dt);
            self.idle.apply(&mut self.live);
        }
        self.expressions.update(dt);
        self.expressions.apply(&mut self.live);
        for (index, value) in self.mouth.iter().zip(self.lip_sync) {
            if let (Some(i), Some(v)) = (index, value) {
                self.live.set(*i, v);
            }
        }
        self.physics.step(&mut self.live, dt);
        self.rig.evaluate_into(&self.live, &mut self.frame);
        &self.frame
    }

    /// The frame the last update evaluated (the rest pose before any).
    pub fn frame(&self) -> &Frame {
        &self.frame
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_model::puppet_model;

    #[test]
    fn composes_idle_expression_lip_sync_and_physics_in_order() {
        let mut puppet = Puppet::new(puppet_model(), 5).unwrap();
        puppet.set_idle_enabled(false);
        assert!(puppet.play_expression("open_mouth"));
        puppet.update(1.0);
        assert_eq!(puppet.params().get_id(param::MOUTH_OPEN), Some(1.0));
        // Lip-sync wins over the expression.
        puppet.set_lip_sync(Some(0.25));
        puppet.update(1.0 / 60.0);
        assert_eq!(puppet.params().get_id(param::MOUTH_OPEN), Some(0.25));
        puppet.set_lip_sync(None);
        puppet.set_mouth_form(Some(-0.5));
        puppet.update(1.0 / 60.0);
        assert_eq!(puppet.params().get_id(param::MOUTH_OPEN), Some(1.0));
        assert_eq!(puppet.params().get_id(param::MOUTH_FORM), Some(-0.5));
        // The base is untouched by everything layered on it.
        assert_eq!(puppet.base().get_id(param::MOUTH_OPEN), Some(0.0));
    }

    #[test]
    fn physics_reacts_to_base_changes_and_moves_the_frame() {
        let mut puppet = Puppet::new(puppet_model(), 5).unwrap();
        puppet.set_idle_enabled(false);
        let rest = puppet.update(1.0 / 60.0).part(0).positions.to_vec();
        assert!(puppet.set_param(param::ANGLE_X, 30.0));
        assert!(!puppet.set_param("ParamNope", 1.0));
        let mut swung = false;
        for _ in 0..30 {
            puppet.update(1.0 / 60.0);
            swung |= puppet.params().get_id(param::HAIR_FRONT).unwrap().abs() > 0.05;
        }
        assert!(swung, "hair never swung");
        assert_ne!(puppet.frame().part(0).positions, rest);
    }

    #[test]
    fn idle_runs_deterministically() {
        let run = || {
            let mut puppet = Puppet::new(puppet_model(), 11).unwrap();
            (0..600).map(|_| puppet.update(1.0 / 60.0).part(0).positions.to_vec()).collect::<Vec<_>>()
        };
        assert_eq!(run(), run());
    }
}
