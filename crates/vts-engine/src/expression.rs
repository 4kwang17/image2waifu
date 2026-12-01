//! Expression blending: named parameter poses faded in and out over the
//! frame's base values. The add/multiply/overwrite blends and the fade rules
//! follow Iki's `packages/format/src/animations.ts` (MIT, see
//! `third_party/licenses/iki-LICENSE.txt`).

use vts_model::Blend;

use crate::{ParamStore, Rig};

/// The most layers kept at once. Only switching expressions faster than they
/// fade in stacks more; [`Expressions::play`] then drops the layers that move
/// the result least.
const MAX_LAYERS: usize = 8;

#[derive(Debug, Clone)]
struct Def {
    id: String,
    fade_in: f32,
    fade_out: f32,
    params: Vec<(usize, f32, Blend)>,
}

#[derive(Debug, Clone, Copy)]
struct Layer {
    expr: usize,
    /// Fade weight, `0..=1`.
    weight: f32,
    fade: Fade,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Fade {
    /// Rising at this many weight units per second.
    In(f32),
    /// Holding its weight: fully in, or being replaced by a newer layer.
    Held,
    /// Falling at this many weight units per second.
    Out(f32),
}

/// Plays one expression at a time, cross-fading when it changes.
///
/// Each active expression is a layer with a fade weight. [`Expressions::apply`]
/// starts every parameter at its value from the frame and visits the layers
/// oldest first; each moves the parameter toward its own target by its
/// (smoothstep-eased) weight, a layer that does not set the parameter moving
/// it back toward the frame's value. So a new expression fading in replaces
/// whatever the older ones show, without a dip, and leaves no trace of them
/// once it is fully in.
///
/// [`Expressions::play`] fades the new expression in over its `fade_in`
/// (the older layers hold until it is in, then are dropped);
/// [`Expressions::stop`] fades every layer out over the newest one's
/// `fade_out`, all reaching zero together. A zero fade is instant. At most
/// eight layers are kept.
#[derive(Debug, Clone)]
pub struct Expressions {
    defs: Vec<Def>,
    layers: Vec<Layer>,
}

impl Expressions {
    pub fn new(rig: &Rig) -> Self {
        let params = rig.params();
        let defs = rig
            .model()
            .expressions
            .iter()
            .map(|e| Def {
                id: e.id.clone(),
                fade_in: e.fade_in,
                fade_out: e.fade_out,
                // Validation guarantees every reference resolves.
                params: e
                    .params
                    .iter()
                    .map(|p| (params.index(&p.param).expect("validated parameter id"), p.value, p.blend))
                    .collect(),
            })
            .collect();
        Self { defs, layers: Vec::new() }
    }

    /// Expression ids, in model order.
    pub fn ids(&self) -> impl Iterator<Item = &str> {
        self.defs.iter().map(|d| d.id.as_str())
    }

    /// The expression fading in or held, if any.
    pub fn current(&self) -> Option<&str> {
        self.layers.last().filter(|l| !matches!(l.fade, Fade::Out(_))).map(|l| self.defs[l.expr].id.as_str())
    }

    /// Starts fading `id` in; returns false when the model has no such
    /// expression. Playing the current expression again does nothing, and
    /// one that is still fading out comes back from its current weight.
    pub fn play(&mut self, id: &str) -> bool {
        let Some(expr) = self.defs.iter().position(|d| d.id == id) else {
            return false;
        };
        if self.current() == Some(id) {
            return true;
        }
        for layer in &mut self.layers {
            layer.fade = Fade::Held;
        }
        let speed = per_second(self.defs[expr].fade_in);
        match self.layers.last_mut() {
            Some(last) if last.expr == expr => last.fade = Fade::In(speed),
            _ => {
                self.layers.push(Layer { expr, weight: 0.0, fade: Fade::In(speed) });
                self.trim();
            }
        }
        self.update(0.0);
        true
    }

    /// Drops layers, never the newest, until at most [`MAX_LAYERS`] remain:
    /// each time the one that moves the result least, i.e. whose eased
    /// weight, times what the layers above it let through, is smallest. So a
    /// fully-in expression under a burst of quick switches stays.
    fn trim(&mut self) {
        while self.layers.len() > MAX_LAYERS {
            let mut through = 1.0;
            let mut least = (f32::INFINITY, 0);
            for k in (0..self.layers.len() - 1).rev() {
                through *= 1.0 - smoothstep(self.layers[k + 1].weight);
                let influence = smoothstep(self.layers[k].weight) * through;
                if influence < least.0 {
                    least = (influence, k);
                }
            }
            self.layers.remove(least.1);
        }
    }

    /// Fades every active expression out over the newest one's `fade_out`,
    /// all reaching zero together so no older one shows through on the way.
    /// Calling it again while they fade out changes nothing.
    pub fn stop(&mut self) {
        let Some(last) = self.layers.last() else {
            return;
        };
        // Every layer was set fading out together; restarting the fade from
        // the current weights would stretch it past `fade_out`.
        if matches!(last.fade, Fade::Out(_)) {
            return;
        }
        let speed = per_second(self.defs[last.expr].fade_out);
        if speed.is_infinite() {
            self.layers.clear();
            return;
        }
        for layer in &mut self.layers {
            layer.fade = Fade::Out(speed * layer.weight);
        }
    }

    /// Advances the fades by `dt` seconds (non-finite or negative: none).
    pub fn update(&mut self, dt: f32) {
        let dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        for layer in &mut self.layers {
            match layer.fade {
                Fade::In(speed) => {
                    layer.weight = step(layer.weight, speed, dt, 1.0);
                    if layer.weight >= 1.0 {
                        layer.fade = Fade::Held;
                    }
                }
                Fade::Out(speed) => layer.weight = step(layer.weight, speed, dt, 0.0),
                Fade::Held => {}
            }
        }
        self.layers.retain(|l| !(matches!(l.fade, Fade::Out(_)) && l.weight <= 0.0));
        // A layer fully in hides everything under it.
        if let Some(i) = self.layers.iter().rposition(|l| l.weight >= 1.0 && l.fade == Fade::Held) {
            self.layers.drain(..i);
        }
    }

    /// Blends the active expressions onto `params`.
    pub fn apply(&self, params: &mut ParamStore) {
        for (k, layer) in self.layers.iter().enumerate() {
            for &(i, _, _) in &self.defs[layer.expr].params {
                // Each parameter once, at the first layer that sets it.
                let earlier = self.layers[..k].iter().any(|l| self.defs[l.expr].params.iter().any(|p| p.0 == i));
                if !earlier {
                    let value = self.blend(&self.layers[k..], i, params.get(i));
                    params.set(i, value);
                }
            }
        }
    }

    /// Parameter `i` from its frame value `base` through `layers`, oldest
    /// first: each moves it toward its target (the base where it does not
    /// set `i`) by its eased weight.
    fn blend(&self, layers: &[Layer], i: usize, base: f32) -> f32 {
        let mut v = base;
        for layer in layers {
            let target = match self.defs[layer.expr].params.iter().find(|p| p.0 == i) {
                Some(&(_, value, Blend::Add)) => base + value,
                Some(&(_, value, Blend::Multiply)) => base * value,
                Some(&(_, value, Blend::Overwrite)) => value,
                None => base,
            };
            v += (target - v) * smoothstep(layer.weight);
        }
        v
    }
}

/// Weight per second for a fade of `seconds`; a zero fade is instant.
fn per_second(seconds: f32) -> f32 {
    if seconds > 0.0 { 1.0 / seconds } else { f32::INFINITY }
}

/// `weight` moved toward `goal` by `speed · dt`, never past it.
fn step(weight: f32, speed: f32, dt: f32, goal: f32) -> f32 {
    if speed.is_infinite() {
        return goal;
    }
    if goal > weight { (weight + speed * dt).min(goal) } else { (weight - speed * dt).max(goal) }
}

fn smoothstep(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_model::expression_rig;
    use vts_model::param;

    fn value(rig: &Rig, e: &Expressions, id: &str) -> f32 {
        let mut p = rig.params();
        e.apply(&mut p);
        p.get_id(id).unwrap()
    }

    #[test]
    fn fades_in_holds_and_fades_out() {
        let rig = expression_rig();
        let mut e = Expressions::new(&rig);
        assert!(!e.play("nope"));
        assert!(e.play("smile"));
        assert_eq!(e.current(), Some("smile"));
        assert_eq!(value(&rig, &e, param::MOUTH_FORM), 0.0);
        e.update(0.25); // half of the 0.5 s fade-in, smoothstep(0.5) = 0.5
        assert!((value(&rig, &e, param::MOUTH_FORM) - 0.5).abs() < 1e-6);
        e.update(1.0);
        assert_eq!(value(&rig, &e, param::MOUTH_FORM), 1.0);
        // Multiply: the eyes at their default 1 × 0.5.
        assert_eq!(value(&rig, &e, param::EYE_L_OPEN), 0.5);
        e.stop();
        assert_eq!(e.current(), None);
        e.update(0.1); // the 0.2 s fade-out, halfway
        assert!((value(&rig, &e, param::MOUTH_FORM) - 0.5).abs() < 1e-6);
        e.update(0.2);
        assert_eq!(value(&rig, &e, param::MOUTH_FORM), 0.0);
        assert!(e.layers.is_empty());
    }

    #[test]
    fn cross_fading_between_expressions_does_not_dip() {
        let rig = expression_rig();
        let mut e = Expressions::new(&rig);
        e.play("smile");
        e.update(1.0);
        // "grin" also overwrites MouthForm to 1; the hand-over must hold it there.
        e.defs.push(Def {
            id: "grin".to_owned(),
            fade_in: 1.0,
            fade_out: 1.0,
            params: vec![(rig.params().index(param::MOUTH_FORM).unwrap(), 1.0, Blend::Overwrite)],
        });
        assert!(e.play("grin"));
        for _ in 0..10 {
            e.update(0.1);
            assert!((value(&rig, &e, param::MOUTH_FORM) - 1.0).abs() < 1e-6);
        }
        // The smile's squint, which "grin" does not set, is back to the base.
        assert_eq!(value(&rig, &e, param::EYE_L_OPEN), 1.0);
        assert_eq!(e.layers.len(), 1);
    }

    #[test]
    fn stopping_mid_cross_fade_never_shows_the_older_expression_alone() {
        let rig = expression_rig();
        let mut e = Expressions::new(&rig);
        e.play("look_up"); // AngleY +10
        e.update(1.0);
        e.play("smile"); // fade-in 0.5 s
        e.update(0.25);
        e.stop(); // smile's fade-out is 0.2 s
        let mut last = f32::INFINITY;
        for _ in 0..4 {
            e.update(0.05);
            let angle = value(&rig, &e, param::ANGLE_Y);
            assert!(angle <= last + 1e-6, "rose to {angle}");
            last = angle;
        }
        assert!(e.layers.is_empty());
    }

    #[test]
    fn instant_fades_apply_before_any_update() {
        let rig = expression_rig();
        let mut e = Expressions::new(&rig);
        e.play("blush");
        assert_eq!(value(&rig, &e, param::CHEEK), 1.0);
        e.stop();
        assert_eq!(value(&rig, &e, param::CHEEK), 0.0);
        assert!(e.layers.is_empty());
    }

    #[test]
    fn a_new_expression_cross_fades_from_the_old() {
        let rig = expression_rig();
        let mut e = Expressions::new(&rig);
        e.play("smile");
        e.update(1.0);
        e.play("blush"); // instant fade-in: replaces at once
        assert_eq!(e.current(), Some("blush"));
        e.update(0.0);
        assert_eq!(value(&rig, &e, param::CHEEK), 1.0);
        // The smile fades out over the blush's fade-in, which is instant.
        assert_eq!(value(&rig, &e, param::MOUTH_FORM), 0.0);
        assert_eq!(e.layers.len(), 1);
        // Add blend: playing again does nothing.
        assert!(e.play("blush"));
        assert_eq!(e.layers.len(), 1);
    }

    #[test]
    fn replaying_a_fading_expression_resumes_from_its_weight() {
        let rig = expression_rig();
        let mut e = Expressions::new(&rig);
        e.play("smile");
        e.update(1.0);
        e.stop();
        e.update(0.1); // halfway out
        let before = value(&rig, &e, param::MOUTH_FORM);
        e.play("smile");
        assert_eq!(e.layers.len(), 1);
        assert_eq!(value(&rig, &e, param::MOUTH_FORM), before);
        e.update(1.0);
        assert_eq!(value(&rig, &e, param::MOUTH_FORM), 1.0);
    }

    #[test]
    fn stopping_again_while_fading_out_does_not_stretch_the_fade() {
        let rig = expression_rig();
        let mut e = Expressions::new(&rig);
        e.play("smile"); // fade-out 0.2 s
        e.update(1.0);
        e.stop();
        e.update(0.1);
        e.stop();
        e.update(0.1);
        assert!(e.layers.is_empty(), "{:?}", e.layers);
        assert_eq!(value(&rig, &e, param::MOUTH_FORM), 0.0);
        // A host stopping every frame gets the same linear fade: 0.2 s is
        // 12 frames (13 with rounding), not an exponential tail.
        e.play("smile");
        e.update(1.0);
        for frame in 1..=13 {
            e.stop();
            e.update(1.0 / 60.0);
            if frame <= 11 {
                assert!(!e.layers.is_empty(), "gone early, at frame {frame}");
            }
        }
        assert!(e.layers.is_empty(), "{:?}", e.layers);
    }

    #[test]
    fn quick_switching_keeps_the_stack_bounded_without_popping() {
        let rig = expression_rig();
        let mut e = Expressions::new(&rig);
        e.play("smile");
        e.update(1.0);
        let mut last = value(&rig, &e, param::MOUTH_FORM);
        for i in 0..4000 {
            // Faster than either fades in: every play stacks a layer.
            e.play(if i % 2 == 0 { "look_up" } else { "smile" });
            e.update(0.001);
            assert!(e.layers.len() <= MAX_LAYERS);
            let now = value(&rig, &e, param::MOUTH_FORM);
            assert!((now - last).abs() < 0.01, "jumped from {last} to {now} at play {i}");
            last = now;
        }
        // Once the switching stops, the newest fades in and the rest go.
        e.update(1.0);
        assert_eq!(e.layers.len(), 1);
        assert_eq!(value(&rig, &e, param::MOUTH_FORM), 1.0);
    }

    #[test]
    fn add_blend_adds_to_the_base() {
        let rig = expression_rig();
        let mut e = Expressions::new(&rig);
        e.play("look_up");
        e.update(10.0);
        let mut p = rig.params();
        p.set_id(param::ANGLE_Y, 5.0);
        e.apply(&mut p);
        assert_eq!(p.get_id(param::ANGLE_Y), Some(15.0));
        assert_eq!(e.ids().collect::<Vec<_>>(), vec!["smile", "blush", "look_up"]);
    }
}
