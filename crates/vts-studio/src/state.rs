//! The viewer's state that touches neither the GPU nor egui: the loaded
//! puppet and how the host drives it (lip-sync test, mouse gaze), the view
//! framing, and the repaint policy of docs/design/rig.md section 5.

use vts_engine::{EngineError, Frame, Puppet, Rig};
use vts_model::{Model, Rect, param};

/// Seconds to keep repainting after the last change while nothing animates
/// on its own, so expression fades and physics springs settle.
pub const SETTLE_SECONDS: f64 = 2.0;

/// Margin around the rest pose's bounding box, as a fraction of its larger
/// side: room for head turns, sway and breath.
const FRAMING_MARGIN: f32 = 0.06;

/// Syllables per second the "talk" oscillator starts at.
pub const DEFAULT_TALK_RATE: f32 = 5.0;

/// How the side panel groups parameter sliders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Group {
    Head,
    Eyes,
    Mouth,
    Brows,
    Body,
    Other,
}

impl Group {
    pub const ALL: [Group; 6] = [Group::Head, Group::Eyes, Group::Mouth, Group::Brows, Group::Body, Group::Other];

    pub fn label(self) -> &'static str {
        match self {
            Group::Head => "Head",
            Group::Eyes => "Eyes",
            Group::Mouth => "Mouth",
            Group::Brows => "Brows",
            Group::Body => "Body",
            Group::Other => "Other",
        }
    }

    /// The group of a parameter id: the standard ids by what they move,
    /// anything else in [`Group::Other`].
    pub fn of(id: &str) -> Group {
        match id {
            param::ANGLE_X | param::ANGLE_Y | param::ANGLE_Z => Group::Head,
            param::EYE_L_OPEN | param::EYE_R_OPEN | param::EYE_BALL_X | param::EYE_BALL_Y => Group::Eyes,
            param::MOUTH_OPEN | param::MOUTH_FORM => Group::Mouth,
            param::BROW_L_Y | param::BROW_R_Y | param::BROW_L_ANGLE | param::BROW_R_ANGLE => Group::Brows,
            param::BODY_ANGLE_X | param::BODY_ANGLE_Y | param::BODY_ANGLE_Z | param::BREATH | param::AMBIENT_SWAY => {
                Group::Body
            }
            _ => Group::Other,
        }
    }
}

/// Where the mouth's lip-sync input comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LipSync {
    /// No lip-sync: the mouth follows the sliders and expressions.
    Off,
    /// The lip-sync slider.
    Manual,
    /// A speech-like oscillator ([`talk_envelope`]).
    Talk,
    /// The conversation drives the mouth (`vts_live::PuppetDriver`, the
    /// companion's talk mode): `step` leaves it alone.
    Live,
}

/// A model that is loaded and running.
#[derive(Debug)]
pub struct Loaded {
    /// What the model was loaded from (a file name), for the title and panel.
    pub source: String,
    pub puppet: Puppet,
    /// Bumped on every load, so GPU resources built for an older model are
    /// never paired with a newer model's frames.
    pub generation: u64,
    /// The model area the view shows: the rest pose's bounding box with a
    /// margin. Companion windows take its aspect.
    pub framing: Rect,
    /// The model point the mouse gaze is measured from: between the eyes when
    /// the model has eye parts, else the face, else the framing's upper part.
    pub gaze_origin: [f32; 2],
    /// Slider parameters (indices) by group; physics outputs are left out.
    pub groups: Vec<(Group, Vec<usize>)>,
    /// Parameters physics writes, shown read-only.
    pub physics_outputs: Vec<usize>,
    /// Expression ids and descriptions, in model order.
    pub expressions: Vec<(String, String)>,
}

impl Loaded {
    fn new(model: Model, source: String, seed: u64, generation: u64) -> Result<Self, EngineError> {
        let puppet = Puppet::new(model, seed)?;
        let rig = puppet.rig();
        let framing = framing(rig, puppet.frame());
        let gaze_origin =
            gaze_origin(rig).unwrap_or([framing.x + framing.width / 2.0, framing.y + framing.height * 0.35]);
        let physics_outputs: Vec<usize> = puppet.physics().outputs().collect();
        let infos = puppet.base().infos();
        let groups = Group::ALL
            .iter()
            .map(|&group| {
                let members = (0..infos.len())
                    .filter(|i| !physics_outputs.contains(i) && Group::of(&infos[*i].id) == group)
                    .collect::<Vec<_>>();
                (group, members)
            })
            .filter(|(_, members)| !members.is_empty())
            .collect();
        let expressions = rig.model().expressions.iter().map(|e| (e.id.clone(), e.description.clone())).collect();
        Ok(Self { source, puppet, generation, framing, gaze_origin, groups, physics_outputs, expressions })
    }

    /// A parameter's label: the model's name for it, else the standard
    /// name, else its id.
    pub fn param_label(&self, index: usize) -> &str {
        let id = &self.puppet.base().info(index).id;
        match self.puppet.rig().model().parameter(id) {
            Some(p) if !p.name.is_empty() => &p.name,
            _ => param::standard(id).map_or(id.as_str(), |s| s.name),
        }
    }
}

/// The viewer's state.
#[derive(Debug)]
pub struct Studio {
    pub loaded: Option<Loaded>,
    /// Whether idle motion runs on a newly loaded model.
    pub idle_on_load: bool,
    pub lip_sync: LipSync,
    /// The lip-sync slider, 0 closed .. 1 open.
    pub mouth_open: f32,
    /// The talk oscillator's syllables per second.
    pub talk_rate: f32,
    talk_clock: f64,
    /// Whether the pointer drives the gaze target.
    pub follow_mouse: bool,
    /// `egui` time of the last change, for [`Studio::wants_repaint`].
    last_change: f64,
    generation: u64,
    seeds: Seeds,
}

impl Studio {
    /// `seed` fixes the idle motion's seeds (reproducible screenshots);
    /// `None` draws them from the platform's randomness.
    pub fn new(seed: Option<u64>) -> Self {
        Self {
            loaded: None,
            idle_on_load: true,
            lip_sync: LipSync::Off,
            mouth_open: 0.0,
            talk_rate: DEFAULT_TALK_RATE,
            talk_clock: 0.0,
            follow_mouse: false,
            last_change: f64::NEG_INFINITY,
            generation: 0,
            seeds: seed.map_or_else(Seeds::from_entropy, Seeds::new),
        }
    }

    /// Replaces the running model with `model`, set up at rest. On error the
    /// previous model keeps running. For a model the GPU has not seen yet;
    /// the app opens models with [`Studio::prepare`] and [`Studio::commit`].
    #[cfg_attr(
        target_arch = "wasm32",
        expect(dead_code, reason = "the web build has no startup model; it opens models through the app")
    )]
    pub fn load(&mut self, model: Model, source: impl Into<String>) -> Result<&Loaded, EngineError> {
        let loaded = self.prepare(model, source)?;
        Ok(self.commit(loaded))
    }

    /// Sets `model` up at rest as [`Studio::load`] does, with a new
    /// generation, but leaves the running model in place: the app commits
    /// it ([`Studio::commit`]) only once its GPU side exists, so a model
    /// that cannot be drawn never replaces one that can.
    pub fn prepare(&mut self, model: Model, source: impl Into<String>) -> Result<Loaded, EngineError> {
        self.generation += 1;
        let mut loaded = Loaded::new(model, source.into(), self.seeds.next(), self.generation)?;
        loaded.puppet.set_idle_enabled(self.idle_on_load);
        Ok(loaded)
    }

    /// Makes a [`Studio::prepare`]d model the running one.
    pub fn commit(&mut self, loaded: Loaded) -> &Loaded {
        self.talk_clock = 0.0;
        self.loaded.insert(loaded)
    }

    /// Hands the running puppet back to the viewer after the wizard posed
    /// it: every base value at its default, idle motion as
    /// [`Studio::idle_on_load`] says.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn hand_over(&mut self) {
        if let Some(loaded) = &mut self.loaded {
            loaded.puppet.base_mut().reset();
            loaded.puppet.set_idle_enabled(self.idle_on_load);
        }
    }

    /// Whether the running model shows nothing in its current frame (no
    /// parts, or every part at opacity 0); false without a model.
    pub fn shows_nothing(&self) -> bool {
        self.loaded.as_ref().is_some_and(|l| l.puppet.frame().opacities().iter().all(|&o| o <= 0.0))
    }

    /// Advances the puppet by `dt` seconds: applies the lip-sync input and,
    /// with follow-mouse on, the pointer's gaze target (`None` while the
    /// pointer is away, which hands the gaze back to the idle schedule).
    pub fn step(&mut self, dt: f32, pointer_gaze: Option<[f32; 2]>) {
        let Some(loaded) = &mut self.loaded else {
            return;
        };
        let puppet = &mut loaded.puppet;
        let open = match self.lip_sync {
            LipSync::Off => Some(None),
            LipSync::Manual => Some(Some(self.mouth_open)),
            LipSync::Talk => {
                if dt.is_finite() {
                    self.talk_clock += f64::from(dt.clamp(0.0, vts_engine::MAX_DT));
                }
                Some(Some(talk_envelope(self.talk_clock, self.talk_rate)))
            }
            LipSync::Live => None,
        };
        if let Some(open) = open {
            puppet.set_lip_sync(open);
        }
        puppet.idle_mut().set_gaze_target(if self.follow_mouse { pointer_gaze } else { None });
        puppet.update(dt);
    }

    /// Something changed at `now` (egui time): input, a slider, a new model.
    pub fn touch(&mut self, now: f64) {
        self.last_change = now;
    }

    /// True while the puppet moves on its own: idle motion, the talk
    /// oscillator or a conversation.
    pub fn animating(&self) -> bool {
        let idle = self.loaded.as_ref().is_some_and(|l| l.puppet.idle_enabled());
        idle || (self.loaded.is_some() && matches!(self.lip_sync, LipSync::Talk | LipSync::Live))
    }

    /// Whether to paint another frame: always while animating, else for
    /// [`SETTLE_SECONDS`] after the last change.
    pub fn wants_repaint(&self, now: f64) -> bool {
        self.animating() || now - self.last_change < SETTLE_SECONDS
    }
}

/// Idle seeds: a base (from `--seed` or the platform's randomness) mixed
/// with a load counter, so each loaded model gets its own sequence. Never
/// the wall clock: `SystemTime` panics on wasm.
#[derive(Debug, Clone)]
struct Seeds {
    base: u64,
    count: u64,
}

impl Seeds {
    fn new(base: u64) -> Self {
        Self { base, count: 0 }
    }

    fn from_entropy() -> Self {
        // Without randomness every launch replays the same idle motion,
        // which is harmless.
        Self::new(getrandom::u64().unwrap_or(0x5654_535f_5354_5544))
    }

    fn next(&mut self) -> u64 {
        self.count += 1;
        splitmix64(self.base ^ splitmix64(self.count))
    }
}

/// SplitMix64's output function.
fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A speech-like mouth opening at time `t` (seconds), `0..=1`: one opening
/// per syllable at `rate` syllables per second, louder and softer syllables,
/// and a short pause after every phrase. Deterministic, for testing lip-sync
/// without audio.
pub fn talk_envelope(t: f64, rate: f32) -> f32 {
    use std::f64::consts::TAU;
    const PHRASE: f64 = 2.6;
    const PAUSE: f64 = 0.7;
    const RAMP: f64 = 0.12;
    if !t.is_finite() {
        return 0.0;
    }
    let rate = if rate.is_finite() { f64::from(rate.clamp(0.5, 12.0)) } else { f64::from(DEFAULT_TALK_RATE) };
    let syllable = (std::f64::consts::PI * t * rate).sin().abs().powf(0.7);
    let accent = 0.7 + 0.3 * (TAU * 0.37 * t).sin() * (TAU * 0.13 * t + 1.0).cos();
    let p = t.rem_euclid(PHRASE + PAUSE);
    let gate = (p / RAMP).min((PHRASE - p) / RAMP).clamp(0.0, 1.0);
    (syllable * accent * gate).clamp(0.0, 1.0) as f32
}

/// The gaze target (`EyeBallX/Y` units) for a pointer at `pointer`, measured
/// from `origin` and reaching ±1 at `half_extent` away; `y` is negated
/// because screen `y` points down and `EyeBallY` + looks up. `None` for a
/// degenerate extent or non-finite input.
pub fn gaze_from_pointer(pointer: [f32; 2], origin: [f32; 2], half_extent: [f32; 2]) -> Option<[f32; 2]> {
    let [hx, hy] = half_extent;
    if !(hx > 0.0 && hy > 0.0) {
        return None;
    }
    let x = (pointer[0] - origin[0]) / hx;
    let y = -(pointer[1] - origin[1]) / hy;
    (x.is_finite() && y.is_finite()).then(|| [x.clamp(-1.0, 1.0), y.clamp(-1.0, 1.0)])
}

/// The model area to show: the bounding box of every visible part in
/// `frame` with [`FRAMING_MARGIN`] around it, kept inside the canvas (art
/// cut off at the canvas edge, such as a bust's bottom, then ends at the
/// view's edge instead of floating); the canvas when nothing is visible.
pub fn framing(rig: &Rig, frame: &Frame) -> Rect {
    let mut lo = [f32::INFINITY; 2];
    let mut hi = [f32::NEG_INFINITY; 2];
    for part in frame.parts().filter(|p| p.opacity > 0.0) {
        for p in part.positions {
            for k in 0..2 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    let canvas = rig.model().canvas;
    let canvas = [canvas.width as f32, canvas.height as f32];
    let margin = (hi[0] - lo[0]).max(hi[1] - lo[1]) * FRAMING_MARGIN;
    let x0 = (lo[0] - margin).max(0.0);
    let y0 = (lo[1] - margin).max(0.0);
    let x1 = (hi[0] + margin).min(canvas[0]);
    let y1 = (hi[1] + margin).min(canvas[1]);
    if !(x1 > x0 && y1 > y0) {
        return Rect { x: 0.0, y: 0.0, width: canvas[0], height: canvas[1] };
    }
    Rect { x: x0, y: y0, width: x1 - x0, height: y1 - y0 }
}

/// The centre of the rest bounding boxes of the eye parts (or of the face):
/// auto-rigged models name parts after their layer roles.
fn gaze_origin(rig: &Rig) -> Option<[f32; 2]> {
    let centre = |id: &str| {
        let mesh = rig.mesh(rig.part_index(id)?);
        let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
        for p in &mesh.positions {
            for k in 0..2 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        (lo[0] <= hi[0]).then(|| [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0])
    };
    match (centre("eye_L"), centre("eye_R")) {
        (Some(l), Some(r)) => Some([(l[0] + r[0]) / 2.0, (l[1] + r[1]) / 2.0]),
        _ => centre("face"),
    }
}

/// A window size (logical points) that shows `area` at `height` points tall
/// with its aspect kept (square for an area without a positive, finite
/// size), shrunk to fit inside `max` when given.
pub fn fit_size(area: Rect, height: f32, max: Option<[f32; 2]>) -> [f32; 2] {
    let sized = area.width > 0.0 && area.height > 0.0 && area.width.is_finite() && area.height.is_finite();
    let aspect = if sized { area.width / area.height } else { 1.0 };
    let aspect = if aspect.is_finite() && aspect > 0.0 { aspect } else { 1.0 };
    let mut size = [height * aspect, height];
    if let Some([mw, mh]) = max.filter(|[w, h]| *w > 0.0 && *h > 0.0) {
        let shrink = (mw / size[0]).min(mh / size[1]).min(1.0);
        size = [size[0] * shrink, size[1] * shrink];
    }
    [size[0].round().max(1.0), size[1].round().max(1.0)]
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use vts_model::{Expression, ExpressionParam, Mesh, Parameter, Part, PhysicsInput, PhysicsOutput, PhysicsRig};

    /// A small valid model: two textured quads ("face" and "eye_L"/"eye_R"),
    /// the standard head, eye and mouth parameters, one physics rig and one
    /// expression. The page is 4 × 4 opaque red.
    pub(crate) fn small_model() -> Model {
        let mut model = Model::new("small", 200, 300);
        for id in [
            param::ANGLE_X,
            param::EYE_L_OPEN,
            param::EYE_BALL_X,
            param::EYE_BALL_Y,
            param::MOUTH_OPEN,
            param::MOUTH_FORM,
            param::BREATH,
            param::HAIR_FRONT,
            param::CHEEK,
        ] {
            model.parameters.push(param::standard(id).unwrap().to_parameter());
        }
        model.parameters.push(Parameter { id: "Custom".into(), name: String::new(), min: 0.0, max: 2.0, default: 1.0 });
        let page = image::RgbaImage::from_pixel(4, 4, image::Rgba([255, 0, 0, 255]));
        model.textures.push(vts_model::Texture::from_image(&page).unwrap());
        let quad = |id: &str, x0: f32, y0: f32, x1: f32, y1: f32| Part {
            id: id.into(),
            parent: None,
            mesh: Mesh {
                texture: 0,
                positions: vec![[x0, y0], [x1, y0], [x0, y1], [x1, y1]],
                uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
                indices: vec![0, 1, 2, 2, 1, 3],
            },
            opacity: 1.0,
            morphs: Vec::new(),
            clip: Vec::new(),
        };
        model.parts.push(quad("face", 50.0, 60.0, 150.0, 200.0));
        model.parts.push(quad("eye_L", 110.0, 100.0, 130.0, 110.0));
        model.parts.push(quad("eye_R", 70.0, 100.0, 90.0, 110.0));
        model.physics.push(PhysicsRig {
            id: "hair".into(),
            inputs: vec![PhysicsInput { param: param::ANGLE_X.into(), weight: 1.0, mode: vts_model::InputMode::Lag }],
            output: PhysicsOutput { param: param::HAIR_FRONT.into(), scale: 1.0 },
            stiffness: 40.0,
            damping: 4.0,
            mass: 1.0,
        });
        model.expressions.push(Expression {
            id: "smile".into(),
            description: "a smile".into(),
            fade_in: 0.0,
            fade_out: 0.0,
            params: vec![ExpressionParam {
                param: param::MOUTH_FORM.into(),
                value: 1.0,
                blend: vts_model::Blend::Overwrite,
            }],
        });
        model.validate().expect("the small test model is valid");
        model
    }

    #[test]
    fn groups_standard_parameters_and_leaves_out_physics_outputs() {
        assert_eq!(Group::of(param::ANGLE_Z), Group::Head);
        assert_eq!(Group::of(param::EYE_BALL_Y), Group::Eyes);
        assert_eq!(Group::of(param::MOUTH_FORM), Group::Mouth);
        assert_eq!(Group::of(param::BROW_R_ANGLE), Group::Brows);
        assert_eq!(Group::of(param::BREATH), Group::Body);
        assert_eq!(Group::of(param::CHEEK), Group::Other);
        assert_eq!(Group::of("Custom"), Group::Other);

        let mut studio = Studio::new(Some(1));
        let loaded = studio.load(small_model(), "small.vts.json").unwrap();
        let hair = loaded.puppet.base().index(param::HAIR_FRONT).unwrap();
        assert_eq!(loaded.physics_outputs, vec![hair]);
        let grouped: Vec<_> = loaded.groups.iter().flat_map(|(_, m)| m.iter().copied()).collect();
        assert!(!grouped.contains(&hair), "physics outputs get no slider");
        assert_eq!(grouped.len(), loaded.puppet.base().len() - 1);
        let order: Vec<Group> = loaded.groups.iter().map(|(g, _)| *g).collect();
        assert_eq!(order, [Group::Head, Group::Eyes, Group::Mouth, Group::Body, Group::Other]);
        let custom = loaded.puppet.base().index("Custom").unwrap();
        assert_eq!(loaded.param_label(custom), "Custom");
        assert_eq!(loaded.param_label(loaded.puppet.base().index(param::ANGLE_X).unwrap()), "Head turn");
        assert_eq!(loaded.expressions, vec![("smile".to_owned(), "a smile".to_owned())]);
    }

    #[test]
    fn framing_boxes_the_rest_pose_with_a_margin_and_the_gaze_starts_between_the_eyes() {
        let mut studio = Studio::new(Some(1));
        let loaded = studio.load(small_model(), "small").unwrap();
        // Parts span x 50..150, y 60..200: 100 × 140, margin 0.06 × 140.
        let m = 140.0 * FRAMING_MARGIN;
        let f = loaded.framing;
        assert!((f.x - (50.0 - m)).abs() < 1e-3 && (f.y - (60.0 - m)).abs() < 1e-3, "{f:?}");
        assert!((f.width - (100.0 + 2.0 * m)).abs() < 1e-3 && (f.height - (140.0 + 2.0 * m)).abs() < 1e-3);
        assert_eq!(loaded.gaze_origin, [100.0, 105.0]);
    }

    #[test]
    fn framing_stops_at_the_canvas_edge() {
        let mut model = small_model();
        // The face now reaches the canvas bottom (300) and left edge.
        model.parts[0].mesh.positions = vec![[0.0, 60.0], [150.0, 60.0], [0.0, 300.0], [150.0, 300.0]];
        let mut studio = Studio::new(Some(1));
        let f = studio.load(model, "bust").unwrap().framing;
        let m = 240.0 * FRAMING_MARGIN;
        assert_eq!((f.x, f.y + f.height), (0.0, 300.0), "{f:?}");
        assert!((f.y - (60.0 - m)).abs() < 1e-3 && (f.width - (150.0 + m)).abs() < 1e-3, "{f:?}");
    }

    #[test]
    fn a_model_without_visible_parts_frames_the_canvas() {
        let mut model = small_model();
        for part in &mut model.parts {
            part.opacity = 0.0;
        }
        let mut studio = Studio::new(Some(1));
        let loaded = studio.load(model, "hidden").unwrap();
        assert_eq!(loaded.framing, Rect { x: 0.0, y: 0.0, width: 200.0, height: 300.0 });
    }

    #[test]
    fn the_talk_envelope_stays_in_range_moves_and_pauses() {
        let samples: Vec<f32> = (0..2000).map(|i| talk_envelope(f64::from(i) / 200.0, 5.0)).collect();
        assert!(samples.iter().all(|v| (0.0..=1.0).contains(v)));
        assert!(samples.iter().any(|&v| v > 0.6), "opens wide");
        // Inside a phrase the mouth keeps opening and closing.
        let phrase = &samples[20..400];
        let crossings = phrase.windows(2).filter(|w| (w[0] < 0.3) != (w[1] < 0.3)).count();
        assert!(crossings >= 10, "only {crossings} crossings");
        // The pause after the first phrase (2.6 s .. 3.3 s) is closed.
        assert!(samples[540..640].iter().all(|&v| v < 1e-6));
        assert_eq!(talk_envelope(f64::NAN, 5.0), 0.0);
        assert!((0.0..=1.0).contains(&talk_envelope(1.3, f32::NAN)));
    }

    #[test]
    fn the_pointer_maps_to_a_gaze_with_y_up() {
        let g = gaze_from_pointer([150.0, 50.0], [100.0, 100.0], [100.0, 100.0]).unwrap();
        assert_eq!(g, [0.5, 0.5]);
        let far = gaze_from_pointer([-1000.0, 1000.0], [100.0, 100.0], [100.0, 100.0]).unwrap();
        assert_eq!(far, [-1.0, -1.0]);
        assert_eq!(gaze_from_pointer([1.0, 1.0], [0.0, 0.0], [0.0, 10.0]), None);
        assert_eq!(gaze_from_pointer([f32::NAN, 1.0], [0.0, 0.0], [10.0, 10.0]), None);
    }

    #[test]
    fn follow_mouse_drives_the_eyes_and_clears_when_switched_off() {
        let mut studio = Studio::new(Some(3));
        studio.load(small_model(), "small").unwrap();
        studio.follow_mouse = true;
        for _ in 0..120 {
            studio.step(1.0 / 60.0, Some([1.0, 0.0]));
        }
        let eye_x = |s: &Studio| s.loaded.as_ref().unwrap().puppet.params().get_id(param::EYE_BALL_X).unwrap();
        assert!(eye_x(&studio) > 0.9, "eyes follow the pointer: {}", eye_x(&studio));
        studio.follow_mouse = false;
        for _ in 0..240 {
            studio.step(1.0 / 60.0, Some([1.0, 0.0]));
        }
        assert!(eye_x(&studio) < 0.85, "the idle schedule takes the gaze back: {}", eye_x(&studio));
    }

    #[test]
    fn lip_sync_modes_drive_the_mouth() {
        let mut studio = Studio::new(Some(3));
        studio.idle_on_load = false;
        studio.load(small_model(), "small").unwrap();
        let mouth = |s: &Studio| s.loaded.as_ref().unwrap().puppet.params().get_id(param::MOUTH_OPEN).unwrap();
        studio.lip_sync = LipSync::Manual;
        studio.mouth_open = 0.75;
        studio.step(1.0 / 60.0, None);
        assert_eq!(mouth(&studio), 0.75);
        studio.lip_sync = LipSync::Talk;
        let opened = (0..120).map(|_| {
            studio.step(1.0 / 60.0, None);
            mouth(&studio)
        });
        assert!(opened.fold(0.0f32, f32::max) > 0.5);
        studio.lip_sync = LipSync::Off;
        studio.step(1.0 / 60.0, None);
        assert_eq!(mouth(&studio), 0.0);
        // A conversation's mouth is left as it set it.
        studio.lip_sync = LipSync::Live;
        studio.loaded.as_mut().unwrap().puppet.set_lip_sync(Some(0.4));
        studio.step(1.0 / 60.0, None);
        assert_eq!(mouth(&studio), 0.4);
        assert!(studio.animating());
    }

    #[test]
    fn repaints_while_animating_and_settles_two_seconds_after_a_change() {
        let mut studio = Studio::new(Some(1));
        assert!(!studio.wants_repaint(0.0), "nothing loaded, nothing changed");
        studio.idle_on_load = false;
        studio.load(small_model(), "small").unwrap();
        studio.touch(10.0);
        assert!(studio.wants_repaint(11.9));
        assert!(!studio.wants_repaint(12.1));
        studio.lip_sync = LipSync::Talk;
        assert!(studio.wants_repaint(100.0));
        studio.lip_sync = LipSync::Off;
        studio.loaded.as_mut().unwrap().puppet.set_idle_enabled(true);
        assert!(studio.wants_repaint(100.0));
    }

    #[test]
    fn seeds_differ_per_load_and_repeat_for_a_fixed_base() {
        let mut a = Seeds::new(42);
        let mut b = Seeds::new(42);
        let first = a.next();
        assert_ne!(first, a.next());
        assert_eq!(first, b.next());
        assert_ne!(Seeds::new(43).next(), first);
    }

    #[test]
    fn a_failed_load_keeps_the_running_model() {
        let mut studio = Studio::new(Some(1));
        studio.load(small_model(), "first").unwrap();
        let mut bad = small_model();
        bad.parts[0].mesh.indices.push(99);
        assert!(studio.load(bad, "bad").is_err());
        assert_eq!(studio.loaded.as_ref().unwrap().source, "first");
    }

    #[test]
    fn a_prepared_model_replaces_the_running_one_only_when_committed() {
        let mut studio = Studio::new(Some(1));
        studio.lip_sync = LipSync::Talk;
        studio.load(small_model(), "first").unwrap();
        let first = studio.loaded.as_ref().unwrap().generation;
        studio.step(0.5, None);
        let next = studio.prepare(small_model(), "second").unwrap();
        assert!(next.generation > first);
        assert_eq!(studio.loaded.as_ref().unwrap().source, "first", "still running");
        assert!(studio.talk_clock > 0.0, "the running model's talk clock is kept");
        studio.commit(next);
        assert_eq!(studio.loaded.as_ref().unwrap().source, "second");
        assert_eq!(studio.talk_clock, 0.0);
    }

    #[test]
    fn a_model_that_shows_nothing_is_noticed() {
        let mut studio = Studio::new(Some(1));
        assert!(!studio.shows_nothing(), "no model");
        studio.load(small_model(), "small").unwrap();
        assert!(!studio.shows_nothing());
        let mut hidden = small_model();
        for part in &mut hidden.parts {
            part.opacity = 0.0;
        }
        studio.load(hidden, "hidden").unwrap();
        assert!(studio.shows_nothing());
    }

    #[test]
    fn companion_sizes_keep_the_aspect_and_fit_the_monitor() {
        let area = Rect { x: 0.0, y: 0.0, width: 100.0, height: 200.0 };
        assert_eq!(fit_size(area, 400.0, None), [200.0, 400.0]);
        assert_eq!(fit_size(area, 400.0, Some([1000.0, 300.0])), [150.0, 300.0]);
        let flat = Rect { x: 0.0, y: 0.0, width: 0.0, height: 0.0 };
        assert_eq!(fit_size(flat, 300.0, None), [300.0, 300.0]);
        // An infinite side gives no aspect: square, not infinitely wide.
        let endless = Rect { x: 0.0, y: 0.0, width: f32::INFINITY, height: 10.0 };
        assert_eq!(fit_size(endless, 300.0, None), [300.0, 300.0]);
        let both = Rect { x: 0.0, y: 0.0, width: f32::INFINITY, height: f32::INFINITY };
        assert_eq!(fit_size(both, 300.0, Some([200.0, 200.0])), [200.0, 200.0]);
        // A ratio that overflows: 1e30 / 1e-30.
        let thin = Rect { x: 0.0, y: 0.0, width: 1e30, height: 1e-30 };
        assert_eq!(fit_size(thin, 300.0, None), [300.0, 300.0]);
    }
}
