//! Embed mode of the web player (`index.html?embed=1`): the page shows only
//! the puppet, and the page that embeds it in a same-origin `<iframe>`
//! drives it with `postMessage`. Everything here is pure (no browser, no
//! GPU, no egui), so it is tested natively; `web` carries the messages.
//!
//! Messages in are plain objects with a string field `vts`:
//!
//! - `{vts: "mouth", open: 0..1, form: -1..1, width: -1..1}` holds the
//!   mouth (`form` and `width` default to 0; values are clamped);
//!   `{vts: "mouth", open: null}` releases it, and so does half a second
//!   without a mouth message.
//! - `{vts: "expression", id: "smile"}` plays an expression, `id: null`
//!   stops it.
//! - `{vts: "check", on: true}` cycles the rig's check poses, `on: false`
//!   goes back to idle motion.
//! - `{vts: "idle", on: true | false}` turns idle motion on or off.
//! - `{vts: "model", url: "..."}` loads another model.
//!
//! Messages out: `{vts: "ready", name, expressions: [ids]}` after each
//! model loaded, `{vts: "error", message}` when a model fails to load or
//! an expression message names one the model lacks.

use serde_json::{Map, Value, json};
use vts_engine::Puppet;
use vts_model::param;
use vts_rig::profile::MOUTH_WIDTH;

use crate::poses::{Mode, Preview};
use crate::state::{LipSync, Studio};

/// Seconds without a `mouth` message after which the mouth is released:
/// the page went away, or its speech ended without saying so.
pub const MOUTH_TIMEOUT: f64 = 0.5;

/// How quickly the shown mouth follows the page's values, seconds: just
/// enough to hide the steps between messages, as `vts_live::PuppetDriver`.
const FOLLOW: f32 = 0.02;

/// The opening below which a released mouth is handed back.
const CLOSED: f32 = 0.01;

/// A mouth the page holds: `open` 0 closed .. 1 open, `form` −1 frown .. 1
/// smile over the expression's, `width` −1 pursed .. 1 wide
/// (`ParamMouthWidth`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Mouth {
    pub open: f32,
    pub form: f32,
    pub width: f32,
}

/// A message from the page that embeds the player.
#[derive(Debug, Clone, PartialEq)]
pub enum Message {
    /// Hold the mouth here; `None` releases it.
    Mouth(Option<Mouth>),
    /// Play this expression; `None` stops the one playing.
    Expression(Option<String>),
    /// Cycle the check poses (true), or go back to idle motion.
    Check(bool),
    /// Idle motion on or off.
    Idle(bool),
    /// Load the model at this URL.
    Model(String),
}

/// Reads a message from its JSON text (the browser's `JSON.stringify` of
/// the event's data). JSON has no NaN or infinity: `JSON.stringify` writes
/// them as `null`, so `open: NaN` releases the mouth like `open: null`.
///
/// # Errors
///
/// Why the message is not one of ours: not a JSON object, no string `vts`,
/// an unknown kind, or a field missing or of the wrong type.
pub fn parse(json: &str) -> Result<Message, String> {
    let value: Value = serde_json::from_str(json).map_err(|e| format!("not JSON: {e}"))?;
    let Value::Object(fields) = value else {
        return Err("not an object".to_owned());
    };
    let Some(Value::String(kind)) = fields.get("vts") else {
        return Err("no string field `vts`".to_owned());
    };
    match kind.as_str() {
        "mouth" => {
            let open = match fields.get("open") {
                Some(Value::Null) => return Ok(Message::Mouth(None)),
                Some(open) => number(open, "open")?,
                None => return Err("`mouth` without `open`".to_owned()),
            };
            let signed = |name: &str| match fields.get(name) {
                None | Some(Value::Null) => Ok(0.0),
                Some(value) => number(value, name).map(|v| v.clamp(-1.0, 1.0)),
            };
            Ok(Message::Mouth(Some(Mouth {
                open: open.clamp(0.0, 1.0),
                form: signed("form")?,
                width: signed("width")?,
            })))
        }
        "expression" => match fields.get("id") {
            Some(Value::Null) => Ok(Message::Expression(None)),
            Some(Value::String(id)) => Ok(Message::Expression(Some(id.clone()))),
            _ => Err("`expression` needs `id`, a string or null".to_owned()),
        },
        "check" => flag(&fields, "check").map(Message::Check),
        "idle" => flag(&fields, "idle").map(Message::Idle),
        "model" => match fields.get("url") {
            Some(Value::String(url)) if !url.trim().is_empty() => Ok(Message::Model(url.clone())),
            _ => Err("`model` needs `url`, a non-empty string".to_owned()),
        },
        other => Err(format!("unknown message kind {other:?}")),
    }
}

fn number(value: &Value, name: &str) -> Result<f32, String> {
    value.as_f64().map(|v| v as f32).ok_or_else(|| format!("`{name}` is not a number"))
}

/// The boolean `on` of a `kind` message.
fn flag(fields: &Map<String, Value>, kind: &str) -> Result<bool, String> {
    fields.get("on").and_then(Value::as_bool).ok_or_else(|| format!("`{kind}` needs `on`, true or false"))
}

/// `{vts: "ready", name, expressions}`: a model is loaded and shown.
pub fn ready<'a>(name: &str, expressions: impl IntoIterator<Item = &'a str>) -> Value {
    json!({ "vts": "ready", "name": name, "expressions": expressions.into_iter().collect::<Vec<_>>() })
}

/// `{vts: "error", message}`.
pub fn error(message: &str) -> Value {
    json!({ "vts": "error", "message": message })
}

/// The `bg` query parameter, six hex digits (`f4efe6`), as RGB.
pub fn parse_colour(text: &str) -> Option<[u8; 3]> {
    let text = text.trim();
    if text.len() != 6 || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let channel = |i: usize| u8::from_str_radix(&text[i..i + 2], 16).ok();
    Some([channel(0)?, channel(2)?, channel(4)?])
}

/// The mouth form shown while the page holds the mouth: its `form` within
/// what the expression's `form` leaves, so a smile keeps smiling while it
/// talks (as `vts_live::PuppetDriver`).
pub fn mouth_form(expression: f32, form: f32) -> f32 {
    let expression = expression.clamp(-1.0, 1.0);
    (expression + form * (1.0 - expression.abs())).clamp(-1.0, 1.0)
}

/// What a message asks of the app beyond the puppet.
#[derive(Debug, Clone, PartialEq)]
pub enum Reply {
    /// Load the model at this URL, as `?model=` does.
    Load(String),
    /// Tell the page this went wrong.
    Error(String),
}

/// The page's hold on the puppet: the mouth, the check pose cycle and
/// whether idle motion runs. It outlives models: a held mouth and the
/// cycle carry over to the next model loaded.
#[derive(Debug)]
pub struct Embed {
    mouth: MouthHold,
    checking: bool,
    preview: Preview,
    /// Idle motion when not cycling the check poses.
    idle: bool,
}

impl Default for Embed {
    fn default() -> Self {
        Self { mouth: MouthHold::default(), checking: false, preview: Preview::default(), idle: true }
    }
}

impl Embed {
    /// Carries out `message` at `now` (seconds, the frame clock); returns
    /// what the app has to do for it.
    pub fn handle(&mut self, message: Message, studio: &mut Studio, now: f64) -> Option<Reply> {
        let puppet = studio.loaded.as_mut().map(|l| &mut l.puppet);
        match message {
            Message::Mouth(mouth) => self.mouth.hold(mouth, now),
            Message::Expression(id) => return expression(puppet, id),
            Message::Check(on) => {
                if on && !self.checking {
                    self.preview.restart();
                } else if !on
                    && self.checking
                    && let Some(puppet) = puppet
                {
                    // Every base value back at rest, as the wizard's idle preview.
                    self.preview.apply(puppet, Mode::Idle, 0.0);
                    puppet.set_idle_enabled(self.idle);
                }
                self.checking = on;
            }
            Message::Idle(on) => {
                self.idle = on;
                studio.idle_on_load = on;
                if let Some(puppet) = puppet.filter(|_| !self.checking) {
                    puppet.set_idle_enabled(on);
                }
            }
            Message::Model(url) => return Some(Reply::Load(url)),
        }
        None
    }

    /// A new model is running: the check cycle starts from its first pose.
    pub fn loaded(&mut self) {
        self.preview.restart();
    }

    /// Moves the puppet for the frame `dt` seconds after the last, at
    /// `now`: the check pose, then the held mouth. Call before
    /// `Studio::step`. While the page holds the mouth, the lip-sync mode
    /// is [`LipSync::Live`], so nothing else moves it.
    pub fn drive(&mut self, studio: &mut Studio, now: f64, dt: f32) {
        let holding = match &mut studio.loaded {
            Some(loaded) => {
                if self.checking {
                    self.preview.apply(&mut loaded.puppet, Mode::Poses, dt);
                }
                self.mouth.apply(&mut loaded.puppet, now, dt)
            }
            None => {
                self.mouth.expire(now);
                false
            }
        };
        if holding {
            studio.lip_sync = LipSync::Live;
        } else if studio.lip_sync == LipSync::Live {
            studio.lip_sync = LipSync::Off;
        }
    }

    /// Whether the puppet moves without input for a reason the studio
    /// does not know: the check cycle (idle motion and a held mouth make
    /// `Studio::animating` true).
    pub fn animating(&self) -> bool {
        self.checking
    }
}

/// Plays expression `id` (`None` stops the one playing); an id the model
/// lacks, or no model, is an error for the page.
fn expression(puppet: Option<&mut Puppet>, id: Option<String>) -> Option<Reply> {
    let Some(puppet) = puppet else {
        return id.map(|id| Reply::Error(format!("no model is loaded to show the expression \"{id}\"")));
    };
    match id {
        None => {
            puppet.stop_expression();
            None
        }
        Some(id) if puppet.play_expression(&id) => None,
        Some(id) => Some(Reply::Error(format!("{} has no expression \"{id}\"", puppet.rig().model().name))),
    }
}

/// The held mouth, following the page's last values.
#[derive(Debug, Default)]
struct MouthHold {
    /// What the page last asked for; `None` once released or timed out.
    target: Option<Mouth>,
    /// When it asked (seconds, the frame clock).
    asked: f64,
    /// The mouth shown, a little behind the target.
    shown: Mouth,
    /// Whether the mouth is held (`set_lip_sync(Some)`).
    holding: bool,
}

impl MouthHold {
    fn hold(&mut self, mouth: Option<Mouth>, now: f64) {
        self.target = mouth;
        self.asked = now;
    }

    /// Lets go of a target the page has not renewed for [`MOUTH_TIMEOUT`].
    fn expire(&mut self, now: f64) {
        if self.target.is_some() && now - self.asked >= MOUTH_TIMEOUT {
            self.target = None;
        }
    }

    /// Moves the shown mouth towards the target and sets it on `puppet`, as
    /// `vts_live::PuppetDriver::apply` does with a mouth frame; a released
    /// mouth closes, then goes back to the expressions. Returns whether
    /// the mouth is held.
    fn apply(&mut self, puppet: &mut Puppet, now: f64, dt: f32) -> bool {
        self.expire(now);
        let target = self.target.unwrap_or_default();
        let follow = if dt.is_finite() && dt > 0.0 { 1.0 - (-dt / FOLLOW).exp() } else { 1.0 };
        self.shown.open += (target.open - self.shown.open) * follow;
        self.shown.form += (target.form - self.shown.form) * follow;
        self.shown.width += (target.width - self.shown.width) * follow;
        if self.target.is_none() && self.shown.open < CLOSED {
            if self.holding {
                puppet.set_lip_sync(None);
                puppet.set_mouth_form(None);
                puppet.set_param(MOUTH_WIDTH, 0.0);
                *self = Self { asked: self.asked, ..Self::default() };
            }
            return false;
        }
        self.holding = true;
        puppet.set_lip_sync(Some(self.shown.open.clamp(0.0, 1.0)));
        let mut scratch = puppet.base().clone();
        puppet.expressions().apply(&mut scratch);
        let expression = scratch.get_id(param::MOUTH_FORM).unwrap_or(0.0);
        puppet.set_mouth_form(Some(mouth_form(expression, self.shown.form)));
        puppet.set_param(MOUTH_WIDTH, self.shown.width.clamp(-1.0, 1.0));
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::tests::small_model;

    fn mouth(open: f32, form: f32, width: f32) -> Message {
        Message::Mouth(Some(Mouth { open, form, width }))
    }

    #[test]
    fn parses_each_message() {
        assert_eq!(parse(r#"{"vts":"mouth","open":0.5,"form":-0.25,"width":0.75}"#), Ok(mouth(0.5, -0.25, 0.75)));
        assert_eq!(parse(r#"{"vts":"mouth","open":1}"#), Ok(mouth(1.0, 0.0, 0.0)), "form and width default to 0");
        assert_eq!(parse(r#"{"vts":"mouth","open":0.2,"form":null}"#), Ok(mouth(0.2, 0.0, 0.0)));
        assert_eq!(parse(r#"{"vts":"mouth","open":null}"#), Ok(Message::Mouth(None)));
        assert_eq!(parse(r#"{"vts":"mouth","open":null,"form":"x"}"#), Ok(Message::Mouth(None)));
        assert_eq!(parse(r#"{"vts":"expression","id":"smile"}"#), Ok(Message::Expression(Some("smile".into()))));
        assert_eq!(parse(r#"{"vts":"expression","id":null}"#), Ok(Message::Expression(None)));
        assert_eq!(parse(r#"{"vts":"check","on":true}"#), Ok(Message::Check(true)));
        assert_eq!(parse(r#"{"vts":"check","on":false}"#), Ok(Message::Check(false)));
        assert_eq!(parse(r#"{"vts":"idle","on":false}"#), Ok(Message::Idle(false)));
        assert_eq!(
            parse(r#"{"vts":"model","url":"/c/x/model.vts.json"}"#),
            Ok(Message::Model("/c/x/model.vts.json".into()))
        );
        assert_eq!(
            parse(r#"{"vts":"idle","on":true,"extra":[1,2]}"#),
            Ok(Message::Idle(true)),
            "extra fields are fine"
        );
    }

    #[test]
    fn clamps_the_mouth() {
        assert_eq!(parse(r#"{"vts":"mouth","open":3,"form":-7,"width":2}"#), Ok(mouth(1.0, -1.0, 1.0)));
        assert_eq!(parse(r#"{"vts":"mouth","open":-1,"form":1e300,"width":-1e300}"#), Ok(mouth(0.0, 1.0, -1.0)));
    }

    #[test]
    fn refuses_malformed_messages() {
        for text in [
            "",
            "not json",
            "\"mouth\"",
            "42",
            "null",
            "[]",
            r#"{"open":1}"#,
            r#"{"vts":1}"#,
            r#"{"vts":"dance"}"#,
            r#"{"vts":"mouth"}"#,
            r#"{"vts":"mouth","open":"0.5"}"#,
            r#"{"vts":"mouth","open":true}"#,
            r#"{"vts":"mouth","open":0.5,"form":"wide"}"#,
            r#"{"vts":"mouth","open":0.5,"width":[]}"#,
            r#"{"vts":"expression"}"#,
            r#"{"vts":"expression","id":3}"#,
            r#"{"vts":"check"}"#,
            r#"{"vts":"check","on":1}"#,
            r#"{"vts":"idle","on":"true"}"#,
            r#"{"vts":"model"}"#,
            r#"{"vts":"model","url":"  "}"#,
            r#"{"vts":"model","url":null}"#,
        ] {
            assert!(parse(text).is_err(), "{text:?} parsed as {:?}", parse(text));
        }
    }

    #[test]
    fn writes_ready_and_error() {
        let ready = ready("Kemo", ["smile", "sad"]);
        assert_eq!(ready.to_string(), r#"{"expressions":["smile","sad"],"name":"Kemo","vts":"ready"}"#);
        assert_eq!(error("no \"x\"").to_string(), r#"{"message":"no \"x\"","vts":"error"}"#);
    }

    #[test]
    fn reads_the_background_colour() {
        assert_eq!(parse_colour("f4efe6"), Some([0xf4, 0xef, 0xe6]));
        assert_eq!(parse_colour("00FF7a"), Some([0, 255, 0x7a]));
        for bad in ["", "fff", "#f4efe6", "f4efe", "f4efe6a", "g4efe6", "+4efe6", "f4 efe6"] {
            assert_eq!(parse_colour(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn the_mouth_form_shapes_within_what_the_expression_leaves() {
        assert_eq!(mouth_form(0.0, 0.5), 0.5);
        assert_eq!(mouth_form(1.0, -1.0), 1.0, "a full smile keeps smiling");
        assert_eq!(mouth_form(0.5, 1.0), 1.0);
        assert_eq!(mouth_form(0.5, -1.0), 0.0);
        assert_eq!(mouth_form(-0.5, 0.5), -0.25);
        assert_eq!(mouth_form(3.0, 0.0), 1.0, "clamped");
    }

    /// The small model, idle off, with the rigger's mouth width parameter.
    fn studio() -> Studio {
        let mut model = small_model();
        model.parameters.push(vts_model::Parameter {
            id: MOUTH_WIDTH.into(),
            name: String::new(),
            min: -1.0,
            max: 1.0,
            default: 0.0,
        });
        let mut studio = Studio::new(Some(1));
        studio.idle_on_load = false;
        studio.load(model, "small").unwrap();
        studio
    }

    fn live(studio: &Studio, id: &str) -> f32 {
        studio.loaded.as_ref().unwrap().puppet.params().get_id(id).unwrap()
    }

    /// Runs frames of `dt` from `*now` for `seconds`, driving as the app
    /// does.
    fn run(embed: &mut Embed, studio: &mut Studio, now: &mut f64, seconds: f64, dt: f32) {
        let end = *now + seconds;
        while *now < end - 1e-9 {
            *now += f64::from(dt);
            embed.drive(studio, *now, dt);
            studio.step(dt, None);
        }
    }

    #[test]
    fn a_held_mouth_follows_and_is_released_on_null_or_after_half_a_second() {
        let mut studio = studio();
        let mut embed = Embed::default();
        let dt = 1.0 / 60.0;
        let mut now = 0.0;
        assert_eq!(
            embed.handle(Message::Mouth(Some(Mouth { open: 0.8, form: 0.5, width: -0.5 })), &mut studio, now),
            None
        );
        // One frame in, the mouth has moved most of the way (20 ms follow).
        run(&mut embed, &mut studio, &mut now, dt.into(), dt);
        let first = live(&studio, param::MOUTH_OPEN);
        assert!((0.4..0.8).contains(&first), "{first}");
        assert_eq!(studio.lip_sync, LipSync::Live, "nothing else moves the mouth");
        run(&mut embed, &mut studio, &mut now, 0.2, dt);
        assert!((live(&studio, param::MOUTH_OPEN) - 0.8).abs() < 1e-3);
        assert!((live(&studio, param::MOUTH_FORM) - 0.5).abs() < 1e-3);
        assert!((live(&studio, MOUTH_WIDTH) + 0.5).abs() < 1e-3);

        // Renewed in time, it stays; then the messages stop.
        embed.handle(Message::Mouth(Some(Mouth { open: 0.6, form: 0.0, width: 0.0 })), &mut studio, now);
        run(&mut embed, &mut studio, &mut now, 0.45, dt);
        assert!((live(&studio, param::MOUTH_OPEN) - 0.6).abs() < 1e-3, "held for 0.45 s");
        run(&mut embed, &mut studio, &mut now, 0.25, dt);
        assert_eq!(live(&studio, param::MOUTH_OPEN), 0.0, "released 0.5 s after the last message");
        assert_eq!(live(&studio, MOUTH_WIDTH), 0.0);
        assert_eq!(studio.lip_sync, LipSync::Off);

        // `open: null` releases at once (after the mouth closes, ~0.1 s).
        embed.handle(Message::Mouth(Some(Mouth { open: 1.0, form: 0.0, width: 0.0 })), &mut studio, now);
        run(&mut embed, &mut studio, &mut now, 0.1, dt);
        assert!(live(&studio, param::MOUTH_OPEN) > 0.99);
        embed.handle(Message::Mouth(None), &mut studio, now);
        run(&mut embed, &mut studio, &mut now, 0.15, dt);
        assert_eq!(live(&studio, param::MOUTH_OPEN), 0.0);
        assert_eq!(studio.lip_sync, LipSync::Off);
        assert!(!embed.mouth.holding && embed.mouth.target.is_none());
        // The mouth form is the expressions' again.
        embed.handle(Message::Expression(Some("smile".into())), &mut studio, now);
        run(&mut embed, &mut studio, &mut now, 0.1, dt);
        assert_eq!(live(&studio, param::MOUTH_FORM), 1.0);
    }

    #[test]
    fn a_held_mouth_talks_within_the_expression() {
        let mut studio = studio();
        let mut embed = Embed::default();
        let mut now = 0.0;
        assert_eq!(embed.handle(Message::Expression(Some("smile".into())), &mut studio, now), None);
        embed.handle(Message::Mouth(Some(Mouth { open: 0.5, form: -1.0, width: 0.0 })), &mut studio, now);
        run(&mut embed, &mut studio, &mut now, 0.2, 1.0 / 60.0);
        assert_eq!(live(&studio, param::MOUTH_FORM), 1.0, "the smile (form 1) leaves no room");
        assert!((live(&studio, param::MOUTH_OPEN) - 0.5).abs() < 1e-3);
    }

    #[test]
    fn the_timeout_holds_without_a_model_too() {
        let mut studio = Studio::new(Some(1));
        let mut embed = Embed::default();
        embed.handle(Message::Mouth(Some(Mouth { open: 1.0, form: 0.0, width: 0.0 })), &mut studio, 1.0);
        embed.drive(&mut studio, 1.4, 0.1);
        assert!(embed.mouth.target.is_some());
        embed.drive(&mut studio, 1.5, 0.1);
        assert!(embed.mouth.target.is_none());
    }

    #[test]
    fn expressions_play_stop_and_report_missing_ids() {
        let mut studio = studio();
        let mut embed = Embed::default();
        let current = |s: &Studio| s.loaded.as_ref().unwrap().puppet.expressions().current().map(str::to_owned);
        assert_eq!(embed.handle(Message::Expression(Some("smile".into())), &mut studio, 0.0), None);
        assert_eq!(current(&studio).as_deref(), Some("smile"));
        let missing = embed.handle(Message::Expression(Some("laugh".into())), &mut studio, 0.0);
        assert_eq!(missing, Some(Reply::Error("small has no expression \"laugh\"".into())));
        assert_eq!(current(&studio).as_deref(), Some("smile"), "an unknown id changes nothing");
        assert_eq!(embed.handle(Message::Expression(None), &mut studio, 0.0), None);
        assert_eq!(current(&studio), None);

        let mut empty = Studio::new(Some(1));
        assert!(matches!(
            embed.handle(Message::Expression(Some("smile".into())), &mut empty, 0.0),
            Some(Reply::Error(_))
        ));
        assert_eq!(embed.handle(Message::Expression(None), &mut empty, 0.0), None);
    }

    #[test]
    fn check_cycles_the_poses_without_idle_and_returns_to_idle_motion() {
        let mut studio = studio();
        studio.loaded.as_mut().unwrap().puppet.set_idle_enabled(true);
        let mut embed = Embed::default();
        let mut now = 0.0;
        embed.handle(Message::Check(true), &mut studio, now);
        assert!(embed.animating());
        let mut opened = 0.0f32;
        let mut turned = 0.0f32;
        for _ in 0..(5.0 * 1.6 * 60.0) as usize {
            run(&mut embed, &mut studio, &mut now, 1.0 / 60.0, 1.0 / 60.0);
            opened = opened.max(live(&studio, param::MOUTH_OPEN));
            turned = turned.min(live(&studio, param::ANGLE_X));
        }
        assert!(!studio.loaded.as_ref().unwrap().puppet.idle_enabled(), "idle is off while cycling");
        assert!(opened > 0.99 && turned < -29.0, "the mouth opened ({opened}) and the head turned ({turned})");

        embed.handle(Message::Check(false), &mut studio, now);
        assert!(!embed.animating());
        let puppet = &studio.loaded.as_ref().unwrap().puppet;
        assert!(puppet.idle_enabled(), "back to idle motion");
        assert_eq!(puppet.base().get_id(param::ANGLE_X), Some(0.0), "the pose is gone");

        // Idle off sticks, also across the cycle.
        embed.handle(Message::Idle(false), &mut studio, now);
        assert!(!studio.loaded.as_ref().unwrap().puppet.idle_enabled());
        assert!(!studio.idle_on_load, "and the next model starts without it");
        embed.handle(Message::Check(true), &mut studio, now);
        run(&mut embed, &mut studio, &mut now, 0.5, 1.0 / 60.0);
        embed.handle(Message::Check(false), &mut studio, now);
        assert!(!studio.loaded.as_ref().unwrap().puppet.idle_enabled());
        embed.handle(Message::Idle(true), &mut studio, now);
        assert!(studio.loaded.as_ref().unwrap().puppet.idle_enabled());
    }

    #[test]
    fn a_model_message_asks_the_app_to_load() {
        let mut studio = Studio::new(Some(1));
        let reply = Embed::default().handle(Message::Model("m.vts.json".into()), &mut studio, 0.0);
        assert_eq!(reply, Some(Reply::Load("m.vts.json".into())));
    }

    /// The page's hold outlives a model: the next one keeps cycling (from
    /// its first pose) and keeps the held mouth.
    #[test]
    fn a_new_model_keeps_the_cycle_and_the_mouth() {
        let mut studio = studio();
        let mut embed = Embed::default();
        let dt = 1.0 / 60.0;
        let mut now = 0.0;
        embed.handle(Message::Check(true), &mut studio, now);
        embed.handle(Message::Mouth(Some(Mouth { open: 0.7, form: 0.0, width: 0.0 })), &mut studio, now);
        // Halfway through "head turn left", after "neutral", "mouth open"
        // and "smile".
        run(&mut embed, &mut studio, &mut now, 5.6, dt);
        assert_ne!(studio.loaded.as_ref().unwrap().puppet.base().get_id(param::ANGLE_X), Some(0.0));
        studio.load(small_model(), "next").unwrap();
        embed.loaded();
        embed.handle(Message::Mouth(Some(Mouth { open: 0.7, form: 0.0, width: 0.0 })), &mut studio, now);
        run(&mut embed, &mut studio, &mut now, 0.2, dt);
        let puppet = &studio.loaded.as_ref().unwrap().puppet;
        assert_eq!(puppet.base().get_id(param::ANGLE_X), Some(0.0), "back at the first pose, neutral");
        assert!(!puppet.idle_enabled(), "still cycling");
        assert!((live(&studio, param::MOUTH_OPEN) - 0.7).abs() < 1e-3, "the mouth is still held");
        assert_eq!(studio.lip_sync, LipSync::Live);
    }
}
