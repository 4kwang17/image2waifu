//! What the puppet does, scheduled on the playback clock: mouth frames from
//! the lip-sync analysis and expression changes where the sentences that
//! carry them start. The conductor writes [`Cues`] as the speech arrives;
//! the UI thread reads them each frame at the position being heard and
//! moves the puppet with a [`PuppetDriver`].

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard};

use vts_engine::Puppet;
use vts_model::param;
use vts_persona::Emotion;
use vts_rig::profile::MOUTH_WIDTH;

use crate::lipsync::MouthFrame;

/// An expression change at a playout position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cue {
    /// Show this emotion; neutral stops the expression.
    Expression(Emotion),
    /// The speech ended or was cut: the face eases back to rest.
    Rest,
}

/// The scheduled mouth frames and expression changes.
#[derive(Debug, Default)]
pub struct Cues {
    frames: VecDeque<MouthFrame>,
    /// Expression changes: position, cue, and the turn it is for.
    events: VecDeque<(u64, Cue, u64)>,
    /// Samples per frame (frames end at the next frame or after one hop).
    hop: u64,
    /// The turn the cues pushed now are for (0: none yet).
    turn: u64,
}

/// [`Cues`] shared between the conductor and the UI thread.
pub type SharedCues = Arc<Mutex<Cues>>;

/// Locks shared cues (a panic elsewhere does not lose them).
pub fn lock(cues: &SharedCues) -> MutexGuard<'_, Cues> {
    cues.lock().unwrap_or_else(|e| e.into_inner())
}

/// What is due at the position heard.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Due {
    /// The mouth at that position (between two frames, interpolated);
    /// `None` when no frame covers it (silence, or the speech ran out).
    pub mouth: Option<MouthFrame>,
    /// Expression changes that came due, in order.
    pub cues: Vec<Cue>,
    /// The turn each of `cues` is for (0: none), in the same order: a cut's
    /// rest belongs to the reply it cut, even when it comes due after the
    /// next turn began.
    pub turns: Vec<u64>,
}

impl Cues {
    pub fn new(hop: usize) -> Self {
        Self { frames: VecDeque::new(), events: VecDeque::new(), hop: hop.max(1) as u64, turn: 0 }
    }

    /// The cues pushed from now on are for `turn`.
    pub fn begin(&mut self, turn: u64) {
        self.turn = turn;
    }

    pub fn shared(hop: usize) -> SharedCues {
        Arc::new(Mutex::new(Self::new(hop)))
    }

    /// Adds frames after those scheduled (in position order).
    pub fn push_frames(&mut self, frames: impl IntoIterator<Item = MouthFrame>) {
        self.frames.extend(frames);
    }

    /// Schedules `cue` at position `at` (after the cues already there).
    pub fn push(&mut self, at: u64, cue: Cue) {
        let index = self.events.partition_point(|(pos, _, _)| *pos <= at);
        self.events.insert(index, (at, cue, self.turn));
    }

    /// Drops everything scheduled after `at` (a cut) and schedules
    /// [`Cue::Rest`] there.
    pub fn cut(&mut self, at: u64) {
        self.frames.retain(|f| f.pos < at);
        self.events.retain(|(pos, _, _)| *pos <= at);
        self.push(at, Cue::Rest);
    }

    /// Drops what lies wholly before `pos` (long heard): with no UI taking
    /// the cues (a terminal chat, a window not drawn), they would pile up.
    /// Of the expression changes dropped, the last stays (at `pos`): the
    /// face a UI shows when it draws again is the one they left.
    pub fn forget_before(&mut self, pos: u64) {
        while self.frames.len() > 1 && self.frames[1].pos <= pos {
            self.frames.pop_front();
        }
        let mut last = None;
        while self.events.front().is_some_and(|(at, _, _)| *at < pos) {
            last = self.events.pop_front();
        }
        if let Some((_, cue, turn)) = last {
            self.events.push_front((pos, cue, turn));
        }
    }

    /// Whether nothing is scheduled.
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty() && self.events.is_empty()
    }

    /// Frames still scheduled (for tests and checks).
    pub fn frames(&self) -> impl Iterator<Item = &MouthFrame> {
        self.frames.iter()
    }

    /// What is due at position `heard`: the cues at or before it (taken),
    /// and the mouth there. Frames that ended before it are dropped.
    pub fn advance(&mut self, heard: u64) -> Due {
        let (mut cues, mut turns) = (Vec::new(), Vec::new());
        while self.events.front().is_some_and(|(pos, _, _)| *pos <= heard) {
            if let Some((_, cue, turn)) = self.events.pop_front() {
                cues.push(cue);
                turns.push(turn);
            }
        }
        // Drop frames whose successor starts at or before `heard`.
        while self.frames.len() > 1 && self.frames[1].pos <= heard {
            self.frames.pop_front();
        }
        let mouth = match (self.frames.front(), self.frames.get(1)) {
            (Some(frame), next) if frame.pos <= heard => {
                let end = next.map_or(frame.pos + self.hop, |n| n.pos.min(frame.pos + self.hop));
                if heard < end {
                    let t = (heard - frame.pos) as f32 / (end - frame.pos).max(1) as f32;
                    // Towards the next frame only when it follows on.
                    Some(match next {
                        Some(next) if next.pos == end => frame.lerp(next, t),
                        _ => *frame,
                    })
                } else {
                    self.frames.pop_front();
                    None
                }
            }
            _ => None,
        };
        Due { mouth, cues, turns }
    }
}

/// How quickly the shown mouth follows the frames between UI frames,
/// seconds: just enough to hide a frame step at a high refresh rate.
const FOLLOW: f32 = 0.02;

/// Moves a puppet from due cues: the mouth (`set_lip_sync`, the vowel's
/// form over the expression's, `ParamMouthWidth`) and the expressions,
/// falling back for those the model lacks (`Emotion::fallback`). Blinking,
/// breath and the idle motion keep running underneath.
#[derive(Debug, Clone, Default)]
pub struct PuppetDriver {
    open: f32,
    form: f32,
    width: f32,
    /// Whether the driver holds the mouth (`set_lip_sync(Some)`).
    holding: bool,
    /// The emotion shown, as asked for (before any fallback).
    emotion: Option<Emotion>,
}

impl PuppetDriver {
    pub fn new() -> Self {
        Self::default()
    }

    /// The emotion the speech last asked for (`None`: none yet, or rest).
    pub fn emotion(&self) -> Option<Emotion> {
        self.emotion
    }

    /// Whether the driver is moving the mouth.
    pub fn speaking(&self) -> bool {
        self.holding
    }

    /// Applies what is due at `heard` to `puppet`, `dt` seconds after the
    /// last call. Call every frame before `Puppet::update`.
    pub fn drive(&mut self, puppet: &mut Puppet, cues: &SharedCues, heard: u64, dt: f32) {
        let due = lock(cues).advance(heard);
        self.apply(puppet, due, dt);
    }

    /// [`drive`](Self::drive) with what is due already taken.
    pub fn apply(&mut self, puppet: &mut Puppet, due: Due, dt: f32) {
        for cue in due.cues {
            match cue {
                Cue::Expression(emotion) => self.show(puppet, emotion),
                Cue::Rest => {
                    if self.emotion.is_some() {
                        puppet.stop_expression();
                    }
                    self.emotion = None;
                }
            }
        }
        let target = due.mouth.map_or([0.0; 3], |m| [m.open, m.form, m.width]);
        let follow = if dt.is_finite() && dt > 0.0 { 1.0 - (-dt / FOLLOW).exp() } else { 1.0 };
        self.open += (target[0] - self.open) * follow;
        self.form += (target[1] - self.form) * follow;
        self.width += (target[2] - self.width) * follow;
        if due.mouth.is_none() && self.open < 0.01 {
            if self.holding {
                self.release_mouth(puppet);
            }
            return;
        }
        self.holding = true;
        puppet.set_lip_sync(Some(self.open.clamp(0.0, 1.0)));
        // The vowel shapes the mouth within what the expression leaves: a
        // smile keeps smiling while it talks.
        let mut scratch = puppet.base().clone();
        puppet.expressions().apply(&mut scratch);
        let expression = scratch.get_id(param::MOUTH_FORM).unwrap_or(0.0).clamp(-1.0, 1.0);
        let form = expression + self.form * (1.0 - expression.abs());
        puppet.set_mouth_form(Some(form.clamp(-1.0, 1.0)));
        puppet.set_param(MOUTH_WIDTH, self.width.clamp(-1.0, 1.0));
    }

    fn show(&mut self, puppet: &mut Puppet, emotion: Emotion) {
        self.emotion = Some(emotion);
        let mut shown = emotion;
        loop {
            match shown.expression_id() {
                None => {
                    puppet.stop_expression();
                    return;
                }
                Some(id) if puppet.play_expression(id) => return,
                Some(_) => shown = shown.fallback(),
            }
        }
    }

    fn release_mouth(&mut self, puppet: &mut Puppet) {
        puppet.set_lip_sync(None);
        puppet.set_mouth_form(None);
        puppet.set_param(MOUTH_WIDTH, 0.0);
        self.holding = false;
        self.open = 0.0;
        self.form = 0.0;
        self.width = 0.0;
    }

    /// Hands the puppet back: the mouth to the expressions, the
    /// expression stopped.
    pub fn release(&mut self, puppet: &mut Puppet) {
        self.release_mouth(puppet);
        if self.emotion.take().is_some() {
            puppet.stop_expression();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lipsync::VOWEL_COUNT;

    fn frame(pos: u64, open: f32) -> MouthFrame {
        MouthFrame { pos, open, form: 0.0, width: 0.0, level: open, weights: [0.0; VOWEL_COUNT] }
    }

    #[test]
    fn cues_come_due_at_the_position_heard() {
        let mut cues = Cues::new(10);
        cues.push_frames([frame(0, 0.0), frame(10, 1.0), frame(20, 0.5)]);
        cues.push(10, Cue::Expression(Emotion::Smile));
        cues.push(30, Cue::Rest);
        let due = cues.advance(5);
        assert!(due.cues.is_empty());
        assert_eq!(due.mouth.unwrap().open, 0.5, "halfway to the next frame");
        let due = cues.advance(10);
        assert_eq!(due.cues, [Cue::Expression(Emotion::Smile)]);
        assert_eq!(due.mouth.unwrap().open, 1.0);
        assert!(cues.advance(12).cues.is_empty(), "taken once");
        // The last frame lasts one hop, then nothing covers the position.
        assert_eq!(cues.advance(25).mouth.unwrap().open, 0.5);
        let due = cues.advance(30);
        assert_eq!((due.mouth, due.cues), (None, vec![Cue::Rest]));
        assert!(cues.is_empty());
    }

    #[test]
    fn a_cut_drops_what_was_not_heard_and_rests() {
        let mut cues = Cues::new(10);
        cues.push_frames((0..10).map(|i| frame(i * 10, 1.0)));
        cues.push(50, Cue::Expression(Emotion::Sad));
        cues.push(0, Cue::Expression(Emotion::Smile));
        cues.cut(25);
        assert_eq!(cues.frames().count(), 3);
        let due = cues.advance(25);
        assert_eq!(due.cues, [Cue::Expression(Emotion::Smile), Cue::Rest]);
        assert!(cues.advance(1000).cues.is_empty(), "the sad face was never heard");
        // Long-heard cues are forgotten; the frame covering the position
        // stays, and so does the face they left.
        let mut cues = Cues::new(10);
        cues.push_frames((0..10).map(|i| frame(i * 10, 1.0)));
        cues.push(5, Cue::Expression(Emotion::Smile));
        cues.push(60, Cue::Rest);
        cues.forget_before(55);
        assert_eq!(cues.frames().next().unwrap().pos, 50);
        assert_eq!(cues.advance(60).cues, [Cue::Expression(Emotion::Smile), Cue::Rest]);
    }

    /// A window that stops drawing for a while (minimised) finds the face
    /// the speech left when it draws again: a rest that came due unseen is
    /// not lost, so the expression does not stay on.
    #[test]
    fn forgotten_cues_leave_the_last_face() {
        let mut cues = Cues::new(10);
        cues.begin(3);
        cues.push(0, Cue::Expression(Emotion::Smile));
        cues.push(20, Cue::Expression(Emotion::Sad));
        cues.push(40, Cue::Rest);
        cues.forget_before(100);
        let due = cues.advance(100);
        assert_eq!((due.cues, due.turns), (vec![Cue::Rest], vec![3]));
    }

    #[test]
    fn cues_say_which_turn_they_are_for() {
        let mut cues = Cues::new(10);
        cues.begin(1);
        cues.push(0, Cue::Expression(Emotion::Smile));
        // The next turn cuts the first: the rest at the cut is the first's.
        cues.cut(30);
        cues.begin(2);
        cues.push(30, Cue::Expression(Emotion::Sad));
        let due = cues.advance(30);
        assert_eq!(due.cues, [Cue::Expression(Emotion::Smile), Cue::Rest, Cue::Expression(Emotion::Sad)]);
        assert_eq!(due.turns, [1, 1, 2]);
    }
}
