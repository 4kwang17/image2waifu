//! Voice activity and turns (`docs/design/stt.md`, "Turn detection").
//!
//! [`Vad`] scores 20 ms frames of 16 kHz audio: the level (dBFS, after an
//! 80 Hz high-pass that removes hum and handling noise) against a noise
//! floor that follows the room, a low percentile of the last few seconds of
//! background levels. A frame starts speech when it is `start_margin_db`
//! above the floor (and above an absolute minimum), and keeps it while it
//! is `keep_margin_db` above (hysteresis). Background is every frame
//! outside speech and the quiet frames inside it; a sound that never
//! pauses (a fan switched on) runs into the utterance length limit, and the
//! cut utterance's levels then become background too.
//!
//! [`Segmenter`] turns frames into utterances. Continuous mode: speech
//! starts after `onset_ms` of loud frames, the utterance keeps
//! `pre_roll_ms` of audio from before the onset (so the first consonant is
//! not cut), and the turn ends after `end_silence_ms` of quiet; an
//! utterance with less than `min_speech_ms` of speech is discarded (a
//! cough, a click, a door). Push-to-talk mode: the utterance is what lies
//! between press and release, with the same pre-roll and a short tail, and
//! once the floor rests on half a second of background, speech is judged
//! against it alone (the press says someone speaks; a quiet microphone is
//! not ignored). Either way, while the segmenter is *gated* (muted, or the
//! character is speaking: half-duplex) nothing starts, speech in progress
//! is dropped, and the gated frames neither move the noise floor nor stay
//! in the pre-roll.
//!
//! Samples that are not numbers (NaN, infinite) are taken as silence.
//!
//! The structure (pre-roll, minimum speech, end-of-turn silence, speech
//! start and cancel events) follows AIRI's VAD
//! (`packages/stage-ui/src/workers/vad/vad.ts`, MIT) with an energy
//! detector in place of Silero.

use std::collections::VecDeque;

use crate::SAMPLE_RATE;

/// Samples per frame (20 ms).
pub const FRAME: usize = SAMPLE_RATE as usize / 50;
const FRAME_SECS: f64 = FRAME as f64 / SAMPLE_RATE as f64;

/// Detector and segmenter settings. Times in milliseconds.
#[derive(Debug, Clone, PartialEq)]
pub struct VadConfig {
    /// Above the floor by this much, a frame can start speech.
    pub start_margin_db: f32,
    /// Above the floor by this much, a frame keeps speech going.
    pub keep_margin_db: f32,
    /// Quieter frames are never speech (dBFS), whatever the floor.
    pub min_level_db: f32,
    /// Seconds of levels the noise floor is taken over.
    pub floor_window_secs: f32,
    /// The percentile of those levels that is the floor.
    pub floor_percentile: f32,
    /// The floor before any audio (dBFS).
    pub initial_floor_db: f32,
    /// Loud frames in a row that confirm speech.
    pub onset_ms: u32,
    /// Quiet that ends a turn.
    pub end_silence_ms: u32,
    /// Less speech than this in an utterance is discarded.
    pub min_speech_ms: u32,
    /// Audio kept from before the onset (or the push-to-talk press).
    pub pre_roll_ms: u32,
    /// Quiet kept after the last speech (or the release).
    pub tail_ms: u32,
    /// An utterance this long is cut and a new one begins (Whisper hears at
    /// most 30 s at a time).
    pub max_utterance_secs: f32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            start_margin_db: 12.0,
            keep_margin_db: 7.0,
            min_level_db: -55.0,
            floor_window_secs: 5.0,
            floor_percentile: 0.1,
            initial_floor_db: -70.0,
            onset_ms: 60,
            end_silence_ms: 600,
            min_speech_ms: 200,
            pre_roll_ms: 300,
            tail_ms: 200,
            max_utterance_secs: 28.0,
        }
    }
}

fn frames(ms: u32) -> usize {
    (ms as usize).div_ceil(20)
}

fn samples_of(ms: u32) -> u64 {
    u64::from(ms) * u64::from(SAMPLE_RATE) / 1000
}

fn secs(index: u64) -> f64 {
    index as f64 / f64::from(SAMPLE_RATE)
}

/// What the detector says about one frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frame {
    /// Level in dBFS (a full-scale sine is -3).
    pub level_db: f32,
    /// The noise floor the frame was judged against.
    pub floor_db: f32,
    /// Loud enough to start speech.
    pub starts: bool,
    /// Loud enough to keep speech going.
    pub keeps: bool,
}

/// The frame-level detector.
#[derive(Debug, Clone)]
pub struct Vad {
    cfg: VadConfig,
    /// High-pass state.
    prev_in: f32,
    prev_out: f32,
    levels: VecDeque<f32>,
    scratch: Vec<f32>,
}

impl Vad {
    pub fn new(cfg: VadConfig) -> Self {
        Self { cfg, prev_in: 0.0, prev_out: 0.0, levels: VecDeque::new(), scratch: Vec::new() }
    }

    pub fn config(&self) -> &VadConfig {
        &self.cfg
    }

    /// The current noise floor (dBFS).
    pub fn floor_db(&mut self) -> f32 {
        if self.levels.is_empty() {
            return self.cfg.initial_floor_db;
        }
        self.scratch.clear();
        self.scratch.extend(self.levels.iter().copied());
        let k = ((self.scratch.len() - 1) as f32 * self.cfg.floor_percentile.clamp(0.0, 1.0)).round() as usize;
        *self.scratch.select_nth_unstable_by(k, f32::total_cmp).1
    }

    /// Scores one frame ([`FRAME`] samples) against the current floor. A
    /// sample that is not a number counts as silence (one bad sample must
    /// not poison the filter's state for good).
    pub fn score(&mut self, samples: &[f32]) -> Frame {
        // One-pole high-pass at 80 Hz.
        let a = 1.0 / (1.0 + 2.0 * std::f32::consts::PI * 80.0 / SAMPLE_RATE as f32);
        let mut energy = 0f64;
        for &x in samples {
            let x = if x.is_finite() { x } else { 0.0 };
            let mut y = a * (self.prev_out + x - self.prev_in);
            if !y.is_finite() {
                y = 0.0;
            }
            self.prev_in = x;
            self.prev_out = y;
            energy += f64::from(y) * f64::from(y);
        }
        let rms = (energy / samples.len().max(1) as f64).sqrt();
        let level_db = (20.0 * (rms + 1e-10).log10()) as f32;
        let floor_db = self.floor_db();
        let loud = level_db > self.cfg.min_level_db;
        Frame {
            level_db,
            floor_db,
            starts: loud && level_db > floor_db + self.cfg.start_margin_db,
            keeps: loud && level_db > floor_db + self.cfg.keep_margin_db,
        }
    }

    /// Whether the floor rests on enough background (half a second) to be
    /// trusted without the absolute minimum.
    pub fn settled(&self) -> bool {
        self.levels.len() as f64 * FRAME_SECS >= 0.5
    }

    /// Takes a frame's level as background: it counts towards the floor.
    pub fn learn(&mut self, level_db: f32) {
        let cap = ((self.cfg.floor_window_secs / FRAME_SECS as f32) as usize).max(1);
        self.levels.push_back(level_db);
        while self.levels.len() > cap {
            self.levels.pop_front();
        }
    }
}

/// How utterances are delimited.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    /// The detector finds speech and the end of each turn.
    #[default]
    Continuous,
    /// The user holds a key: the utterance is what they say while it is
    /// down.
    PushToTalk,
}

/// An utterance the segmenter cut out.
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    /// 16 kHz audio, pre-roll and tail included.
    pub samples: Vec<f32>,
    /// Stream time of `samples[0]` (seconds).
    pub audio_start: f64,
    /// Where speech starts and ends (stream seconds): the onset and the
    /// end of the last loud frame (in push-to-talk, the press and release).
    pub start: f64,
    pub end: f64,
    /// Seconds of frames loud enough to keep speech going.
    pub speech_secs: f32,
    /// Whether it was cut at [`VadConfig::max_utterance_secs`] (the speaker
    /// had not finished).
    pub cut: bool,
}

/// Why speech did not become an utterance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscardReason {
    /// Less than [`VadConfig::min_speech_ms`] of speech.
    TooShort,
    /// The segmenter was gated (muted, or the character spoke) mid-speech.
    Muted,
}

/// What the segmenter reports.
#[derive(Debug, Clone, PartialEq)]
pub enum SegmentEvent {
    /// Speech began at this stream time (tentative: it may still be
    /// discarded). Every utterance and every discard follows one, the
    /// continuation of an utterance cut at the length limit included.
    SpeechStarted { at: f64 },
    /// A finished utterance.
    Utterance(Segment),
    /// Speech that started but was not kept.
    Discarded { start: f64, end: f64, reason: DiscardReason },
}

#[derive(Debug, Clone)]
enum State {
    Idle {
        /// Loud frames in a row so far.
        run: usize,
    },
    Speech {
        audio_start: u64,
        start: u64,
        /// Sample index just past the last loud frame.
        last_loud: u64,
        speech_frames: usize,
        quiet_frames: usize,
        /// Levels of the frames since `audio_start`'s onset.
        levels: Vec<f32>,
    },
}

/// Before the first onset, the pre-roll reaches back this far into the
/// stream: a recording that begins mid-word has no background to learn the
/// floor from, so its first frames set the floor and hold the onset back
/// until the speaker's first pause (up to half a second on the voice
/// clips); the words before it are kept all the same.
const STARTUP_MS: u32 = 1000;

/// Cuts a 16 kHz stream into utterances.
#[derive(Debug, Clone)]
pub struct Segmenter {
    vad: Vad,
    mode: Mode,
    state: State,
    /// Samples not yet a whole frame.
    pending: Vec<f32>,
    /// Recent audio: the pre-roll, and in speech the whole utterance.
    audio: VecDeque<f32>,
    /// Stream index of `audio[0]`.
    audio_origin: u64,
    /// Stream samples framed so far.
    pos: u64,
    /// Push-to-talk key state.
    pressed: bool,
    /// Whether speech has started since the stream began.
    heard: bool,
    events: Vec<SegmentEvent>,
    last: Option<Frame>,
}

impl Segmenter {
    pub fn new(cfg: VadConfig, mode: Mode) -> Self {
        Self {
            vad: Vad::new(cfg),
            mode,
            state: State::Idle { run: 0 },
            pending: Vec::new(),
            audio: VecDeque::new(),
            audio_origin: 0,
            pos: 0,
            pressed: false,
            heard: false,
            events: Vec::new(),
            last: None,
        }
    }

    pub fn config(&self) -> &VadConfig {
        self.vad.config()
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Switches mode; speech in progress is dropped.
    pub fn set_mode(&mut self, mode: Mode) {
        if mode != self.mode {
            self.drop_speech(DiscardReason::Muted);
            self.mode = mode;
            self.pressed = false;
        }
    }

    /// Push-to-talk: the key went down or up. A release ends the utterance
    /// [`VadConfig::tail_ms`] later.
    pub fn set_pressed(&mut self, pressed: bool) {
        self.pressed = pressed;
    }

    /// Stream time so far (seconds).
    pub fn now(&self) -> f64 {
        self.pos as f64 / f64::from(SAMPLE_RATE)
    }

    /// The last frame's score (for a level meter).
    pub fn last_frame(&self) -> Option<Frame> {
        self.last
    }

    /// Whether an utterance is being collected.
    pub fn in_speech(&self) -> bool {
        matches!(self.state, State::Speech { .. })
    }

    /// Feeds 16 kHz samples; `gated` holds for all of them. Returns what
    /// happened. Samples that are not numbers are taken as silence.
    pub fn push(&mut self, samples: &[f32], gated: bool) -> Vec<SegmentEvent> {
        self.pending.extend(samples.iter().map(|&x| if x.is_finite() { x } else { 0.0 }));
        let whole = self.pending.len() / FRAME * FRAME;
        let pending = std::mem::take(&mut self.pending);
        for frame in pending[..whole].as_chunks::<FRAME>().0 {
            self.frame(frame, gated);
        }
        self.pending = pending[whole..].to_vec();
        std::mem::take(&mut self.events)
    }

    /// Ends the stream: an utterance in progress is finished.
    pub fn finish(&mut self) -> Vec<SegmentEvent> {
        if let State::Speech { last_loud, .. } = self.state {
            let end = (last_loud + samples_of(self.config().tail_ms)).min(self.pos);
            self.end_speech(end, false);
        }
        std::mem::take(&mut self.events)
    }

    fn frame(&mut self, frame: &[f32], gated: bool) {
        let score = self.vad.score(frame);
        self.last = Some(score);
        let frame_start = self.pos;
        self.pos += FRAME as u64;
        if gated {
            self.drop_speech(DiscardReason::Muted);
            self.state = State::Idle { run: 0 };
            // What was heard while gated (the character's voice, its echo)
            // is no one's pre-roll.
            self.audio.clear();
            self.audio_origin = self.pos;
            return;
        }
        self.audio.extend(frame.iter().copied());
        let was_speech = self.in_speech();
        let cfg = self.config().clone();
        // Push-to-talk judges speech against the floor alone once there is
        // a floor: the press already says someone speaks, and a quiet
        // microphone (below `min_level_db`) must not lose the turn.
        let keeps = match self.mode {
            Mode::PushToTalk if self.vad.settled() => score.level_db > score.floor_db + cfg.keep_margin_db,
            _ => score.keeps,
        };
        match self.mode {
            Mode::Continuous => self.continuous(score, frame_start, &cfg),
            Mode::PushToTalk => self.push_to_talk(keeps, frame_start, &cfg),
        }
        if let State::Speech { levels, .. } = &mut self.state {
            levels.push(score.level_db);
        }
        // Background: frames outside speech and quiet frames within it.
        if !(was_speech || self.in_speech()) || !keeps {
            self.vad.learn(score.level_db);
        }
        if !self.in_speech() {
            self.trim_idle();
        }
    }

    fn continuous(&mut self, score: Frame, frame_start: u64, cfg: &VadConfig) {
        match &mut self.state {
            State::Idle { run } => {
                *run = if score.starts { *run + 1 } else { 0 };
                if *run >= frames(cfg.onset_ms).max(1) {
                    let start = frame_start + FRAME as u64 - (*run * FRAME) as u64;
                    let reach =
                        if self.heard || start >= samples_of(STARTUP_MS) { samples_of(cfg.pre_roll_ms) } else { start };
                    let audio_start = start.saturating_sub(reach).max(self.audio_origin);
                    self.state = State::Speech {
                        audio_start,
                        start,
                        last_loud: self.pos,
                        speech_frames: *run,
                        quiet_frames: 0,
                        levels: vec![score.level_db; *run],
                    };
                    self.heard = true;
                    self.events.push(SegmentEvent::SpeechStarted { at: secs(start) });
                }
            }
            State::Speech { last_loud, speech_frames, quiet_frames, audio_start, .. } => {
                if score.keeps {
                    *last_loud = self.pos;
                    *speech_frames += 1;
                    *quiet_frames = 0;
                } else {
                    *quiet_frames += 1;
                }
                let (last, quiet, began) = (*last_loud, *quiet_frames, *audio_start);
                if quiet >= frames(cfg.end_silence_ms) {
                    let end = (last + samples_of(cfg.tail_ms)).min(self.pos);
                    self.end_speech(end, false);
                } else if secs(self.pos - began) >= f64::from(cfg.max_utterance_secs) {
                    self.end_speech(self.pos, true);
                    // The speaker goes on: a new utterance from here, with
                    // no pre-roll (the cut one has it).
                    self.continue_speech();
                }
            }
        }
    }

    /// After a cut at the length limit: the next utterance starts at once,
    /// announced like any other.
    fn continue_speech(&mut self) {
        self.state = State::Speech {
            audio_start: self.pos,
            start: self.pos,
            last_loud: self.pos,
            speech_frames: 0,
            quiet_frames: 0,
            levels: Vec::new(),
        };
        self.events.push(SegmentEvent::SpeechStarted { at: secs(self.pos) });
    }

    fn push_to_talk(&mut self, keeps: bool, frame_start: u64, cfg: &VadConfig) {
        match &mut self.state {
            State::Idle { .. } => {
                if self.pressed {
                    let audio_start = frame_start.saturating_sub(samples_of(cfg.pre_roll_ms)).max(self.audio_origin);
                    self.state = State::Speech {
                        audio_start,
                        start: frame_start,
                        last_loud: self.pos,
                        speech_frames: usize::from(keeps),
                        quiet_frames: 0,
                        levels: Vec::new(),
                    };
                    self.heard = true;
                    self.events.push(SegmentEvent::SpeechStarted { at: secs(frame_start) });
                }
            }
            State::Speech { speech_frames, quiet_frames, last_loud, audio_start, .. } => {
                if keeps {
                    *speech_frames += 1;
                }
                if self.pressed {
                    *last_loud = self.pos;
                    *quiet_frames = 0;
                } else {
                    *quiet_frames += 1;
                }
                let (quiet, began) = (*quiet_frames, *audio_start);
                if !self.pressed && quiet >= frames(cfg.tail_ms).max(1) {
                    self.end_speech(self.pos, false);
                } else if secs(self.pos - began) >= f64::from(cfg.max_utterance_secs) {
                    self.end_speech(self.pos, true);
                    self.continue_speech();
                }
            }
        }
    }

    /// Finishes the utterance in progress at stream index `end`.
    fn end_speech(&mut self, end: u64, cut: bool) {
        let State::Speech { audio_start, start, last_loud, speech_frames, ref mut levels, .. } = self.state else {
            return;
        };
        let levels = std::mem::take(levels);
        self.state = State::Idle { run: 0 };
        if cut {
            // A sound with no pause for the whole limit: if it is noise, the
            // floor rises to it; if it was speech, the next pause lowers it.
            for level in levels {
                self.vad.learn(level);
            }
        }
        let speech_secs = (speech_frames as f64 * FRAME_SECS) as f32;
        let speech_end = if self.mode == Mode::PushToTalk { last_loud } else { last_loud.min(end) };
        // In whole samples: 10 frames are exactly 200 ms.
        let too_short = (speech_frames as u64 * FRAME as u64 * 1000)
            < u64::from(self.config().min_speech_ms) * u64::from(SAMPLE_RATE);
        if too_short && !cut {
            self.events.push(SegmentEvent::Discarded {
                start: secs(start),
                end: secs(speech_end),
                reason: DiscardReason::TooShort,
            });
            return;
        }
        let from = (audio_start - self.audio_origin) as usize;
        let to = ((end - self.audio_origin) as usize).min(self.audio.len());
        let samples: Vec<f32> = self.audio.range(from..to).copied().collect();
        if cut {
            // The next utterance starts at `end`: nothing before it is needed.
            let drop = to.min(self.audio.len());
            self.audio.drain(..drop);
            self.audio_origin += drop as u64;
        }
        self.events.push(SegmentEvent::Utterance(Segment {
            samples,
            audio_start: secs(audio_start),
            start: secs(start),
            end: secs(speech_end),
            speech_secs,
            cut,
        }));
    }

    fn drop_speech(&mut self, reason: DiscardReason) {
        if let State::Speech { start, last_loud, .. } = self.state {
            self.events.push(SegmentEvent::Discarded { start: secs(start), end: secs(last_loud), reason });
            self.state = State::Idle { run: 0 };
        }
    }

    /// Outside speech, only the pre-roll (and the frames of a possible
    /// onset) is kept; before the first onset, the stream's first second
    /// too ([`STARTUP_MS`]).
    fn trim_idle(&mut self) {
        let cfg = self.config();
        let keep = (samples_of(cfg.pre_roll_ms) as usize) + frames(cfg.onset_ms).max(1) * FRAME + FRAME;
        if !self.heard && self.pos <= samples_of(STARTUP_MS) + keep as u64 {
            return;
        }
        while self.audio.len() > keep {
            let excess = self.audio.len() - keep;
            self.audio.drain(..excess);
            self.audio_origin += excess as u64;
        }
    }
}

/// Cuts a whole recording into utterances (for files and tests).
pub fn split(samples: &[f32], cfg: &VadConfig) -> Vec<Segment> {
    let mut seg = Segmenter::new(cfg.clone(), Mode::Continuous);
    let mut events = seg.push(samples, false);
    events.extend(seg.finish());
    events
        .into_iter()
        .filter_map(|e| match e {
            SegmentEvent::Utterance(s) => Some(s),
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic noise source.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    /// Background noise at `noise` amplitude with "speech" (a 220 Hz buzz
    /// with harmonics, amplitude-modulated like syllables: six a second,
    /// with a dip between each) at `loud` amplitude over `spans` (seconds).
    fn scene(secs: f64, noise: f32, loud: f32, spans: &[(f64, f64)], seed: u64) -> Vec<f32> {
        let mut rng = Lcg(seed);
        let n = (secs * 16_000.0) as usize;
        (0..n)
            .map(|i| {
                let t = i as f64 / 16_000.0;
                let mut x = rng.next() * noise;
                if spans.iter().any(|&(a, b)| t >= a && t < b) {
                    let syllable = (2.0 * std::f64::consts::PI * 3.0 * t).sin().abs();
                    let voice: f64 =
                        (1..6).map(|h| (2.0 * std::f64::consts::PI * 220.0 * h as f64 * t).sin() / h as f64).sum();
                    x += (voice * syllable * 0.5) as f32 * loud;
                }
                x
            })
            .collect()
    }

    fn run(seg: &mut Segmenter, audio: &[f32], chunk: usize) -> Vec<SegmentEvent> {
        let mut events = Vec::new();
        for c in audio.chunks(chunk) {
            events.extend(seg.push(c, false));
        }
        events.extend(seg.finish());
        events
    }

    fn utterances(events: &[SegmentEvent]) -> Vec<&Segment> {
        events
            .iter()
            .filter_map(|e| match e {
                SegmentEvent::Utterance(s) => Some(s),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn two_sentences_in_noise_are_two_utterances_with_pre_roll() {
        let audio = scene(8.0, 0.003, 0.3, &[(1.0, 2.6), (4.0, 5.5)], 1);
        let mut seg = Segmenter::new(VadConfig::default(), Mode::Continuous);
        let events = run(&mut seg, &audio, 333);
        let utts = utterances(&events);
        assert_eq!(utts.len(), 2, "{events:?}");
        for (u, (a, b)) in utts.iter().zip([(1.0, 2.6), (4.0, 5.5)]) {
            assert!((u.start - a).abs() < 0.08, "start {} vs {a}", u.start);
            assert!((u.end - b).abs() < 0.08, "end {} vs {b}", u.end);
            assert!((u.start - u.audio_start - 0.3).abs() < 0.03, "pre-roll {}", u.start - u.audio_start);
            let len = u.samples.len() as f64 / 16_000.0;
            assert!((u.audio_start + len - (u.end + 0.2)).abs() < 0.03, "tail");
            assert!(!u.cut);
        }
        let started = events.iter().filter(|e| matches!(e, SegmentEvent::SpeechStarted { .. })).count();
        assert_eq!(started, 2);
        // The audio is the scene's own samples.
        let u = utts[0];
        let first = (u.audio_start * 16_000.0).round() as usize;
        assert_eq!(&u.samples[..100], &audio[first..first + 100]);
    }

    #[test]
    fn a_pause_shorter_than_the_end_silence_keeps_one_turn() {
        let audio = scene(6.0, 0.003, 0.3, &[(1.0, 2.0), (2.4, 3.5)], 2);
        let utts = split(&audio, &VadConfig::default());
        assert_eq!(utts.len(), 1);
        let cfg = VadConfig { end_silence_ms: 300, ..VadConfig::default() };
        assert_eq!(split(&audio, &cfg).len(), 2);
    }

    #[test]
    fn clicks_are_discarded_and_silence_is_nothing() {
        let audio = scene(4.0, 0.003, 0.3, &[(1.0, 1.1)], 3);
        let mut seg = Segmenter::new(VadConfig::default(), Mode::Continuous);
        let events = run(&mut seg, &audio, 160);
        assert!(utterances(&events).is_empty());
        assert!(events.iter().any(|e| matches!(e, SegmentEvent::Discarded { reason: DiscardReason::TooShort, .. })));
        assert!(split(&scene(3.0, 0.003, 0.0, &[], 4), &VadConfig::default()).is_empty());
        assert!(split(&vec![0.0; 48_000], &VadConfig::default()).is_empty());
    }

    #[test]
    fn the_floor_follows_louder_rooms() {
        // The same speech over noise ten times louder (20 dB) is still
        // found once the floor has risen.
        let audio = scene(9.0, 0.03, 0.6, &[(6.0, 7.5)], 5);
        let utts = split(&audio, &VadConfig::default());
        assert_eq!(utts.len(), 1, "{utts:?}");
        assert!((utts[0].start - 6.0).abs() < 0.1);
    }

    #[test]
    fn gating_drops_speech_and_starts_nothing() {
        let audio = scene(6.0, 0.003, 0.3, &[(1.0, 2.5), (3.5, 5.0)], 6);
        let mut seg = Segmenter::new(VadConfig::default(), Mode::Continuous);
        let mut events = Vec::new();
        for (i, c) in audio.chunks(320).enumerate() {
            let t = i as f64 * 0.02;
            // Gated from 1.5 s to 5.5 s: the first sentence is cut off, the
            // second never starts.
            events.extend(seg.push(c, (1.5..5.5).contains(&t)));
        }
        events.extend(seg.finish());
        assert!(utterances(&events).is_empty(), "{events:?}");
        assert!(events.iter().any(|e| matches!(e, SegmentEvent::Discarded { reason: DiscardReason::Muted, .. })));
    }

    #[test]
    fn long_speech_is_cut_at_the_limit() {
        let audio = scene(12.0, 0.003, 0.3, &[(0.5, 11.0)], 7);
        let cfg = VadConfig { max_utterance_secs: 4.0, ..VadConfig::default() };
        let utts = split(&audio, &cfg);
        assert!(utts.len() >= 3, "{}", utts.len());
        assert!(utts[0].cut && utts[1].cut);
        assert!(utts.iter().all(|u| u.samples.len() as f64 / 16_000.0 <= 4.0 + 0.05));
        // Nothing is lost between the pieces.
        assert!((utts[1].audio_start - (utts[0].audio_start + utts[0].samples.len() as f64 / 16_000.0)).abs() < 1e-9);
    }

    #[test]
    fn the_continuation_of_a_cut_utterance_is_announced() {
        // A listener that hears `SpeechEnded` for the cut piece must learn
        // that the speaker goes on, in either mode.
        let audio = scene(12.0, 0.003, 0.3, &[(0.5, 11.0)], 7);
        let cfg = VadConfig { max_utterance_secs: 4.0, ..VadConfig::default() };
        for mode in [Mode::Continuous, Mode::PushToTalk] {
            let mut seg = Segmenter::new(cfg.clone(), mode);
            seg.set_pressed(true);
            let mut events = Vec::new();
            for (i, c) in audio.chunks(320).enumerate() {
                seg.set_pressed((i as f64 * 0.02) < 11.0);
                events.extend(seg.push(c, false));
            }
            events.extend(seg.finish());
            let utts = utterances(&events);
            assert!(utts.len() >= 3 && utts[0].cut, "{mode:?}: {events:?}");
            // Each utterance (and each discard) is preceded by its own start.
            let mut open = false;
            for e in &events {
                match e {
                    SegmentEvent::SpeechStarted { .. } => {
                        assert!(!open, "{mode:?}: two starts in a row: {events:?}");
                        open = true;
                    }
                    SegmentEvent::Utterance(_) | SegmentEvent::Discarded { .. } => {
                        assert!(open, "{mode:?}: an end without a start: {events:?}");
                        open = false;
                    }
                }
            }
            let cut_end = utts[0].audio_start + utts[0].samples.len() as f64 / 16_000.0;
            let next = events
                .iter()
                .skip_while(|e| !matches!(e, SegmentEvent::Utterance(_)))
                .find_map(|e| match e {
                    SegmentEvent::SpeechStarted { at } => Some(*at),
                    _ => None,
                })
                .expect("a start after the cut");
            assert!((next - cut_end).abs() < 1e-9, "{mode:?}: continuation at {next}, cut at {cut_end}");
        }
    }

    #[test]
    fn gated_audio_does_not_become_the_next_pre_roll() {
        // The character speaks until 2.0 s (gated); the user starts at
        // 2.06 s, inside what would be the pre-roll.
        let audio = scene(5.0, 0.003, 0.3, &[(1.0, 2.0), (2.06, 3.5)], 11);
        let mut seg = Segmenter::new(VadConfig::default(), Mode::Continuous);
        let mut events = Vec::new();
        for (i, c) in audio.chunks(320).enumerate() {
            events.extend(seg.push(c, (i as f64 * 0.02) < 2.0));
        }
        events.extend(seg.finish());
        let utts = utterances(&events);
        assert_eq!(utts.len(), 1, "{events:?}");
        assert!(utts[0].audio_start >= 2.0 - 1e-9, "gated audio from {:.3} s", utts[0].audio_start);
        let first = (utts[0].audio_start * 16_000.0).round() as usize;
        assert_eq!(&utts[0].samples[..100], &audio[first..first + 100]);
    }

    #[test]
    fn a_sample_that_is_not_a_number_does_not_deafen_the_detector() {
        let mut audio = scene(10.0, 0.003, 0.3, &[(4.0, 6.0)], 3);
        audio[16_000] = f32::NAN;
        audio[16_500] = f32::INFINITY;
        let mut seg = Segmenter::new(VadConfig::default(), Mode::Continuous);
        let events = run(&mut seg, &audio, 320);
        let utts = utterances(&events);
        assert_eq!(utts.len(), 1, "{events:?} last frame {:?}", seg.last_frame());
        assert!((utts[0].start - 4.0).abs() < 0.08);
        assert!(seg.last_frame().is_some_and(|f| f.level_db.is_finite() && f.floor_db.is_finite()));
        // A bad sample inside an utterance reaches the recogniser as silence.
        audio[4 * 16_000 + 4000] = f32::NAN;
        let utts = split(&audio, &VadConfig::default());
        assert!(utts.iter().all(|u| u.samples.iter().all(|x| x.is_finite())));
    }

    #[test]
    fn push_to_talk_hears_a_quiet_microphone() {
        // Clear speech at about -61 dBFS over a -85 dBFS floor: below the
        // absolute minimum, so continuous listening ignores it, but a held
        // key takes it.
        let audio = scene(5.0, 0.0001, 0.003, &[(1.2, 2.8)], 12);
        let mut seg = Segmenter::new(VadConfig::default(), Mode::PushToTalk);
        let mut events = Vec::new();
        for (i, c) in audio.chunks(320).enumerate() {
            seg.set_pressed((1.0..3.0).contains(&(i as f64 * 0.02)));
            events.extend(seg.push(c, false));
        }
        events.extend(seg.finish());
        let utts = utterances(&events);
        assert_eq!(utts.len(), 1, "{events:?}");
        assert!(utts[0].speech_secs > 1.0, "{}", utts[0].speech_secs);
        assert!(split(&audio, &VadConfig::default()).is_empty());
    }

    #[test]
    fn a_recording_that_begins_mid_word_keeps_the_word() {
        // A vowel from the first sample to 0.4 s (no background before it to
        // learn the floor from), a breath, then syllables.
        let mut audio = scene(4.0, 0.003, 0.3, &[(0.5, 2.0)], 13);
        for (i, x) in audio.iter_mut().enumerate().take(6400) {
            let t = i as f64 / 16_000.0;
            let voice: f64 = (1..6).map(|h| (2.0 * std::f64::consts::PI * 220.0 * h as f64 * t).sin() / h as f64).sum();
            *x += (voice * 0.15) as f32;
        }
        let utts = split(&audio, &VadConfig::default());
        assert_eq!(utts.len(), 1, "{utts:?}");
        assert_eq!(utts[0].audio_start, 0.0, "the first word is lost: {:?}", (utts[0].audio_start, utts[0].start));
        assert_eq!(&utts[0].samples[..100], &audio[..100]);
        // Later onsets keep the ordinary pre-roll.
        let audio = scene(6.0, 0.003, 0.3, &[(0.5, 1.5), (3.0, 4.0)], 14);
        let utts = split(&audio, &VadConfig::default());
        assert_eq!(utts.len(), 2);
        assert!((utts[1].start - utts[1].audio_start - 0.3).abs() < 0.03);
    }

    #[test]
    fn a_turn_of_exactly_the_minimum_speech_is_kept() {
        // 803 frames of a 500 Hz tone (16.06 s, faded in and out within its
        // first and last frames, so the high-pass rings into neither
        // neighbour) against a 16 060 ms minimum: in f32 milliseconds
        // 803 × 0.02 s × 1000 comes out just under 16 060.
        let mut audio = scene(19.0, 0.003, 0.0, &[], 15);
        let (from, n, fade) = (16_000, 803 * FRAME, 80);
        for (i, x) in audio[from..from + n].iter_mut().enumerate() {
            let edge = (i.min(n - 1 - i) as f64 / fade as f64).min(1.0);
            let gain = 0.5 - 0.5 * (std::f64::consts::PI * edge).cos();
            *x += ((2.0 * std::f64::consts::PI * 500.0 * i as f64 / 16_000.0).sin() * gain) as f32 * 0.3;
        }
        let cfg = VadConfig { min_speech_ms: 16_060, ..VadConfig::default() };
        let mut seg = Segmenter::new(cfg, Mode::Continuous);
        let events = run(&mut seg, &audio, 320);
        let utts = utterances(&events);
        assert_eq!(utts.len(), 1, "{events:?}");
        assert_eq!(utts[0].speech_secs, (803.0 * FRAME_SECS) as f32);
    }

    #[test]
    fn push_to_talk_takes_what_is_between_press_and_release() {
        let audio = scene(5.0, 0.003, 0.3, &[(1.2, 2.8)], 8);
        let mut seg = Segmenter::new(VadConfig::default(), Mode::PushToTalk);
        let mut events = Vec::new();
        for (i, c) in audio.chunks(320).enumerate() {
            let t = i as f64 * 0.02;
            seg.set_pressed((1.0..3.0).contains(&t));
            events.extend(seg.push(c, false));
        }
        events.extend(seg.finish());
        let utts = utterances(&events);
        assert_eq!(utts.len(), 1, "{events:?}");
        assert!(
            (utts[0].start - 1.0).abs() < 0.03 && (utts[0].end - 3.0).abs() < 0.03,
            "{:?}",
            (utts[0].start, utts[0].end)
        );
        // Pressing over silence gives nothing.
        let mut seg = Segmenter::new(VadConfig::default(), Mode::PushToTalk);
        seg.set_pressed(true);
        let quiet = scene(2.0, 0.003, 0.0, &[], 9);
        let mut events = seg.push(&quiet, false);
        seg.set_pressed(false);
        events.extend(seg.push(&quiet[..8000], false));
        assert!(utterances(&events).is_empty(), "{events:?}");
    }
}
