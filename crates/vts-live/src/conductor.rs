// Ported in part from AIRI (MIT), https://github.com/moeru-ai/airi:
// Copyright (c) 2024-PRESENT Neko Ayaka. The MIT license, with its
// permission notice, is in third_party/licenses/airi-LICENSE.txt; NOTICE
// lists the AIRI sources.

//! The conversation's core: a state machine with no threads, sockets or
//! models of its own. Events go in (a user turn, a stop, LLM deltas, TTS
//! audio); effects come out (start or cancel the LLM stream, speak a
//! sentence, cancel the speech), and the speech goes into the [`Playout`]
//! with its mouth frames and expression changes into the [`Cues`], all at
//! playout positions, so the puppet moves with what is heard.
//!
//! Ported from AIRI (MIT, https://github.com/moeru-ai/airi),
//! packages/pipelines-audio/src/speech-pipeline.ts: speech segments are
//! numbered as the reply is parsed and played strictly in that order
//! (audio that arrives early waits for the segments before it); a new
//! intent interrupts the one playing, which stops its playback and drops
//! what was queued. What the history keeps of an interrupted reply (what
//! was heard) is this project's own (docs/design/live.md, section 3).

use vts_persona::chat::{ChatOptions, ChatSession, MAX_PAUSE, ReplyEvent, ReplyParser};
use vts_persona::llm::ChatRequest;
use vts_persona::{Card, Emotion, Language};

use crate::cues::{self, Cue, SharedCues};
use crate::lipsync::{Analyzer, LipSyncOptions, VowelProfile};
use crate::playout::Playout;

/// Numbers the user's turns; the effects and events of a turn carry it, so
/// what arrives for an older turn is ignored.
pub type TurnId = u64;

/// What the user said: the text (typed, or what speech recognition heard),
/// its language if known, and when the user stopped speaking (or pressed
/// Enter), on the runtime's clock.
#[derive(Debug, Clone, PartialEq)]
pub struct Turn {
    pub text: String,
    pub language: Option<Language>,
    pub ended_at: f64,
}

/// What happens to the conversation.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// The user said something; it interrupts the reply that plays.
    User(Turn),
    /// Stop the reply now (Esc, the stop button, a turn heard).
    Stop,
    /// Hold the reply where it is heard (`true`: the user started speaking
    /// or pressed the push-to-talk key, so she pauses at once), or let it
    /// go on (`false`: it was a cough, or nothing was said). A turn heard
    /// cuts it instead (`User`); a stop or a new turn lets go too.
    Hold(bool),
    /// Speak this language from the next reply on.
    Language(Language),
    LlmDelta {
        turn: TurnId,
        text: String,
    },
    LlmDone {
        turn: TurnId,
    },
    LlmFailed {
        turn: TurnId,
        error: String,
    },
    /// A piece of a segment's speech (samples at the playout's rate).
    Audio {
        turn: TurnId,
        seq: usize,
        samples: Vec<f32>,
    },
    /// A segment's speech is complete.
    SpeechDone {
        turn: TurnId,
        seq: usize,
    },
    /// The voice spent `seconds` making segment `seq` of `turn` (for the
    /// real-time factor and the buffering of the next segments).
    SpeechTime {
        turn: TurnId,
        seq: usize,
        seconds: f64,
    },
    /// How fast the voice is expected to be before it has spoken (its
    /// real-time factor: about 1.2 for the 0.6B model on a CPU).
    VoiceSpeed(f64),
    SpeechFailed {
        turn: TurnId,
        seq: usize,
        error: String,
    },
    /// The voice is loading, loaded (described) or failed to load.
    Voice(VoiceState),
    /// Vowel templates measured on the voice, for the lip-sync.
    Vowels(Box<VowelProfile>),
}

/// What the runtime must do for the conductor.
#[derive(Debug, Clone, PartialEq)]
pub enum Effect {
    /// Stream the reply to `request` and send its deltas back.
    StartLlm { turn: TurnId, request: ChatRequest },
    /// Stop streaming `turn`'s reply.
    CancelLlm { turn: TurnId },
    /// Synthesize a segment, after those sent before (in order).
    Speak(SpeechJob),
    /// Drop every queued segment and stop the one being synthesized.
    CancelSpeech,
}

/// One segment for the voice.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeechJob {
    pub turn: TurnId,
    pub seq: usize,
    pub text: String,
    pub language: vts_voice::Language,
}

/// What the character is doing, for the status line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Phase {
    /// Waiting for the user.
    #[default]
    Listening,
    /// A turn is in, nothing heard yet.
    Thinking,
    /// The reply is being heard.
    Speaking,
}

impl Phase {
    pub fn label(self) -> &'static str {
        match self {
            Phase::Listening => "listening",
            Phase::Thinking => "thinking",
            Phase::Speaking => "speaking",
        }
    }
}

/// The voice's state.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum VoiceState {
    /// No voice: replies show as text only.
    #[default]
    Off,
    Loading,
    /// Ready; where it runs.
    Ready(String),
    /// It could not load (replies show as text only).
    Failed(String),
}

impl VoiceState {
    /// Whether segments go to the voice (they wait while it loads).
    fn speaks(&self) -> bool {
        matches!(self, VoiceState::Loading | VoiceState::Ready(_))
    }
}

/// When a turn's milestones came, seconds after the user's turn ended.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Latencies {
    /// The conductor took the turn (and sent the request).
    pub received: f64,
    /// The LLM's first text.
    pub first_token: Option<f64>,
    /// The first sentence parsed out of the reply (sent to the voice).
    pub first_sentence: Option<f64>,
    /// The voice's first audio.
    pub first_audio: Option<f64>,
    /// The first sample heard.
    pub first_sound: Option<f64>,
    /// The voice's time over the audio it made (under 1: faster than it is
    /// heard), once the reply is done.
    pub real_time_factor: Option<f64>,
    /// Silence heard inside the reply because the next audio was not
    /// there yet (a voice slower than real time), seconds.
    pub gaps: f64,
}

impl Latencies {
    /// One line: `token 0.42 s · sentence 0.80 s · audio 1.70 s · sound 1.74 s`.
    pub fn summary(&self) -> String {
        let part = |name: &str, v: Option<f64>| v.map(|v| format!("{name} {v:.2} s"));
        [
            part("token", self.first_token),
            part("sentence", self.first_sentence),
            part("audio", self.first_audio),
            part("sound", self.first_sound),
            self.real_time_factor.map(|r| format!("voice RTF {r:.2}")),
            (self.gaps >= 0.05).then(|| format!("gaps {:.1} s", self.gaps)),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join(" · ")
    }
}

/// A finished turn: what the user said, what the character said (as the
/// history keeps it), and how long things took.
#[derive(Debug, Clone, PartialEq)]
pub struct TurnRecord {
    pub turn: TurnId,
    pub user: String,
    /// The reply as kept in the history (markers included); empty when
    /// nothing was said.
    pub said: String,
    /// Whether the reply was cut short.
    pub interrupted: bool,
    pub latencies: Latencies,
    pub error: Option<String>,
}

/// The conversation as the UI shows it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Snapshot {
    pub phase: Phase,
    pub voice: VoiceState,
    /// The language replies are spoken in.
    pub language: Option<Language>,
    /// The turn under way or last finished.
    pub turn: Option<TurnId>,
    /// What the user said last.
    pub user: String,
    /// The reply as far as it has been heard (all of it as text when there
    /// is no voice).
    pub subtitle: String,
    /// The reply as far as the LLM has written it.
    pub reply: String,
    /// Whether the last reply was cut short.
    pub interrupted: bool,
    pub latencies: Option<Latencies>,
    /// The last thing that went wrong.
    pub error: Option<String>,
}

/// A segment's length is estimated at this many seconds per character
/// until its speech is complete (what was heard of a cut segment, how much
/// to buffer before a slow voice starts one).
const SECONDS_PER_CHAR: f64 = 0.12;

/// A voice slower than real time is buffered before a segment starts, so
/// the segment then plays without gaps: this much more than the
/// estimate, at most [`MAX_HOLD`] seconds.
const HOLD_MARGIN: f64 = 0.08;
const MAX_HOLD: f64 = 3.0;

#[derive(Debug)]
struct Segment {
    text: String,
    /// The marker written before it (an expression change).
    marker: Option<Emotion>,
    /// Silence before it (`[pause]`), seconds.
    pause: f32,
    /// Position of its first sample, once its speech starts.
    start: Option<u64>,
    /// Position after its last sample, once its speech is complete.
    end: Option<u64>,
    /// Samples pushed so far.
    pushed: u64,
    /// Audio that arrived before the segments ahead of it finished.
    early: Vec<Vec<f32>>,
    /// Audio held back before the segment starts (a voice slower than real
    /// time), and how much to hold (decided at its first piece).
    held: Vec<f32>,
    hold: Option<usize>,
    /// Samples the voice made for it.
    received: u64,
    /// The voice is done with it (or failed).
    synthesized: bool,
}

#[derive(Debug)]
struct Reply {
    turn: TurnId,
    user: String,
    ended_at: f64,
    latencies: Latencies,
    parser: ReplyParser,
    llm_done: bool,
    /// A marker waiting for the speech it applies to.
    marker: Option<Emotion>,
    pause: f32,
    segments: Vec<Segment>,
    /// The segment whose speech goes to the playout now.
    playing: usize,
    language: Language,
    error: Option<String>,
    /// Whether the end of the speech has its rest cue.
    rested: bool,
    /// Where its last expression cue went, if it had one.
    expression_at: Option<u64>,
    /// The LLM stream failed after some of the reply was parsed: the
    /// history keeps what became segments.
    llm_failed: bool,
    /// Seconds the voice spent on the segments.
    synthesis: f64,
    /// The clock at the last tick, for the gaps.
    ticked: Option<f64>,
}

impl Reply {
    fn complete(&self) -> bool {
        self.llm_done && self.playing == self.segments.len()
    }

    fn since(&self, now: f64) -> Option<f64> {
        Some((now - self.ended_at).max(0.0))
    }
}

/// The conversation's state machine (see the module docs).
pub struct Conductor {
    card: Card,
    options: ChatOptions,
    session: ChatSession,
    follow_language: bool,
    playout: Playout,
    cues: SharedCues,
    analyzer: Analyzer,
    voice: VoiceState,
    /// The voice's real-time factor as last measured (or hinted).
    speed: f64,
    next_turn: TurnId,
    reply: Option<Reply>,
    /// The last turn's snapshot fields once it is finished.
    last: Snapshot,
    records: Vec<TurnRecord>,
    /// An expression shown where its reply ended (a reply that is only a
    /// marker, or text without a voice) stays until the next turn, which
    /// rests the face first: a rest at the same position would stop it in
    /// the frame it starts.
    expression_held: bool,
}

impl std::fmt::Debug for Conductor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Conductor")
            .field("voice", &self.voice)
            .field("turn", &self.reply.as_ref().map(|r| r.turn))
            .finish_non_exhaustive()
    }
}

/// How the conductor runs.
#[derive(Debug, Clone, PartialEq)]
pub struct ConductorOptions {
    pub chat: ChatOptions,
    /// Answer in the language the user spoke (when a turn says which).
    pub follow_language: bool,
    pub lipsync: LipSyncOptions,
}

impl Default for ConductorOptions {
    fn default() -> Self {
        Self { chat: ChatOptions::default(), follow_language: true, lipsync: LipSyncOptions::default() }
    }
}

impl Conductor {
    /// A conversation with `card`, speaking into `playout` and scheduling
    /// the puppet's cues into `cues`.
    pub fn new(card: Card, options: ConductorOptions, playout: Playout, cues: SharedCues) -> Self {
        let session = ChatSession::new(&card, options.chat.clone());
        let analyzer = Analyzer::new(playout.sample_rate(), options.lipsync);
        let last = Snapshot { language: Some(session.language()), ..Snapshot::default() };
        Self {
            card,
            options: options.chat,
            session,
            follow_language: options.follow_language,
            playout,
            cues,
            analyzer,
            voice: VoiceState::Off,
            speed: 1.0,
            next_turn: 1,
            reply: None,
            last,
            records: Vec::new(),
            expression_held: false,
        }
    }

    pub fn session(&self) -> &ChatSession {
        &self.session
    }

    pub fn session_mut(&mut self) -> &mut ChatSession {
        &mut self.session
    }

    pub fn language(&self) -> Language {
        self.session.language()
    }

    /// Finished turns, oldest first.
    pub fn records(&self) -> &[TurnRecord] {
        &self.records
    }

    /// Whether a reply is under way (the runtime then checks the playback
    /// clock often).
    pub fn busy(&self) -> bool {
        self.reply.is_some()
    }

    pub fn phase(&self) -> Phase {
        match &self.reply {
            None => Phase::Listening,
            Some(r) if r.latencies.first_sound.is_none() => Phase::Thinking,
            Some(_) => Phase::Speaking,
        }
    }

    /// Handles `event` at `now` (the runtime's clock).
    pub fn handle(&mut self, event: Event, now: f64) -> Vec<Effect> {
        let mut effects = Vec::new();
        match event {
            Event::User(turn) => self.user_turn(turn, now, &mut effects),
            Event::Stop => {
                self.interrupt(now, &mut effects);
                self.playout.set_held(false);
            }
            Event::Hold(held) => self.playout.set_held(held),
            Event::Language(language) => self.set_language(language),
            Event::Vowels(profile) => self.analyzer.set_profile(*profile),
            Event::Voice(state) => {
                let failed = !state.speaks();
                self.voice = state;
                if failed {
                    // What waited for the voice shows as text.
                    let waiting: Vec<usize> = match &self.reply {
                        Some(r) => (r.playing..r.segments.len()).filter(|&i| !r.segments[i].synthesized).collect(),
                        None => Vec::new(),
                    };
                    for seq in waiting {
                        self.speech_done(seq);
                    }
                }
            }
            Event::LlmDelta { turn, text } => {
                let Some(reply) = self.reply.as_mut().filter(|r| r.turn == turn && !r.llm_done) else {
                    return effects;
                };
                if reply.latencies.first_token.is_none() && !text.is_empty() {
                    reply.latencies.first_token = reply.since(now);
                }
                let events = reply.parser.push(&text);
                self.reply_events(events, now, &mut effects);
            }
            Event::LlmDone { turn } => {
                let Some(reply) = self.reply.as_mut().filter(|r| r.turn == turn && !r.llm_done) else {
                    return effects;
                };
                let events = reply.parser.finish();
                self.reply_events(events, now, &mut effects);
                if let Some(reply) = self.reply.as_mut() {
                    reply.llm_done = true;
                    if let Some(marker) = reply.marker.take()
                        && reply.segments.is_empty()
                    {
                        // A reply that is only a marker: show it now (and
                        // keep it: `maybe_rest`).
                        let at = self.playout.end();
                        reply.expression_at = Some(at);
                        cues::lock(&self.cues).push(at, Cue::Expression(marker));
                    }
                }
                self.maybe_rest();
            }
            Event::LlmFailed { turn, error } => {
                let Some(reply) = self.reply.as_mut().filter(|r| r.turn == turn && !r.llm_done) else {
                    return effects;
                };
                reply.llm_done = true;
                reply.llm_failed = true;
                reply.error = Some(format!("the LLM failed: {error}"));
                if reply.segments.is_empty() {
                    // Nothing to say: the turn's request failed, so the
                    // history does not keep it.
                    self.session.undo_user_turn();
                    self.finish(true, now);
                } else {
                    self.maybe_rest();
                }
            }
            Event::Audio { turn, seq, samples } => {
                let Some(reply) = self.reply.as_mut().filter(|r| r.turn == turn) else { return effects };
                if seq < reply.playing || seq >= reply.segments.len() {
                    return effects;
                }
                if reply.latencies.first_audio.is_none() {
                    reply.latencies.first_audio = reply.since(now);
                }
                reply.segments[seq].received += samples.len() as u64;
                if seq == reply.playing {
                    self.play(seq, &samples);
                } else {
                    reply.segments[seq].early.push(samples);
                }
            }
            Event::SpeechDone { turn, seq } => {
                if self.reply.as_ref().is_some_and(|r| r.turn == turn) {
                    self.speech_done(seq);
                }
            }
            Event::SpeechTime { turn, seq, seconds } => {
                let rate = f64::from(self.playout.sample_rate());
                if let Some(reply) = self.reply.as_mut().filter(|r| r.turn == turn) {
                    reply.synthesis += seconds.max(0.0);
                    let made = reply.segments.get(seq).map_or(0, |s| s.received) as f64 / rate;
                    if made > 0.05 && seconds.is_finite() {
                        self.speed = (0.5 * self.speed + 0.5 * seconds / made).clamp(0.05, 5.0);
                    }
                }
            }
            Event::VoiceSpeed(speed) => {
                if speed.is_finite() && speed > 0.0 {
                    self.speed = speed.min(5.0);
                }
            }
            Event::SpeechFailed { turn, seq, error } => {
                // Without a voice the waiting segments became text already.
                if !self.voice.speaks() {
                    return effects;
                }
                if let Some(reply) = self.reply.as_mut().filter(|r| r.turn == turn) {
                    reply.error = Some(format!("the voice failed: {error}"));
                    self.speech_done(seq);
                }
            }
        }
        effects
    }

    /// Checks the playback clock at `now`: the first sound, and the end of
    /// the reply (whose history it then keeps).
    pub fn tick(&mut self, now: f64) -> Vec<Effect> {
        let heard = self.playout.heard();
        // What was heard more than five seconds ago is no one's cue.
        let stale = heard.saturating_sub(5 * u64::from(self.playout.sample_rate()));
        if stale > 0 {
            cues::lock(&self.cues).forget_before(stale);
        }
        let Some(reply) = self.reply.as_mut() else { return Vec::new() };
        if reply.latencies.first_sound.is_none()
            && let Some(start) = reply.segments.iter().find_map(|s| s.start.filter(|_| s.pushed > 0))
            && heard > start
        {
            reply.latencies.first_sound = reply.since(now);
        }
        let end = reply.segments.last().and_then(|s| s.end).unwrap_or(0);
        let done = reply.complete() && heard >= end;
        // Nothing left to play mid-reply: the listener hears a gap.
        if let Some(last) = reply.ticked
            && reply.latencies.first_sound.is_some()
            && !done
            && heard >= self.playout.end()
        {
            reply.latencies.gaps += (now - last).max(0.0);
        }
        reply.ticked = Some(now);
        if done {
            self.finish(false, now);
        }
        Vec::new()
    }

    /// The conversation as the UI shows it, at `now`.
    pub fn snapshot(&self) -> Snapshot {
        let Some(reply) = &self.reply else {
            let mut last = self.last.clone();
            last.voice = self.voice.clone();
            last.language = Some(self.session.language());
            return last;
        };
        let heard = self.playout.heard();
        Snapshot {
            phase: self.phase(),
            voice: self.voice.clone(),
            language: Some(self.session.language()),
            turn: Some(reply.turn),
            user: reply.user.clone(),
            subtitle: self.subtitle(reply, heard),
            reply: reply.parser.display_text().to_owned(),
            interrupted: false,
            latencies: Some(reply.latencies),
            error: reply.error.clone(),
        }
    }

    fn subtitle(&self, reply: &Reply, heard: u64) -> String {
        if !self.voice.speaks() {
            return reply.parser.display_text().to_owned();
        }
        let heard = reply
            .segments
            .iter()
            .filter(|s| {
                s.start.is_some_and(|start| start < heard || (start == heard && s.pushed == 0 && s.synthesized))
            })
            .map(|s| s.text.as_str());
        join_sentences(heard, reply.language)
    }

    fn user_turn(&mut self, turn: Turn, now: f64, effects: &mut Vec<Effect>) {
        let text = turn.text.trim();
        if text.is_empty() {
            return;
        }
        self.interrupt(now, effects);
        // The turn heard ends a hold: the reply it held was cut.
        self.playout.set_held(false);
        if std::mem::take(&mut self.expression_held) {
            // The last reply's face rests as the next turn begins.
            let at = self.playout.end();
            cues::lock(&self.cues).push(at, Cue::Rest);
        }
        if self.follow_language
            && let Some(language) = turn.language
        {
            self.set_language(language);
        }
        let request = self.session.user_turn(text);
        let id = self.next_turn;
        self.next_turn += 1;
        cues::lock(&self.cues).begin(id);
        let latencies = Latencies { received: (now - turn.ended_at).max(0.0), ..Latencies::default() };
        self.reply = Some(Reply {
            turn: id,
            user: text.to_owned(),
            ended_at: turn.ended_at,
            latencies,
            parser: self.session.parser(),
            llm_done: false,
            marker: None,
            pause: 0.0,
            segments: Vec::new(),
            playing: 0,
            language: self.session.language(),
            error: None,
            rested: false,
            expression_at: None,
            llm_failed: false,
            synthesis: 0.0,
            ticked: None,
        });
        effects.push(Effect::StartLlm { turn: id, request });
    }

    fn set_language(&mut self, language: Language) {
        if language == self.session.language() {
            return;
        }
        let history = self.session.history().clone();
        let options = ChatOptions { language: Some(language), ..self.options.clone() };
        self.session = ChatSession::new(&self.card, options);
        *self.session.history_mut() = history;
    }

    fn reply_events(&mut self, events: Vec<ReplyEvent>, now: f64, effects: &mut Vec<Effect>) {
        for event in events {
            let Some(reply) = self.reply.as_mut() else { return };
            match event {
                ReplyEvent::Expression(emotion) => reply.marker = Some(emotion),
                ReplyEvent::Pause(seconds) => reply.pause = (reply.pause + seconds).min(MAX_PAUSE),
                ReplyEvent::UnknownTag(_) => {}
                ReplyEvent::Speech(text) => {
                    let seq = reply.segments.len();
                    reply.segments.push(Segment {
                        text: text.clone(),
                        marker: reply.marker.take(),
                        pause: std::mem::take(&mut reply.pause),
                        start: None,
                        end: None,
                        pushed: 0,
                        early: Vec::new(),
                        held: Vec::new(),
                        hold: None,
                        received: 0,
                        synthesized: false,
                    });
                    if reply.latencies.first_sentence.is_none() {
                        reply.latencies.first_sentence = reply.since(now);
                    }
                    if self.voice.speaks() {
                        let language = voice_language(script_language(&text).unwrap_or(reply.language));
                        effects.push(Effect::Speak(SpeechJob { turn: reply.turn, seq, text, language }));
                    } else {
                        self.speech_done(seq);
                    }
                }
            }
        }
    }

    /// Pushes `samples` to the playout and their frames to the cues.
    fn emit(&mut self, samples: &[f32]) {
        // The analysis follows on from the samples pushed before (a piece
        // need not end on a frame); after a cut it starts over there.
        if self.analyzer.end_position() != self.playout.end() {
            self.analyzer.reset(self.playout.end());
        }
        let frames = self.analyzer.push(samples);
        cues::lock(&self.cues).push_frames(frames);
        self.playout.push(samples);
    }

    /// Starts segment `seq` (the one playing): its pause (silence, when
    /// a voice speaks: without one the text shows at once), its position
    /// and its expression.
    fn start_segment(&mut self, seq: usize) {
        let Some(reply) = self.reply.as_ref() else { return };
        let pause = reply.segments[seq].pause;
        if pause > 0.0 && self.voice.speaks() {
            let n = (f64::from(pause) * f64::from(self.playout.sample_rate())).round() as usize;
            self.emit(&vec![0.0; n]);
        }
        if self.analyzer.end_position() != self.playout.end() {
            self.analyzer.reset(self.playout.end());
        }
        let start = self.playout.end();
        let Some(reply) = self.reply.as_mut() else { return };
        let segment = &mut reply.segments[seq];
        segment.start = Some(start);
        if let Some(marker) = segment.marker {
            reply.expression_at = Some(start);
            cues::lock(&self.cues).push(start, Cue::Expression(marker));
        }
        let held = std::mem::take(&mut segment.held);
        if !held.is_empty() {
            segment.pushed += held.len() as u64;
            self.emit(&held);
        }
    }

    /// How many samples of segment `seq` to hold before it starts: with a
    /// voice slower than real time (`speed` > 1), enough that the rest
    /// arrives before it is needed (the estimated length times `1 −
    /// 1/speed`, less what is still queued ahead of it).
    fn hold_for(&self, seq: usize) -> usize {
        let Some(reply) = self.reply.as_ref() else { return 0 };
        if self.speed <= 1.05 {
            return 0;
        }
        let rate = f64::from(self.playout.sample_rate());
        let estimate = reply.segments[seq].text.chars().count() as f64 * SECONDS_PER_CHAR;
        let queued = self.playout.queued() as f64 / rate;
        let lead = estimate * (1.0 - 1.0 / self.speed) - queued + HOLD_MARGIN;
        (lead.clamp(0.0, MAX_HOLD) * rate) as usize
    }

    fn play(&mut self, seq: usize, samples: &[f32]) {
        let started = self.reply.as_ref().is_some_and(|r| r.segments[seq].start.is_some());
        if !started {
            let hold = match self.reply.as_ref().and_then(|r| r.segments[seq].hold) {
                Some(hold) => hold,
                None => self.hold_for(seq),
            };
            let Some(reply) = self.reply.as_mut() else { return };
            let segment = &mut reply.segments[seq];
            segment.hold = Some(hold);
            segment.held.extend_from_slice(samples);
            if segment.held.len() >= hold {
                self.start_segment(seq);
            }
            return;
        }
        self.emit(samples);
        if let Some(reply) = self.reply.as_mut() {
            reply.segments[seq].pushed += samples.len() as u64;
        }
    }

    /// Segment `seq`'s speech is complete: if it is the one playing, it
    /// ends, and the segments after it that are ready follow.
    fn speech_done(&mut self, seq: usize) {
        let Some(reply) = self.reply.as_mut() else { return };
        let Some(segment) = reply.segments.get_mut(seq) else { return };
        segment.synthesized = true;
        if seq != reply.playing {
            return;
        }
        loop {
            let Some(reply) = self.reply.as_mut() else { return };
            let playing = reply.playing;
            let Some(segment) = reply.segments.get_mut(playing) else { break };
            let early = std::mem::take(&mut segment.early);
            let done = segment.synthesized;
            for piece in early {
                self.play(playing, &piece);
            }
            if !done {
                break;
            }
            self.end_segment(playing);
            if let Some(reply) = self.reply.as_mut() {
                reply.playing += 1;
            }
        }
        self.maybe_rest();
    }

    fn end_segment(&mut self, seq: usize) {
        let started = self.reply.as_ref().is_some_and(|r| r.segments[seq].start.is_some());
        if !started {
            self.start_segment(seq);
        }
        if let Some(frame) = self.analyzer.flush() {
            cues::lock(&self.cues).push_frames([frame]);
        }
        let end = self.playout.end();
        if let Some(reply) = self.reply.as_mut() {
            reply.segments[seq].end = Some(end);
        }
    }

    /// Once all the speech is in the playout, the face rests where it ends;
    /// an expression that starts there (a reply that is only a marker, or
    /// text without a voice) is kept until the next turn instead.
    fn maybe_rest(&mut self) {
        let Some(reply) = self.reply.as_mut() else { return };
        if reply.rested || !reply.complete() {
            return;
        }
        reply.rested = true;
        let end = reply.segments.last().and_then(|s| s.end).unwrap_or_else(|| self.playout.end());
        if reply.expression_at.is_some_and(|at| at >= end) {
            self.expression_held = true;
            return;
        }
        cues::lock(&self.cues).push(end, Cue::Rest);
    }

    /// Cuts the reply under way: its audio stops, its LLM stream and
    /// speech are cancelled, and the history keeps what was heard.
    fn interrupt(&mut self, now: f64, effects: &mut Vec<Effect>) {
        let Some(reply) = self.reply.as_ref() else { return };
        let cut = self.playout.cut();
        cues::lock(&self.cues).cut(cut.heard);
        self.expression_held = false;
        self.analyzer.reset(cut.end);
        if !reply.llm_done {
            effects.push(Effect::CancelLlm { turn: reply.turn });
        }
        effects.push(Effect::CancelSpeech);
        let rate = f64::from(self.playout.sample_rate());
        let said = heard_part(reply, cut.heard, rate, self.voice.speaks());
        // Nothing heard: the viewer's turn stays, and the next one joins it
        // (ChatSession joins turns of one role in a row).
        let raw = Some(said.raw).filter(|r| !r.trim().is_empty());
        self.finish_said(raw, said.shown, true, now);
    }

    /// Ends the reply that finished playing (`failed`: whose request
    /// failed, already taken back): the history keeps all of it, or, when
    /// the LLM failed midway, the sentences it got to (what was said; the
    /// turn counts as cut short).
    fn finish(&mut self, failed: bool, now: f64) {
        let Some(reply) = self.reply.as_ref() else { return };
        if failed {
            return self.finish_said(None, String::new(), false, now);
        }
        let shown = join_sentences(reply.segments.iter().map(|s| s.text.as_str()), reply.language);
        if reply.llm_failed {
            let said = heard_part(reply, u64::MAX, f64::from(self.playout.sample_rate()), false);
            return self.finish_said(Some(said.raw), shown, true, now);
        }
        let raw = reply.parser.raw_text().to_owned();
        self.finish_said(Some(raw), shown, false, now);
    }

    /// Ends the reply: the history keeps `raw` (`None`: leave it as it
    /// is), and the snapshot keeps the turn.
    fn finish_said(&mut self, raw: Option<String>, shown: String, interrupted: bool, _now: f64) {
        let Some(mut reply) = self.reply.take() else { return };
        let audio: u64 = reply.segments.iter().map(|s| s.pushed).sum();
        if audio > 0 && reply.synthesis > 0.0 {
            let seconds = audio as f64 / f64::from(self.playout.sample_rate());
            reply.latencies.real_time_factor = Some(reply.synthesis / seconds);
        }
        // An empty reply takes its viewer turn back (`assistant_turn`).
        let kept = match raw {
            Some(raw) if self.session.assistant_turn(&raw) => strip_kept(&raw),
            _ => String::new(),
        };
        let subtitle = if self.voice.speaks() { shown } else { reply.parser.display_text().to_owned() };
        self.records.push(TurnRecord {
            turn: reply.turn,
            user: reply.user.clone(),
            said: kept,
            interrupted,
            latencies: reply.latencies,
            error: reply.error.clone(),
        });
        self.last = Snapshot {
            phase: Phase::Listening,
            voice: self.voice.clone(),
            language: Some(self.session.language()),
            turn: Some(reply.turn),
            user: reply.user,
            subtitle,
            reply: reply.parser.display_text().to_owned(),
            interrupted,
            latencies: Some(reply.latencies),
            error: reply.error,
        };
    }
}

/// What the history kept of `raw` (as `assistant_turn` stores it).
fn strip_kept(raw: &str) -> String {
    vts_persona::llm::strip_think(raw).trim().to_owned()
}

/// What was heard of a reply cut at `heard`: the history's text (markers
/// included) and the subtitle's.
struct Heard {
    raw: String,
    shown: String,
}

/// The segments heard before `heard`: whole ones as they are, the one cut
/// in the middle up to the share of it heard (at a space where there is
/// one) and an ellipsis. Without a voice every segment written counts.
fn heard_part(reply: &Reply, heard: u64, rate: f64, voiced: bool) -> Heard {
    let mut raw = Vec::new();
    let mut shown = Vec::new();
    for segment in &reply.segments {
        let text = if !voiced {
            segment.text.clone()
        } else {
            let Some(start) = segment.start else { break };
            if heard < start || (heard == start && segment.pushed > 0) {
                break;
            }
            match segment.end {
                Some(end) if heard >= end => segment.text.clone(),
                _ => {
                    let estimate = segment.text.chars().count() as f64 * SECONDS_PER_CHAR * rate;
                    let total =
                        if segment.synthesized { segment.pushed as f64 } else { estimate.max(segment.pushed as f64) };
                    let share = ((heard - start) as f64 / total.max(1.0)).clamp(0.0, 1.0);
                    let part = cut_text(&segment.text, share);
                    if part.is_empty() {
                        break;
                    }
                    raw.push(with_marker(segment.marker, &format!("{part}…")));
                    shown.push(format!("{part}…"));
                    break;
                }
            }
        };
        raw.push(with_marker(segment.marker, &text));
        shown.push(text);
    }
    let join = |parts: &[String]| join_sentences(parts.iter().map(String::as_str), reply.language);
    Heard { raw: join(&raw), shown: join(&shown) }
}

fn with_marker(marker: Option<Emotion>, text: &str) -> String {
    match marker {
        Some(emotion) => format!("[{emotion}] {text}"),
        None => text.to_owned(),
    }
}

/// The first `share` of `text` by characters, ended at the last space
/// within it when it has one past its first half, trimmed.
fn cut_text(text: &str, share: f64) -> String {
    let chars: Vec<char> = text.chars().collect();
    let keep = ((chars.len() as f64 * share).ceil() as usize).min(chars.len());
    let mut end = keep;
    if keep < chars.len()
        && let Some(space) = chars[..keep].iter().rposition(|c| c.is_whitespace())
        && space * 2 >= keep
    {
        end = space;
    }
    chars[..end].iter().collect::<String>().trim().to_owned()
}

/// Joins sentences as they are written: with nothing between two Japanese
/// ones, else with a space (Korean, or a Korean sentence a small LLM wrote
/// into a Japanese reply). A sentence's language is its letters'
/// ([`script_language`]), else the session's.
fn join_sentences<'a>(sentences: impl IntoIterator<Item = &'a str>, session: Language) -> String {
    let mut joined = String::new();
    let mut before: Option<Language> = None;
    for sentence in sentences {
        let language = script_language(sentence).unwrap_or(session);
        if before.is_some_and(|b| !(b == Language::Japanese && language == Language::Japanese)) {
            joined.push(' ');
        }
        joined.push_str(sentence);
        before = Some(language);
    }
    joined
}

/// The language a sentence's letters are in: Hangul is Korean, kana is
/// Japanese, whichever there is more of; `None` with neither (kanji
/// alone, digits, Latin). A small LLM asked for Japanese can still write
/// a Korean sentence (and the other way round): the voice then speaks it
/// in the language it is written in, not in the session's, which would
/// garble it.
pub fn script_language(text: &str) -> Option<Language> {
    let (mut hangul, mut kana) = (0usize, 0usize);
    for c in text.chars() {
        match c {
            '\u{AC00}'..='\u{D7A3}' | '\u{1100}'..='\u{11FF}' | '\u{3130}'..='\u{318F}' => hangul += 1,
            '\u{3041}'..='\u{309F}' | '\u{30A0}'..='\u{30FF}' | '\u{31F0}'..='\u{31FF}' | '\u{FF66}'..='\u{FF9D}' => {
                kana += 1
            }
            _ => {}
        }
    }
    match hangul.cmp(&kana) {
        std::cmp::Ordering::Greater => Some(Language::Korean),
        std::cmp::Ordering::Less => Some(Language::Japanese),
        std::cmp::Ordering::Equal => None,
    }
}

/// The voice's language for a card language.
pub fn voice_language(language: Language) -> vts_voice::Language {
    match language {
        Language::Korean => vts_voice::Language::Korean,
        Language::Japanese => vts_voice::Language::Japanese,
    }
}
