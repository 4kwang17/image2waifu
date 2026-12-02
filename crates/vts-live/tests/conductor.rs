//! The conductor driven step by step with a manual clock: a fake LLM is a
//! list of deltas, a fake voice a list of audio pieces, and the "sound
//! device" is the test rendering the playout.

use std::sync::Arc;
use std::time::Duration;

use vts_live::{
    Conductor, ConductorOptions, Cue, Cues, Effect, Event, ManualClock, Phase, Playout, SharedCues, SpeechJob, Turn,
    VoiceState,
};
use vts_persona::llm::Role;
use vts_persona::{Card, Emotion};

const RATE: u32 = 24_000;

fn card() -> Card {
    Card::from_json(include_str!("../../vts-persona/tests/data/card_ko.json")).unwrap()
}

struct Rig {
    conductor: Conductor,
    playout: Playout,
    clock: Arc<ManualClock>,
    cues: SharedCues,
}

impl Rig {
    fn new(voice: VoiceState) -> Self {
        let clock = Arc::new(ManualClock::new());
        let playout = Playout::new(RATE, clock.clone());
        let cues = Cues::shared(240);
        let mut conductor = Conductor::new(card(), ConductorOptions::default(), playout.clone(), cues.clone());
        conductor.handle(Event::Voice(voice), 0.0);
        Self { conductor, playout, clock, cues }
    }

    fn now(&self) -> f64 {
        use vts_live::Clock as _;
        self.clock.now()
    }

    fn send(&mut self, event: Event) -> Vec<Effect> {
        let now = self.now();
        let mut effects = self.conductor.handle(event, now);
        effects.extend(self.conductor.tick(now));
        effects
    }

    fn say(&mut self, text: &str) -> Vec<Effect> {
        let ended_at = self.now();
        self.send(Event::User(Turn { text: text.into(), language: None, ended_at }))
    }

    /// The device plays `ms` milliseconds (10 ms blocks, no delay).
    fn play(&mut self, ms: u64) {
        let mut block = vec![0.0; (RATE / 100) as usize];
        for _ in 0..ms / 10 {
            self.playout.render(&mut block, 0.0);
            self.clock.advance(Duration::from_millis(10));
            let now = self.now();
            self.conductor.tick(now);
        }
    }

    fn wait(&mut self, ms: u64) {
        self.clock.advance(Duration::from_millis(ms));
    }
}

/// A quarter second of a vowel-like tone.
fn audio(seconds: f32) -> Vec<f32> {
    let n = (seconds * RATE as f32) as usize;
    (0..n)
        .map(|i| {
            let t = i as f32 / RATE as f32;
            0.2 * (2.0 * std::f32::consts::PI * 220.0 * t).sin() + 0.1 * (2.0 * std::f32::consts::PI * 880.0 * t).sin()
        })
        .collect()
}

fn speaks(effects: &[Effect]) -> Vec<(usize, String)> {
    effects
        .iter()
        .filter_map(|e| match e {
            Effect::Speak(SpeechJob { seq, text, .. }) => Some((*seq, text.clone())),
            _ => None,
        })
        .collect()
}

fn turn_of(effects: &[Effect]) -> u64 {
    effects
        .iter()
        .find_map(|e| match e {
            Effect::StartLlm { turn, .. } => Some(*turn),
            _ => None,
        })
        .expect("a StartLlm effect")
}

#[test]
fn the_first_sentence_is_spoken_while_the_llm_still_writes_and_the_order_holds() {
    let mut rig = Rig::new(VoiceState::Ready("test".into()));
    let effects = rig.say("안녕!");
    let turn = turn_of(&effects);
    assert_eq!(rig.conductor.phase(), Phase::Thinking);
    rig.wait(400);
    let effects = rig.send(Event::LlmDelta { turn, text: "[smile] 어서 와! 오늘은 ".into() });
    assert_eq!(speaks(&effects), [(0, "어서 와!".to_owned())], "spoken before the reply is complete");
    rig.wait(300);
    let effects = rig.send(Event::LlmDelta { turn, text: "날씨가 좋네. [sad] 그런데 비가 올까?".into() });
    assert_eq!(speaks(&effects), [(1, "오늘은 날씨가 좋네.".to_owned())]);
    let effects = rig.send(Event::LlmDone { turn });
    assert_eq!(speaks(&effects), [(2, "그런데 비가 올까?".to_owned())]);

    // The voice hands over the second sentence's first piece early: it
    // waits for the first sentence.
    rig.wait(500);
    rig.send(Event::Audio { turn, seq: 1, samples: audio(0.25) });
    assert_eq!(rig.playout.end(), 0, "nothing plays out of order");
    rig.send(Event::Audio { turn, seq: 0, samples: audio(0.3) });
    let first = rig.playout.end();
    assert_eq!(first, 7200);
    rig.send(Event::SpeechDone { turn, seq: 0 });
    assert_eq!(rig.playout.end(), first + 6000, "the early piece follows");
    rig.send(Event::Audio { turn, seq: 1, samples: audio(0.25) });
    rig.send(Event::SpeechDone { turn, seq: 1 });
    rig.send(Event::Audio { turn, seq: 2, samples: audio(0.5) });
    rig.send(Event::SpeechDone { turn, seq: 2 });
    let end = rig.playout.end();
    assert_eq!(end, 7200 + 12_000 + 12_000);

    // The expressions sit where their sentences start; the face rests
    // where the speech ends.
    {
        let mut cues = vts_live::cues::lock(&rig.cues);
        assert_eq!(cues.advance(0).cues, [Cue::Expression(Emotion::Smile)]);
        assert!(cues.advance(19_199).cues.is_empty());
        assert_eq!(cues.advance(19_200).cues, [Cue::Expression(Emotion::Sad)]);
        assert_eq!(cues.advance(end).cues, [Cue::Rest]);
    }

    // Nothing heard yet: still thinking. Then the device plays.
    let snapshot = rig.conductor.snapshot();
    assert_eq!((snapshot.phase, snapshot.subtitle.as_str()), (Phase::Thinking, ""));
    let latencies = snapshot.latencies.unwrap();
    assert_eq!(latencies.first_token, Some(0.4));
    assert_eq!(latencies.first_sentence, Some(0.4));
    assert!((latencies.first_audio.unwrap() - 1.2).abs() < 1e-9);
    rig.play(100);
    let snapshot = rig.conductor.snapshot();
    assert_eq!(snapshot.phase, Phase::Speaking);
    assert!((snapshot.latencies.unwrap().first_sound.unwrap() - 1.21).abs() < 1e-9);
    assert_eq!(snapshot.subtitle, "어서 와!");
    rig.play(400);
    assert_eq!(rig.conductor.snapshot().subtitle, "어서 와! 오늘은 날씨가 좋네.");
    rig.play(900);
    let snapshot = rig.conductor.snapshot();
    assert_eq!(snapshot.phase, Phase::Listening, "{snapshot:?}");
    assert_eq!(snapshot.subtitle, "어서 와! 오늘은 날씨가 좋네. 그런데 비가 올까?");
    let history: Vec<(Role, String)> =
        rig.conductor.session().history().turns().iter().map(|t| (t.role, t.text.clone())).collect();
    assert_eq!(
        history,
        [
            (Role::User, "안녕!".to_owned()),
            (Role::Assistant, "[smile] 어서 와! 오늘은 날씨가 좋네. [sad] 그런데 비가 올까?".to_owned())
        ]
    );
    let record = &rig.conductor.records()[0];
    assert!(!record.interrupted && record.error.is_none());
}

#[test]
fn a_new_turn_cuts_the_reply_and_the_history_keeps_what_was_heard() {
    let mut rig = Rig::new(VoiceState::Ready("test".into()));
    let turn = turn_of(&rig.say("이야기 해 줘"));
    rig.send(Event::LlmDelta {
        turn,
        text: "[smile] 옛날 옛적에 등불지기가 살았어. 그 등불은 아주 밝았어. 그리고 ".into(),
    });
    rig.send(Event::Audio { turn, seq: 0, samples: audio(1.0) });
    rig.send(Event::SpeechDone { turn, seq: 0 });
    rig.send(Event::Audio { turn, seq: 1, samples: audio(0.5) });
    rig.play(1000);
    assert_eq!(rig.conductor.phase(), Phase::Speaking);
    let heard_before = rig.playout.heard();
    assert_eq!(heard_before, 24_000);

    // Barge-in: the user speaks while she does.
    let effects = rig.say("잠깐만!");
    let cancelled: Vec<&Effect> = effects.iter().filter(|e| !matches!(e, Effect::StartLlm { .. })).collect();
    assert_eq!(cancelled, [&Effect::CancelLlm { turn }, &Effect::CancelSpeech]);
    let next = turn_of(&effects);
    assert_eq!(next, turn + 1);
    // The audio stops at once (a 5 ms fade), and the rest is gone.
    assert_eq!(rig.playout.end(), heard_before + vts_live::FADE_SAMPLES as u64);
    {
        let mut cues = vts_live::cues::lock(&rig.cues);
        assert!(cues.frames().all(|f| f.pos < heard_before), "frames not heard are dropped");
        // (Nothing took the smile at the start yet: no UI here.)
        assert_eq!(cues.advance(heard_before).cues, [Cue::Expression(Emotion::Smile), Cue::Rest]);
    }
    // What the old turn still sends is ignored.
    rig.send(Event::LlmDelta { turn, text: "어느 날 밤이었어.".into() });
    rig.send(Event::Audio { turn, seq: 1, samples: audio(0.5) });
    assert_eq!(rig.playout.end(), heard_before + vts_live::FADE_SAMPLES as u64);

    // The first sentence (1 s) was heard whole, nothing of the second
    // (it starts at 24 000, where it was cut).
    let record = &rig.conductor.records()[0];
    assert!(record.interrupted);
    assert_eq!(record.said, "[smile] 옛날 옛적에 등불지기가 살았어.");
    let snapshot = rig.conductor.snapshot();
    assert_eq!((snapshot.phase, snapshot.user.as_str()), (Phase::Thinking, "잠깐만!"));
    let roles: Vec<Role> = rig.conductor.session().history().turns().iter().map(|t| t.role).collect();
    assert_eq!(roles, [Role::User, Role::Assistant, Role::User]);
}

#[test]
fn a_sentence_cut_halfway_is_kept_up_to_where_it_was_heard() {
    let mut rig = Rig::new(VoiceState::Ready("test".into()));
    let turn = turn_of(&rig.say("노래해 줘"));
    rig.send(Event::LlmDelta {
        turn, text: "반짝반짝 작은 별 아름답게 비치네 동쪽 하늘에서도 서쪽 하늘에서도".into()
    });
    rig.send(Event::LlmDone { turn });
    rig.send(Event::Audio { turn, seq: 0, samples: audio(2.0) });
    rig.send(Event::SpeechDone { turn, seq: 0 });
    rig.play(1000);
    rig.send(Event::Stop);
    let record = &rig.conductor.records()[0];
    assert!(record.interrupted);
    assert!(record.said.ends_with('…'), "{}", record.said);
    let kept = record.said.trim_end_matches('…');
    assert!("반짝반짝 작은 별 아름답게 비치네 동쪽 하늘에서도 서쪽 하늘에서도".starts_with(kept), "{kept}");
    let share = kept.chars().count() as f32 / 38.0;
    assert!((0.3..=0.6).contains(&share), "about half: {kept}");
    assert_eq!(rig.conductor.phase(), Phase::Listening);
    assert!(rig.conductor.snapshot().interrupted);
}

#[test]
fn a_stop_before_anything_is_heard_keeps_the_user_turn_for_the_next() {
    let mut rig = Rig::new(VoiceState::Ready("test".into()));
    let turn = turn_of(&rig.say("첫 번째 질문"));
    rig.send(Event::LlmDelta { turn, text: "음, 그러니까".into() });
    let effects = rig.send(Event::Stop);
    assert_eq!(effects, [Effect::CancelLlm { turn }, Effect::CancelSpeech]);
    assert_eq!(rig.conductor.records()[0].said, "");
    let effects = rig.say("두 번째 질문");
    let request = effects
        .iter()
        .find_map(|e| match e {
            Effect::StartLlm { request, .. } => Some(request.clone()),
            _ => None,
        })
        .unwrap();
    let last = request.messages.last().unwrap();
    assert_eq!((last.role, last.text()), (Role::User, "첫 번째 질문\n두 번째 질문".to_owned()));
    // A stop with nothing under way does nothing.
    rig.send(Event::Stop);
    assert!(rig.send(Event::Stop).is_empty());
}

#[test]
fn a_failed_request_is_taken_back_and_shown() {
    let mut rig = Rig::new(VoiceState::Ready("test".into()));
    let turn = turn_of(&rig.say("안녕"));
    rig.send(Event::LlmFailed { turn, error: "cannot connect".into() });
    assert!(rig.conductor.session().history().is_empty());
    let snapshot = rig.conductor.snapshot();
    assert_eq!(snapshot.phase, Phase::Listening);
    assert!(snapshot.error.unwrap().contains("cannot connect"));
}

#[test]
fn without_a_voice_the_reply_is_text_and_ends_with_the_stream() {
    let mut rig = Rig::new(VoiceState::Off);
    let turn = turn_of(&rig.say("안녕"));
    let effects = rig.send(Event::LlmDelta { turn, text: "[smile] 어서 와! 반가워.".into() });
    assert!(speaks(&effects).is_empty());
    assert_eq!(rig.conductor.snapshot().subtitle, "어서 와! 반가워.");
    rig.send(Event::LlmDone { turn });
    let snapshot = rig.conductor.snapshot();
    assert_eq!(snapshot.phase, Phase::Listening);
    assert_eq!(snapshot.subtitle, "어서 와! 반가워.");
    assert_eq!(rig.conductor.records()[0].said, "[smile] 어서 와! 반가워.");
}

#[test]
fn a_voice_that_fails_to_load_turns_the_waiting_speech_into_text() {
    let mut rig = Rig::new(VoiceState::Loading);
    let turn = turn_of(&rig.say("안녕"));
    let effects = rig.send(Event::LlmDelta { turn, text: "어서 와! 반가워.".into() });
    assert_eq!(speaks(&effects).len(), 1, "sent to the voice while it loads");
    rig.send(Event::Voice(VoiceState::Failed("no checkpoint".into())));
    rig.send(Event::LlmDone { turn });
    assert_eq!(rig.conductor.phase(), Phase::Listening);
    assert_eq!(rig.conductor.records()[0].said, "어서 와! 반가워.");
}

#[test]
fn a_pause_is_silence_before_the_next_sentence() {
    let mut rig = Rig::new(VoiceState::Ready("test".into()));
    let turn = turn_of(&rig.say("안녕"));
    rig.send(Event::LlmDelta { turn, text: "음... [pause 0.5] 그래, 좋아.".into() });
    rig.send(Event::LlmDone { turn });
    rig.send(Event::Audio { turn, seq: 0, samples: audio(0.2) });
    rig.send(Event::SpeechDone { turn, seq: 0 });
    rig.send(Event::Audio { turn, seq: 1, samples: audio(0.2) });
    rig.send(Event::SpeechDone { turn, seq: 1 });
    assert_eq!(rig.playout.end(), 4800 + 12_000 + 4800);
    let frames: Vec<_> = vts_live::cues::lock(&rig.cues).frames().copied().collect();
    let silent = frames.iter().filter(|f| f.pos >= 4800 + 1200 && f.pos < 16_800).all(|f| f.level == 0.0);
    assert!(silent, "the pause has a closed mouth");
}

#[test]
fn the_reply_follows_the_language_the_user_spoke() {
    let mut rig = Rig::new(VoiceState::Ready("test".into()));
    assert_eq!(rig.conductor.language(), vts_persona::Language::Korean);
    let ended_at = rig.now();
    let effects = rig.send(Event::User(Turn {
        text: "こんにちは".into(),
        language: Some(vts_persona::Language::Japanese),
        ended_at,
    }));
    let turn = turn_of(&effects);
    assert_eq!(rig.conductor.language(), vts_persona::Language::Japanese);
    let effects = rig.send(Event::LlmDelta { turn, text: "こんにちは！ 元気？".into() });
    let job = effects.iter().find_map(|e| if let Effect::Speak(job) = e { Some(job.clone()) } else { None }).unwrap();
    assert_eq!(job.language, vts_voice::Language::Japanese);
    assert_eq!(rig.conductor.session().history().len(), 1, "the history carried over");
    // A sentence written in Korean all the same (small LLMs do) is spoken
    // as Korean; kanji alone keeps the session's language.
    let effects = rig.send(Event::LlmDelta { turn, text: "오늘도 꽃을 심었어. 今日。".into() });
    let jobs: Vec<_> =
        effects.iter().filter_map(|e| if let Effect::Speak(job) = e { Some(job.clone()) } else { None }).collect();
    assert_eq!(jobs[0].language, vts_voice::Language::Korean, "{jobs:?}");
    assert_eq!(vts_live::script_language("今日"), None);
    assert_eq!(vts_live::script_language("そんな 소중한 순간들을"), Some(vts_persona::Language::Korean));
    assert_eq!(vts_live::script_language("今日も穏やかな朝"), Some(vts_persona::Language::Japanese));
}

#[test]
fn a_voice_slower_than_real_time_is_buffered_before_each_sentence() {
    let mut rig = Rig::new(VoiceState::Ready("test".into()));
    rig.send(Event::VoiceSpeed(1.5));
    let turn = turn_of(&rig.say("안녕"));
    // Ten characters, about 1.2 s: hold 1.2 × (1 − 1/1.5) + 0.08 = 0.48 s.
    rig.send(Event::LlmDelta { turn, text: "오늘 맑은 날이야.".into() });
    rig.send(Event::LlmDone { turn });
    for _ in 0..4 {
        rig.send(Event::Audio { turn, seq: 0, samples: audio(0.1) });
    }
    assert_eq!(rig.playout.end(), 0, "held back");
    assert!(rig.conductor.snapshot().latencies.unwrap().first_audio.is_some(), "the audio is ready all the same");
    rig.send(Event::Audio { turn, seq: 0, samples: audio(0.1) });
    assert_eq!(rig.playout.end(), 12_000, "started with half a second in hand");
    rig.send(Event::Audio { turn, seq: 0, samples: audio(0.1) });
    assert_eq!(rig.playout.end(), 14_400, "then played as it comes");
    // The voice measured itself faster than real time: no more holding.
    rig.send(Event::SpeechTime { turn, seq: 0, seconds: 0.1 });
    rig.send(Event::SpeechDone { turn, seq: 0 });
    let turn = turn_of(&rig.say("또"));
    rig.send(Event::LlmDelta { turn, text: "응, 좋아. 그럼 또 보자.".into() });
    rig.send(Event::Audio { turn, seq: 0, samples: audio(0.1) });
    // (The new turn cut the old reply: the playout ends at its fade.)
    assert_eq!(rig.playout.end(), vts_live::FADE_SAMPLES as u64 + 2400, "started at once");
    // A segment shorter than its hold starts when its speech is complete.
    let mut rig = Rig::new(VoiceState::Ready("test".into()));
    rig.send(Event::VoiceSpeed(3.0));
    let turn = turn_of(&rig.say("안녕"));
    rig.send(Event::LlmDelta { turn, text: "아주 아주 긴 문장이 될 줄 알았지만 아니야.".into() });
    rig.send(Event::LlmDone { turn });
    rig.send(Event::Audio { turn, seq: 0, samples: audio(0.2) });
    assert_eq!(rig.playout.end(), 0);
    rig.send(Event::SpeechDone { turn, seq: 0 });
    assert_eq!(rig.playout.end(), 4800);
}
