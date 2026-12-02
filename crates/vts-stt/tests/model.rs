//! Whisper end to end, against transformers and on the listener. Needs the
//! checkpoints in the Hugging Face cache and the voice clips in
//! `workspace/out/integrate`; each test says it is skipped when they are
//! absent. Heavy: run with `--release` (docs/design/stt.md, "Tests").

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use serde_json::Value;
use vts_stt::audio::Audio;
use vts_stt::listener::{Discard, Event, Listener, ListenerConfig, Source};
use vts_stt::vad::VadConfig;
use vts_stt::{LanguageChoice, LoadOptions, ModelId, TranscribeOptions, Transcriber, cer, hub};

/// One model in memory at a time: each already uses every core.
fn turn() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(|e| e.into_inner())
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn load(repo: &str) -> Option<Transcriber> {
    let Ok(dir) = hub::find_snapshot(repo) else {
        eprintln!("skipped: {repo} is not in the Hugging Face cache");
        return None;
    };
    Some(Transcriber::load(&dir, &LoadOptions::default()).expect("the checkpoint loads"))
}

fn clip(rel: &str) -> Option<Audio> {
    let path = repo_root().join(rel);
    if !path.is_file() {
        eprintln!("skipped: no {}", path.display());
        return None;
    }
    Some(Audio::read_wav(&path).unwrap().to_16k())
}

#[test]
fn tokens_match_transformers() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/transformers_tokens.json")).unwrap();
    let clips = fixture["clips"].as_array().unwrap();
    let mut models: Vec<&str> = clips.iter().map(|c| c["model"].as_str().unwrap()).collect();
    models.dedup();
    for repo in models {
        let _turn = turn();
        let Some(t) = load(repo) else { continue };
        for c in clips.iter().filter(|c| c["model"] == repo) {
            let Some(audio) = clip(c["wav"].as_str().unwrap()) else { continue };
            let lang = c["lang"].as_str().unwrap();
            let r = t.transcribe(&audio.samples, &TranscribeOptions::language(lang)).unwrap();
            let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            eprintln!("{repo} {}: {} (RTF {:.2})", c["wav"], r.text, r.real_time_factor());
            assert_eq!(r.tokens, want, "{repo} {}: {:?} vs {:?}", c["wav"], r.text, c["text"]);
            assert_eq!(r.text, c["text"].as_str().unwrap());
            assert_eq!(r.temperature, 0.0);
            if cfg!(debug_assertions) {
                break; // one clip per model in a debug build
            }
        }
    }
}

#[test]
fn language_is_detected_among_korean_and_japanese() {
    let _turn = turn();
    let Some(t) = load(ModelId::Small.repo_id()) else { return };
    for (rel, want) in
        [("workspace/out/integrate/voice/luna.wav", "ko"), ("workspace/out/integrate/voice/luna-design-ja.wav", "ja")]
    {
        let Some(audio) = clip(rel) else { continue };
        let r = t.transcribe(&audio.samples, &TranscribeOptions::default()).unwrap();
        eprintln!("{rel}: {} ({:.3}) {}", r.language, r.language_probability, r.text);
        assert_eq!(r.language, want);
        assert!(r.language_probability > 0.9);
        assert!(r.confidence() > 0.5);
        // Detected or fixed, the text is the same.
        let fixed = t.transcribe(&audio.samples, &TranscribeOptions::language(want)).unwrap();
        assert_eq!(fixed.tokens, r.tokens);
    }
}

#[test]
fn silence_and_noise_hold_no_words() {
    let _turn = turn();
    let Some(t) = load(ModelId::Small.repo_id()) else { return };
    let silence = vec![0f32; 16_000 * 3];
    let mut state = 1u64;
    let noise: Vec<f32> = (0..16_000 * 3)
        .map(|_| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.01
        })
        .collect();
    for (name, audio) in [("silence", silence), ("noise", noise)] {
        let r = t.transcribe(&audio, &TranscribeOptions::language("ko")).unwrap();
        eprintln!(
            "{name}: {:?} no-speech {:.2} logprob {:.2} skipped {}",
            r.text, r.no_speech_prob, r.avg_logprob, r.no_speech
        );
        // Whisper may invent a sentence here (the listener's stricter rule
        // catches it; transformers' own may not).
        assert_eq!(ListenerConfig::default().judge(&r), Some(Discard::NoSpeech), "{name}: {:?}", r.text);
    }
    assert!(t.transcribe(&vec![0.0; 16_000 * 31], &TranscribeOptions::default()).is_err(), "over 30 s");
}

/// A conversation in a file: a Korean turn, a pause, a Japanese turn, over
/// a little noise. The listener finds both turns and their languages.
#[test]
fn the_listener_hears_two_turns_from_a_file() {
    let _turn = turn();
    let (Some(ko), Some(ja)) =
        (clip("workspace/out/integrate/voice/luna.wav"), clip("workspace/out/integrate/voice/luna-design-ja.wav"))
    else {
        return;
    };
    let Some(t) = load(ModelId::Small.repo_id()) else { return };
    let mut samples = vec![0f32; 8000];
    samples.extend(&ko.samples);
    samples.extend(vec![0f32; 24_000]);
    samples.extend(&ja.samples);
    samples.extend(vec![0f32; 16_000]);
    let mut state = 7u64;
    for s in &mut samples {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        *s += ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.002;
    }
    let ko_end = (8000 + ko.samples.len()) as f64 / 16_000.0;
    let ja_start = ko_end + 1.5;
    let config = ListenerConfig { transcribe: TranscribeOptions::default(), ..ListenerConfig::default() };
    let source = Source::Samples { audio: Audio::new(samples.clone(), 16_000), realtime: false };
    let listener = Listener::start(t, source, config.clone()).unwrap();
    let events: Vec<Event> = listener.events().iter().collect();
    let t = listener.wait().expect("the transcriber comes back");
    let utterances: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            Event::Utterance(u) => Some(u),
            _ => None,
        })
        .collect();
    for e in &events {
        eprintln!("{e:?}");
    }
    assert!(matches!(events.first(), Some(Event::Started { .. })));
    assert!(matches!(events.last(), Some(Event::Finished)));
    // The clips pause for 0.6 to 1.1 s between phrases, longer than the
    // end-of-turn silence: each phrase is its own turn. Together they are
    // the two clips, in their languages.
    assert!(utterances.len() >= 2, "{events:?}");
    let started = events.iter().filter(|e| matches!(e, Event::SpeechStarted { .. })).count();
    assert_eq!(started, utterances.len());
    let korean: Vec<_> = utterances.iter().filter(|u| u.end <= ko_end + 0.3).collect();
    let japanese: Vec<_> = utterances.iter().filter(|u| u.start >= ko_end).collect();
    assert_eq!(korean.len() + japanese.len(), utterances.len());
    assert!(korean.iter().all(|u| u.language == "ko") && japanese.iter().all(|u| u.language == "ja"));
    assert!(korean[0].start < 0.8 && (korean.last().unwrap().end - ko_end).abs() < 0.6);
    assert!((japanese[0].start - ja_start).abs() < 0.6, "{:?}", (japanese[0].start, ja_start));
    let text = |us: &[&&vts_stt::listener::Utterance]| us.iter().map(|u| u.text.as_str()).collect::<Vec<_>>().join(" ");
    assert!(
        cer::cer(
            "안녕하세요, 오늘은 정말 아름다운 밤이에요. 어제 보았던 꽃이 아직 꽃을 피우는 것 같아요.",
            &text(&korean)
        ) < 0.1
    );
    assert!(
        cer::cer("こんばんは、皆さん。今夜もランタンを灯して、一緒にゆっくりお話ししましょうね。", &text(&japanese))
            < 0.2
    );
    for u in &utterances {
        assert!(u.transcribe_secs > 0.0 && u.confidence > 0.5 && !u.cut);
    }

    // With a longer end-of-turn silence the Korean clip is one turn.
    let long = ListenerConfig { vad: VadConfig { end_silence_ms: 1500, ..VadConfig::default() }, ..config.clone() };
    let source = Source::Samples { audio: Audio::new(samples.clone(), 16_000), realtime: false };
    let listener = Listener::start(t, source, long).unwrap();
    let events: Vec<Event> = listener.events().iter().collect();
    let t = listener.wait().unwrap();
    let first = events.iter().find_map(|e| match e {
        Event::Utterance(u) => Some(u.clone()),
        _ => None,
    });
    let first = first.expect("an utterance");
    assert!(
        cer::cer(
            "안녕하세요, 오늘은 정말 아름다운 밤이에요. 어제 보았던 꽃이 아직 꽃을 피우는 것 같아요.",
            &first.text
        ) < 0.1,
        "{first:?}"
    );

    // Muted from the start: the same audio gives nothing, not even a start.
    let source = Source::Samples { audio: Audio::new(samples, 16_000), realtime: false };
    let listener = Listener::start(t, source, ListenerConfig { muted: true, ..config }).unwrap();
    let events: Vec<Event> = listener.events().iter().collect();
    listener.wait();
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::Utterance(_) | Event::SpeechStarted { .. } | Event::Discarded { .. })),
        "{events:?}"
    );
}

#[test]
fn a_fixed_language_the_model_lacks_is_refused() {
    let _turn = turn();
    let Some(t) = load(ModelId::Small.repo_id()) else { return };
    let mut opts = TranscribeOptions::default();
    opts.decode.language = LanguageChoice::Fixed("xx".into());
    assert!(t.transcribe(&[0.0; 16_000], &opts).unwrap_err().to_string().contains("xx"));
    let config = ListenerConfig { transcribe: opts, ..ListenerConfig::default() };
    let source = Source::Samples { audio: Audio::new(vec![0.0; 1600], 16_000), realtime: false };
    assert!(Listener::start(t, source, config).is_err());
}

/// Half-duplex at the pace of real time: while the "character" speaks (the
/// Japanese clip stands in for its voice coming back from the speakers),
/// the listener ignores the microphone, then hears the user again.
#[test]
fn half_duplex_ignores_the_character_speaking() {
    let _turn = turn();
    let (Some(ko), Some(ja)) =
        (clip("workspace/out/integrate/voice/luna.wav"), clip("workspace/out/integrate/voice/luna-design-ja.wav"))
    else {
        return;
    };
    let Some(t) = load(ModelId::Small.repo_id()) else { return };
    // 0.5 s quiet, the Japanese clip (the character), 1 s quiet, the Korean
    // clip (the user), 1 s quiet.
    let mut samples = vec![0f32; 8000];
    samples.extend(&ja.samples);
    let ja_end = samples.len() as f64 / 16_000.0;
    samples.extend(vec![0f32; 16_000]);
    let ko_start = samples.len() as f64 / 16_000.0;
    samples.extend(&ko.samples);
    samples.extend(vec![0f32; 16_000]);
    let config = ListenerConfig { transcribe: TranscribeOptions::default(), ..ListenerConfig::default() };
    let source = Source::Samples { audio: Audio::new(samples, 16_000), realtime: true };
    let listener = Listener::start(t, source, config).unwrap();
    let handle = listener.handle();
    // The character speaks from the start until its clip ends; the echo
    // tail (300 ms) follows.
    handle.set_speaking(true);
    let began = std::time::Instant::now();
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs_f64(ja_end + 0.05));
        handle.set_speaking(false);
    });
    let events: Vec<Event> = listener.events().iter().collect();
    listener.wait();
    for e in &events {
        eprintln!("{e:?}");
    }
    eprintln!("{:.1} s for {:.1} s of audio", began.elapsed().as_secs_f64(), ko_start + ko.duration_secs() + 1.0);
    let utterances: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            Event::Utterance(u) => Some(u),
            _ => None,
        })
        .collect();
    assert!(!utterances.is_empty());
    assert!(utterances.iter().all(|u| u.language == "ko" && u.start >= ko_start - 0.3), "{utterances:?}");
    let text = utterances.iter().map(|u| u.text.as_str()).collect::<Vec<_>>().join(" ");
    assert!(
        cer::cer("안녕하세요, 오늘은 정말 아름다운 밤이에요. 어제 보았던 꽃이 아직 꽃을 피우는 것 같아요.", &text)
            < 0.1
    );
    // At the pace of real time the end of speech lands on the wall clock
    // where the audio put it.
    for u in &utterances {
        let on_clock = u.ended_at.duration_since(began).as_secs_f64();
        assert!((on_clock - u.end).abs() < 0.3, "ended at {on_clock:.2} s on the clock, {:.2} s in the audio", u.end);
    }
    let early = events.iter().any(|e| matches!(e, Event::SpeechStarted { at } if *at < ja_end));
    assert!(!early, "nothing starts while the character speaks: {events:?}");
}

/// The encoder's output and the logits after the prompt against
/// transformers (`dump_whisper.py model`, in `workspace/out/stt/fixtures`).
#[test]
fn encoder_and_logits_match_transformers() {
    let dir = repo_root().join("workspace/out/stt/fixtures");
    for (repo, dump, wav) in [
        (ModelId::Small.repo_id(), "model-small.json", "voice-luna.wav"),
        (ModelId::LargeV3Turbo.repo_id(), "model-turbo.json", "voice-luna-design-ja.wav"),
    ] {
        let Ok(text) = std::fs::read_to_string(dir.join(dump)) else {
            eprintln!("skipped: no {dump}");
            continue;
        };
        let _turn = turn();
        let Some(t) = load(repo) else { continue };
        let want: Value = serde_json::from_str(&text).unwrap();
        let audio = Audio::read_wav(dir.join(wav)).unwrap();
        let enc = t.encode(&t.features(&audio.samples), vts_stt::mel::CHUNK_FRAMES).unwrap();
        let enc: Vec<Vec<f32>> = enc.squeeze(0).unwrap().to_vec2().unwrap();
        let floats = |v: &Value| v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect::<Vec<_>>();
        let scale = enc.iter().flatten().fold(0f32, |m, &x| m.max(x.abs()));
        let mut worst = 0f32;
        for (key, row) in [("first", 0), ("frame100", 100), ("last", enc.len() - 1)] {
            for (a, b) in enc[row][..8].iter().zip(floats(&want["encoder"][key])) {
                worst = worst.max((a - b).abs() / scale);
            }
        }
        let n = enc.len() * enc[0].len();
        let mean = enc.iter().flatten().sum::<f32>() / n as f32;
        let prompt: Vec<u32> = want["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let logits = t.logits(&t.encode(&t.features(&audio.samples), 3000).unwrap(), &prompt).unwrap();
        let top = |row: &[f32]| {
            let mut idx: Vec<usize> = (0..row.len()).collect();
            idx.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
            idx.truncate(5);
            idx
        };
        let mut logit_err = 0f32;
        for (row, key) in [(0, "logits_sot"), (prompt.len() - 1, "logits_last")] {
            let ids: Vec<usize> =
                want[format!("{key}_top")].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
            assert_eq!(top(&logits[row]), ids, "{repo}: {key}");
            for (&i, v) in ids.iter().zip(floats(&want[format!("{key}_values")])) {
                logit_err = logit_err.max((logits[row][i] - v).abs() / v.abs().max(1.0));
            }
        }
        eprintln!(
            "{repo}: encoder max relative error {worst:.2e} (mean {mean:.5} vs {:.5}); top logits {logit_err:.2e}",
            want["encoder"]["mean"].as_f64().unwrap()
        );
        assert!(worst < 5e-4, "{repo}: encoder {worst}");
        assert!(logit_err < 1e-3, "{repo}: logits {logit_err}");
    }
}
