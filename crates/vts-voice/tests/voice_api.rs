//! The public voice API: profiles, languages, and "design once, then reuse"
//! end to end with the 0.6B Base model (skipped when it or the reference
//! clip fixture is absent; heavy: run with `--release`). The model runs on
//! the device `tests/common/mod.rs` picks.

mod common;

use std::path::PathBuf;

use vts_voice::{Audio, Checkpoint, Language, ReferenceClip, SAMPLE_RATE, SpeakOptions, Speaker, VoiceProfile};

#[test]
fn profile_round_trips_through_json() {
    let mut p = VoiceProfile::new("mika");
    p.description = "A bright, cheerful young woman's voice.".into();
    p.reference = Some(ReferenceClip {
        audio: "mika.wav".into(),
        text: "안녕하세요!".into(),
        language: Language::Korean,
        seed: Some(7),
        frames: vec![[1; 16], [2047; 16]],
    });
    p.set_embedding("Qwen/Qwen3-TTS-12Hz-0.6B-Base", vec![0.5, -0.25]);
    p.set_embedding("Qwen/Qwen3-TTS-12Hz-0.6B-Base", vec![1.0, 2.0]);
    assert_eq!(p.embeddings.len(), 1, "set_embedding replaces");
    let json = p.to_json();
    assert!(json.contains("\"language\": \"korean\""));
    let back = VoiceProfile::from_json(&json).unwrap();
    assert_eq!(back, p);
    assert_eq!(back.embedding("Qwen/Qwen3-TTS-12Hz-0.6B-Base"), Some(&[1.0f32, 2.0][..]));
    assert_eq!(back.embedding("Qwen/Qwen3-TTS-12Hz-1.7B-Base"), None);

    // A minimal profile leaves the optional parts out.
    let bare = VoiceProfile::new("x").to_json();
    assert!(!bare.contains("reference") && !bare.contains("embeddings"));
    // Unknown fields, other formats and future versions are refused.
    assert!(VoiceProfile::from_json(&json.replacen("\"name\"", "\"nmae\"", 1)).is_err());
    assert!(VoiceProfile::from_json(&json.replacen("\"vts-voice\"", "\"other\"", 1)).is_err());
    assert!(VoiceProfile::from_json(&json.replacen("\"version\": 1", "\"version\": 2", 1)).is_err());
}

#[test]
fn languages_parse_and_map_to_codec_names() {
    assert_eq!(Language::parse("ko"), Some(Language::Korean));
    assert_eq!(Language::parse("Japanese"), Some(Language::Japanese));
    assert_eq!(Language::parse("xx"), None);
    assert_eq!(Language::Korean.codec_name(), Some("korean"));
    assert_eq!(Language::Japanese.codec_name(), Some("japanese"));
    assert_eq!(Language::Auto.codec_name(), None);
}

fn reference_clip() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../workspace/out/voice/fixtures/reference_ko.wav")
}

#[test]
fn a_base_model_speaks_in_a_stored_voice() {
    let clip_path = reference_clip();
    if !clip_path.is_file() || Checkpoint::Base0_6B.locate().is_err() {
        eprintln!("skipped: needs {} and Qwen3-TTS-12Hz-0.6B-Base", clip_path.display());
        return;
    }
    let clip = Audio::read_wav(&clip_path).unwrap();
    assert_eq!(clip.sample_rate, SAMPLE_RATE);
    let _turn = common::model_turn();
    let speaker = Speaker::load(Checkpoint::Base0_6B, None, &common::load_options()).unwrap();

    let mut voice = VoiceProfile::new("mika");
    voice.reference = Some(ReferenceClip {
        audio: "reference_ko.wav".into(),
        text: "안녕하세요! 저는 오늘부터 여러분과 함께할 버튜버, 미카예요. 잘 부탁드려요!".into(),
        language: Language::Korean,
        seed: None,
        frames: Vec::new(),
    });
    assert!(speaker.speak("안녕", Language::Korean, &voice).is_err(), "an unprepared voice is refused");
    speaker.prepare(&mut voice, &clip).unwrap();
    let embedding = voice.embedding(Checkpoint::Base0_6B.repo_id()).unwrap();
    assert_eq!(embedding.len(), 1024);
    let frames = &voice.reference.as_ref().unwrap().frames;
    let expected = (clip.samples.len() as f64 / 1920.0).ceil() as usize;
    assert_eq!(frames.len(), expected, "the clip's codec frames");

    // One-token replies, embedding only (no transcript to lead in with).
    for text in ["네", "응"] {
        let opts = SpeakOptions { seed: 1, in_context: false, max_seconds: Some(3.0), ..SpeakOptions::default() };
        let u = speaker.speak_with(text, Language::Korean, &voice, &opts).unwrap_or_else(|e| panic!("{text}: {e}"));
        assert!(!u.generation.frames.is_empty() && u.audio.samples.len() == u.generation.frames.len() * 1920);
        // A limit that is not a length speaks one frame, without a panic
        // (and an infinite one is the model's own limit, see the unit test).
        for secs in [f64::NAN, -1.0] {
            let opts = SpeakOptions { max_seconds: Some(secs), ..opts.clone() };
            let u = speaker.speak_with(text, Language::Korean, &voice, &opts).unwrap();
            assert_eq!(u.generation.frames.len(), 1, "{secs}");
        }
    }

    for in_context in [true, false] {
        // Sampled with a fixed seed, as speech is meant to be: arg-max
        // decoding of this model tends to fall into silence.
        let opts = SpeakOptions { seed: 1, in_context, max_seconds: Some(8.0), ..SpeakOptions::default() };
        let u = speaker.speak_with("오늘은 날씨가 정말 좋네요.", Language::Korean, &voice, &opts).unwrap();
        let audio = &u.audio;
        assert_eq!(audio.sample_rate, SAMPLE_RATE);
        assert_eq!(audio.samples.len(), u.generation.frames.len() * 1920, "in context {in_context}");
        assert!(u.generation.finished, "the model ends the sentence itself");
        assert!(u.generation.frames.len() >= 12, "at least a second of speech");
        assert!(audio.samples.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        let rms = (audio.samples.iter().map(|s| s * s).sum::<f32>() / audio.samples.len() as f32).sqrt();
        assert!(rms > 0.01, "audible (rms {rms})");
        eprintln!(
            "in context {in_context}: {} frames, {:.2} s, rms {rms:.3}, RTF {:.2}",
            u.generation.frames.len(),
            audio.duration_secs(),
            u.generation.real_time_factor()
        );

        // Streamed in pieces of 4 frames: the same frames and samples.
        for round in 0..2 {
            let start = std::time::Instant::now();
            let mut first: Option<f64> = None;
            let mut pieces = 0;
            let streamed = speaker
                .speak_stream("오늘은 날씨가 정말 좋네요.", Language::Korean, &voice, &opts, 4, |piece| {
                    first.get_or_insert(start.elapsed().as_secs_f64());
                    assert!(piece.len() <= 4 * 1920);
                    pieces += 1;
                    true
                })
                .unwrap();
            assert_eq!(streamed.generation.frames, u.generation.frames, "in context {in_context}");
            assert_eq!(pieces, u.generation.frames.len().div_ceil(4));
            let diff =
                streamed.audio.samples.iter().zip(&audio.samples).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert_eq!(streamed.audio.samples.len(), audio.samples.len());
            assert!(diff < 1e-4, "streamed audio differs by {diff}");
            eprintln!(
                "  streamed (round {round}): first audio after {:.2} s, max diff {diff:.1e}",
                first.unwrap_or(0.0)
            );
        }
        // Stopping after the first piece stops generation.
        let cut =
            speaker.speak_stream("오늘은 날씨가 정말 좋네요.", Language::Korean, &voice, &opts, 4, |_| false).unwrap();
        assert_eq!(cut.generation.frames.len(), 4);
        assert_eq!(cut.audio.samples.len(), 4 * 1920);
    }
}
