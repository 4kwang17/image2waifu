//! End to end with the real voice and a live LLM, into a WAV file sink:
//! the sample project's card and voice, a turn answered aloud, a second
//! turn cutting the reply short, a third answered; the latencies of each.
//! Only with `VTS_TEST_LIVE=1`, an OpenAI-compatible server at
//! `VTS_LLM_BASE_URL` (default `http://127.0.0.1:8081/v1`) with the model
//! `VTS_LLM_MODEL` (default `qwen3-vl-8b`), the 0.6B Base checkpoint and
//! the sample project in `workspace/out`. The voice runs where
//! `VTS_DEVICE` says (default `cpu`: the 8B LLM fills an 8 GB GPU). The
//! WAV and the latencies go to `workspace/out/live/`.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use vts_live::{
    Character, ConductorOptions, FileSink, Live, Llm, Phase, Playout, SystemClock, VoiceSettings, VoiceState,
};
use vts_persona::llm::{Client, Endpoint};

fn wait_for(what: &str, timeout: Duration, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < timeout, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn the_real_voice_answers_a_live_llm_and_is_cut_off_by_a_new_turn() {
    if std::env::var_os("VTS_TEST_LIVE").is_none_or(|v| v != "1") {
        return eprintln!("skipped: set VTS_TEST_LIVE=1 (a live LLM server and the real voice)");
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workspace/out");
    let character = Character::open(&out.join("integrate/projects/silver")).expect("the sample project");
    let base_url = std::env::var("VTS_LLM_BASE_URL").unwrap_or_else(|_| "http://127.0.0.1:8081/v1".into());
    let model = std::env::var("VTS_LLM_MODEL").unwrap_or_else(|_| "qwen3-vl-8b".into());
    let llm: Arc<dyn Llm> = Arc::new(Client::new(Endpoint::new(base_url, model)));
    let device = vts_voice::DeviceChoice::parse(&std::env::var("VTS_DEVICE").unwrap_or_else(|_| "cpu".into()))
        .expect("VTS_DEVICE: auto, cpu or gpu");
    let voice = character.voice_factory(VoiceSettings { device, calibrate: false, ..VoiceSettings::default() });
    let playout = Playout::new(vts_voice::SAMPLE_RATE, Arc::new(SystemClock::new()));
    let wav = out.join("live/e2e.wav");
    let sink = FileSink::start(playout.clone(), Some(&wav)).unwrap();
    let loading = Instant::now();
    let live = Live::start(character.card.clone(), ConductorOptions::default(), Some(llm), voice, playout);
    wait_for("the voice", Duration::from_secs(120), || {
        matches!(live.snapshot().voice, VoiceState::Ready(_) | VoiceState::Failed(_))
    });
    let voice_state = live.snapshot().voice;
    assert!(matches!(voice_state, VoiceState::Ready(_)), "{voice_state:?}");
    let load_seconds = loading.elapsed().as_secs_f64();

    live.say("안녕! 오늘 기분 어때?");
    wait_for("the first reply", Duration::from_secs(120), || live.records().len() == 1);
    live.say("밤하늘 이야기를 길게 해 줘.");
    wait_for("the second reply to be heard", Duration::from_secs(120), || live.snapshot().phase == Phase::Speaking);
    std::thread::sleep(Duration::from_millis(1500));
    live.say("미안, 끊어서. 한 문장으로만 말해 줘.");
    wait_for("the third reply", Duration::from_secs(120), || live.records().len() == 3);
    let records = live.records();
    live.shutdown(Duration::from_secs(5));
    let samples = sink.finish().unwrap();

    let mut report = format!(
        "voice: {voice_state:?}, loaded in {load_seconds:.1} s; {:.1} s written to {}\n",
        samples as f64 / f64::from(vts_voice::SAMPLE_RATE),
        wav.display()
    );
    for record in &records {
        let cut = if record.interrupted { " (cut off)" } else { "" };
        report.push_str(&format!(
            "turn {}: {}\n  you: {}\n  her{cut}: {}\n",
            record.turn,
            record.latencies.summary(),
            record.user,
            record.said.replace('\n', " ")
        ));
    }
    eprintln!("{report}");
    std::fs::write(out.join("live/e2e.txt"), &report).unwrap();
    assert!(!records[0].interrupted && !records[0].said.is_empty() && records[0].error.is_none());
    assert!(records[1].interrupted, "the second reply was cut off");
    assert!(!records[2].interrupted && !records[2].said.is_empty());
    for record in [&records[0], &records[2]] {
        let l = record.latencies;
        let (token, audio, sound) = (l.first_token.unwrap(), l.first_audio.unwrap(), l.first_sound.unwrap());
        // A voice slower than real time holds a sentence back up to 3 s
        // so it then plays without gaps.
        assert!(token < 5.0 && audio < 15.0 && sound >= audio && sound < audio + 3.2, "{}", l.summary());
    }
    let audio = vts_voice::Audio::read_wav(&wav).unwrap();
    let loud = audio.samples.iter().filter(|s| s.abs() > 0.05).count();
    assert!(loud > 24_000, "the WAV holds speech ({loud} loud samples)");
}
