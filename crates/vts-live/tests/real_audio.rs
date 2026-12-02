//! Lip-sync on the real voice: the sample project's clip and the
//! integration run's sentences (`workspace/out`, gitignored; skipped
//! without them), with a plot of each track in `workspace/out/live/` for
//! a look; and, with `VTS_TEST_VOICE=1` and the 0.6B Base checkpoint, the
//! five vowels spoken by the project's voice and read back in order.

use std::path::{Path, PathBuf};

use vts_live::lipsync::{Analyzer, LipSyncOptions, MouthFrame, VOWEL_COUNT, VowelProfile};

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workspace/out")
}

fn track(samples: &[f32], rate: u32, profile: Option<&VowelProfile>) -> Vec<MouthFrame> {
    let mut analyzer = Analyzer::new(rate, LipSyncOptions::default());
    if let Some(profile) = profile {
        analyzer.set_profile(profile.clone());
    }
    let mut frames = analyzer.push(samples);
    frames.extend(analyzer.flush());
    frames
}

/// Templates measured on the sample voice's vowel clips, when the
/// real-voice test below has made them.
fn measured() -> Option<VowelProfile> {
    let clips: Vec<(char, Vec<f32>)> = "aiueo"
        .chars()
        .map(|v| {
            let path = workspace().join(format!("live/vowel-ko-{v}.wav"));
            Some((v, vts_voice::Audio::read_wav(path).ok()?.samples))
        })
        .collect::<Option<_>>()?;
    let refs: Vec<(char, &[f32])> = clips.iter().map(|(v, c)| (*v, c.as_slice())).collect();
    VowelProfile::calibrate(24_000, &refs)
}

/// Colours of the vowels `a i u e o` in the plot.
const COLOURS: [[u8; 3]; VOWEL_COUNT] = [[230, 80, 60], [60, 150, 230], [120, 90, 200], [80, 190, 90], [240, 170, 40]];

/// A plot of a track under its waveform: the waveform's envelope (grey),
/// the mouth opening (black), the form (red) and width (blue) around a
/// midline, and a strip coloured by the strongest vowel.
fn plot(samples: &[f32], frames: &[MouthFrame], hop: usize, path: &Path) {
    let width = frames.len() as u32 * 2;
    let height = 300u32;
    let mut image = image::RgbImage::from_pixel(width.max(1), height, image::Rgb([255, 255, 255]));
    let mut put = |x: u32, y: i64, colour: [u8; 3]| {
        if x < width && (0..i64::from(height)).contains(&y) {
            image.put_pixel(x, y as u32, image::Rgb(colour));
        }
    };
    for (i, frame) in frames.iter().enumerate() {
        let start = frame.pos as usize;
        let peak = samples[start.min(samples.len())..(start + hop).min(samples.len())]
            .iter()
            .fold(0.0f32, |m, s| m.max(s.abs()));
        for x in [i as u32 * 2, i as u32 * 2 + 1] {
            let h = (peak * 60.0) as i64;
            for y in 60 - h..=60 + h {
                put(x, y, [170, 170, 170]);
            }
            // Opening: 0 at y 220, 1 at y 130.
            for y in (220 - (frame.open * 90.0) as i64)..=220 {
                put(x, y, [40, 40, 40]);
            }
            put(x, 175 - (frame.form * 40.0) as i64, [220, 30, 30]);
            put(x, 175 - (frame.width * 40.0) as i64, [30, 30, 220]);
            if let Some(v) = frame.vowel() {
                let k = vts_rig::profile::VOWELS.iter().position(|e| e.0 == v).unwrap();
                for y in 240..270 {
                    put(x, y, COLOURS[k]);
                }
            }
        }
    }
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    image.save(path).unwrap();
}

/// Checks a track of real speech: the mouth is shut in the clip's silent
/// start and end, opens and closes with the syllables, and several vowels
/// shape it; with templates measured on the voice, open vowels open it
/// wide.
fn check(name: &str, path: &Path, profile: Option<&VowelProfile>) {
    let Ok(audio) = vts_voice::Audio::read_wav(path) else {
        return eprintln!("skipped {name}: no {}", path.display());
    };
    let frames = track(&audio.samples, audio.sample_rate, profile);
    let hop = (audio.sample_rate / 100) as usize;
    plot(&audio.samples, &frames, hop, &workspace().join(format!("live/lipsync-{name}.png")));
    let open: Vec<f32> = frames.iter().map(|f| f.open).collect();
    let top = open.iter().copied().fold(0.0f32, f32::max);
    let speaking = open.iter().filter(|o| **o > 0.15).count() as f32 / open.len() as f32;
    assert!(speaking > 0.3, "{name}: the mouth opens for {speaking:.2} of the clip");
    assert!(top > 0.5, "{name}: the widest opening is {top}");
    if profile.is_some() {
        let wide = open.iter().filter(|o| **o > 0.6).count();
        assert!(wide > 10, "{name}: open vowels open the mouth wide ({wide} frames)");
    }
    // Syllables: the opening rises and falls (by 0.15 or more) a few
    // times a second.
    let mut syllables = 0;
    let (mut rising, mut low, mut high) = (true, 0.0f32, 0.0f32);
    for &o in &open {
        if rising {
            low = low.min(o);
            if o > low + 0.15 {
                syllables += 1;
                rising = false;
                high = o;
            }
        } else {
            high = high.max(o);
            if o < high - 0.15 {
                rising = true;
                low = o;
            }
        }
    }
    let seconds = audio.samples.len() as f32 / audio.sample_rate as f32;
    let rate = syllables as f32 / seconds;
    assert!((1.0..=9.0).contains(&rate), "{name}: {syllables} openings in {seconds:.1} s");
    let mut votes = [0usize; VOWEL_COUNT];
    for f in &frames {
        if let Some(v) = f.vowel() {
            votes[vts_rig::profile::VOWELS.iter().position(|e| e.0 == v).unwrap()] += 1;
        }
    }
    let shown = votes.iter().filter(|n| **n > 5).count();
    assert!(shown >= 3, "{name}: vowels {votes:?}");
    // Silence at the very start and end of a clip: shut.
    let edge = frames.iter().take(3).chain(frames.iter().rev().take(2));
    for f in edge.filter(|f| f.level == 0.0) {
        assert!(f.open < 0.05, "{name}: {f:?}");
    }
    eprintln!(
        "{name}: {seconds:.1} s, open {speaking:.2} of the time, {rate:.1} openings/s, vowels a i u e o = {votes:?}"
    );
}

#[test]
fn the_sample_voice_and_the_integration_sentences_move_the_mouth() {
    let root = workspace().join("integrate");
    check("silver-voice", &root.join("projects/silver/voice.wav"), None);
    if let Some(profile) = measured() {
        check("silver-voice-measured", &root.join("projects/silver/voice.wav"), Some(&profile));
    }
    for name in ["luna-base0.6b-ko", "luna-base0.6b-ja", "luna-design-ko", "luna-design-ja", "luna-base1.7b-ja"] {
        check(name, &root.join(format!("gpu/e2e/{name}.wav")), None);
    }
}

/// The project's voice says each of the five vowels on its own (a
/// syllable held: 아아아아, ああああ, ...), in Korean and in Japanese. Read
/// with synthetic templates, the vowels come back as the right mouth
/// shape (open, spread or rounded) though a neighbour may win (o as u, e
/// as i); read with templates measured on the Korean clips, the Japanese
/// ones (held out) come back right. Slow on the CPU (the 0.6B model at about real time);
/// the clips stay in `workspace/out/live/vowel-*.wav` for tuning
/// (`--example lipsync`) and are reused unless `VTS_TEST_VOICE_AGAIN` is
/// set.
#[test]
fn the_real_voice_says_the_five_vowels_and_they_are_read_back() {
    if std::env::var_os("VTS_TEST_VOICE").is_none_or(|v| v != "1") {
        return eprintln!("skipped: set VTS_TEST_VOICE=1 to speak with the real voice");
    }
    let dir = workspace().join("integrate/projects/silver");
    let Ok(character) = vts_live::Character::open(&dir) else {
        return eprintln!("skipped: no sample project");
    };
    let settings = vts_live::VoiceSettings {
        device: vts_voice::DeviceChoice::parse(&std::env::var("VTS_DEVICE").unwrap_or_else(|_| "cpu".into()))
            .unwrap_or(vts_voice::DeviceChoice::Cpu),
        ..vts_live::VoiceSettings::default()
    };
    let mut tts: Option<Box<dyn vts_live::Tts>> = None;
    let mut clips = |lang: &str| -> Vec<(char, Vec<f32>)> {
        let texts: [(char, &str); 5] = if lang == "ko" {
            [('a', "아아아아."), ('i', "이이이이."), ('u', "우우우우."), ('e', "에에에에."), ('o', "오오오오.")]
        } else {
            [('a', "ああああ。"), ('i', "いいいい。"), ('u', "うううう。"), ('e', "ええええ。"), ('o', "おおおお。")]
        };
        let language = if lang == "ko" { vts_voice::Language::Korean } else { vts_voice::Language::Japanese };
        texts
            .iter()
            .map(|(vowel, text)| {
                let path = workspace().join(format!("live/vowel-{lang}-{vowel}.wav"));
                if let Ok(audio) = vts_voice::Audio::read_wav(&path)
                    && std::env::var_os("VTS_TEST_VOICE_AGAIN").is_none()
                {
                    return (*vowel, audio.samples);
                }
                let tts = tts.get_or_insert_with(|| {
                    let factory = character.voice_factory(settings.clone()).expect("the project has a voice");
                    factory().expect("the voice loads")
                });
                let mut samples = Vec::new();
                tts.speak(text, language, &mut |piece| {
                    samples.extend_from_slice(piece);
                    true
                })
                .unwrap();
                vts_voice::Audio::new(samples.clone(), 24_000).write_wav(&path).unwrap();
                (*vowel, samples)
            })
            .collect()
    };
    let korean = clips("ko");
    let japanese = clips("ja");
    // The mouth shape a vowel needs: open (a), spread (i, e), rounded (u, o).
    let class = |v: char| match v {
        'a' => 0,
        'i' | 'e' => 1,
        _ => 2,
    };
    let read = |clips: &[(char, Vec<f32>)], profile: Option<&VowelProfile>, name: &str| {
        let mut hits = 0;
        let mut shapes = 0;
        for (vowel, samples) in clips {
            let mut analyzer = Analyzer::new(24_000, LipSyncOptions::default());
            if let Some(profile) = profile {
                analyzer.set_profile(profile.clone());
            }
            let mut frames = analyzer.push(samples);
            frames.extend(analyzer.flush());
            plot(samples, &frames, 240, &workspace().join(format!("live/lipsync-vowel-{name}-{vowel}.png")));
            let mut votes = [0usize; VOWEL_COUNT];
            for f in frames.iter().filter(|f| f.open > 0.1) {
                if let Some(v) = f.vowel() {
                    votes[vts_rig::profile::VOWELS.iter().position(|e| e.0 == v).unwrap()] += 1;
                }
            }
            let best = votes.iter().enumerate().max_by_key(|(_, n)| **n).map(|(i, _)| vts_rig::profile::VOWELS[i].0);
            eprintln!("{name} {vowel}: read as {best:?}, votes a i u e o = {votes:?}");
            hits += usize::from(best == Some(*vowel));
            shapes += usize::from(best.map(class) == Some(class(*vowel)));
        }
        (hits, shapes)
    };
    let refs: Vec<(char, &[f32])> = korean.iter().map(|(v, c)| (*v, c.as_slice())).collect();
    let calibrated = VowelProfile::calibrate(24_000, &refs).expect("long enough clips");
    let synthetic = VowelProfile::synthetic(24_000);
    let (ko, ko_shapes) = read(&korean, Some(&synthetic), "ko-synthetic");
    let (ja, ja_shapes) = read(&japanese, Some(&synthetic), "ja-synthetic");
    let (held_out, _) = read(&japanese, Some(&calibrated), "ja-calibrated");
    let (default, _) = read(&japanese, None, "ja-default");
    eprintln!(
        "synthetic templates: Korean {ko}/5 ({ko_shapes}/5 shapes), Japanese {ja}/5 ({ja_shapes}/5 shapes); \
         calibrated on the Korean clips: Japanese {held_out}/5; the default templates: Japanese {default}/5"
    );
    assert!(ko_shapes >= 4 && ja_shapes >= 4, "synthetic templates: shapes {ko_shapes}/5, {ja_shapes}/5");
    assert!(held_out >= 4, "calibrated on Korean: Japanese {held_out}/5");
}
