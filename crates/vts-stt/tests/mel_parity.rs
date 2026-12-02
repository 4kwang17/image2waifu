//! The log-mel front end against transformers' `WhisperFeatureExtractor`
//! (`tests/fixtures/dump_whisper.py`; docs/design/stt.md, "Parity").

use std::path::Path;

use serde_json::Value;
use vts_stt::audio::Audio;
use vts_stt::mel::{CHUNK_FRAMES, LogMel};

/// The fixture's synthetic signal, made as the Python script makes it.
fn synthetic() -> Vec<f32> {
    let n = 24_000u64;
    let mut state: u64 = 12_345;
    (0..n)
        .map(|i| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let noise = ((state >> 40) as f64 / (1u64 << 24) as f64) * 2.0 - 1.0;
            let t = i as f64 / 16_000.0;
            let x = 0.3 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()
                + 0.2 * (2.0 * std::f64::consts::PI * 1234.5 * t).sin() * (i as f64 / n as f64)
                + 0.05 * noise;
            x as f32
        })
        .collect()
}

#[test]
fn synthetic_features_match_transformers() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/mel_synthetic.json")).unwrap();
    let audio = synthetic();
    let first: Vec<f32> =
        fixture["first_samples"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
    assert_eq!(&audio[..8], first.as_slice(), "the signal is the script's");
    let frames = fixture["frames"].as_u64().unwrap() as usize;
    let stride = fixture["stride"].as_u64().unwrap() as usize;
    for n_mels in [80, 128] {
        let mel = LogMel::new(n_mels).compute(&audio);
        let want: Vec<f32> =
            fixture[format!("mel{n_mels}")].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let ours: Vec<f32> =
            (0..n_mels).flat_map(|m| mel[m * CHUNK_FRAMES..m * CHUNK_FRAMES + frames].iter().copied()).collect();
        let ours: Vec<f32> = ours.into_iter().step_by(stride).collect();
        assert_eq!(ours.len(), want.len());
        let max = ours.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let mean = ours.iter().zip(&want).map(|(a, b)| (a - b).abs()).sum::<f32>() / want.len() as f32;
        eprintln!("{n_mels} filters: max |diff| {max:.2e}, mean {mean:.2e}");
        assert!(max < 5e-5, "{n_mels} filters: max |diff| {max}");
    }
}

/// Every value of the features of real speech, when the dumps exist
/// (`workspace/out/stt/fixtures`, made by `dump_whisper.py mel`).
#[test]
fn speech_features_match_transformers() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workspace/out/stt/fixtures");
    let Ok(entries) = std::fs::read_dir(&dir) else {
        eprintln!("skipped: no {}", dir.display());
        return;
    };
    let mut checked = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().is_none_or(|e| e != "wav") {
            continue;
        }
        let audio = Audio::read_wav(&path).unwrap();
        assert_eq!(audio.sample_rate, 16_000);
        for n_mels in [80, 128] {
            let dump = path.with_extension(format!("mel{n_mels}.f32"));
            let Ok(bytes) = std::fs::read(&dump) else { continue };
            let want: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
            let ours = LogMel::new(n_mels).compute(&audio.samples);
            assert_eq!(ours.len(), want.len());
            let max = ours.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let mean = ours.iter().zip(&want).map(|(a, b)| (a - b).abs()).sum::<f32>() / want.len() as f32;
            eprintln!("{} ({n_mels} filters): max |diff| {max:.2e}, mean {mean:.2e}", path.display());
            assert!(max < 5e-4, "{}: {max}", path.display());
            checked += 1;
        }
    }
    eprintln!("{checked} feature sets checked");
}
