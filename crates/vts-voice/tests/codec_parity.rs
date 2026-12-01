//! Parity of the codec decoder with the reference Qwen3-TTS tokenizer
//! (Python, float32 on CPU).
//!
//! Needs the 12 Hz weights in the Hugging Face cache (or
//! `$VTS_SPEECH_TOKENIZER`) and the fixtures that
//! `tests/codec_fixtures/*.py` write to `workspace/out/voice/codec/`. Each
//! test prints why and passes when either is missing. Run with `--release`:
//! a debug build is slow.
//!
//! The decoded WAVs are written next to the fixtures (`*_rs.wav`). The codec
//! runs in f32 on the device `tests/common/mod.rs` picks (`VTS_TEST_DEVICE`).

mod common;

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use candle_core::Tensor;
use vts_voice::codec::{CodecDecoder, CodecEncoder, Codes, DecodeOptions, SampleFormat, Wav, find_speech_tokenizer};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workspace/out/voice/codec")
}

fn decoder() -> Option<&'static CodecDecoder> {
    static DECODER: OnceLock<Option<CodecDecoder>> = OnceLock::new();
    DECODER
        .get_or_init(|| {
            let Some(dir) = find_speech_tokenizer() else {
                eprintln!("skipped: no Qwen3-TTS 12 Hz speech tokenizer in the HF cache");
                return None;
            };
            Some(CodecDecoder::load(dir, &common::device()).expect("load the decoder"))
        })
        .as_ref()
}

/// The codes and the reference waveform for fixture `name`, if present.
fn fixture(codes: &str, wav: &str) -> Option<(Codes, Vec<f32>)> {
    let (c, w) = (fixtures().join(codes), fixtures().join(wav));
    if !c.is_file() || !w.is_file() {
        eprintln!("skipped: {} or {} is missing (run tests/codec_fixtures/*.py)", c.display(), w.display());
        return None;
    }
    let codes = Codes::read_npy(&c).expect("read codes");
    let wav = Tensor::read_npy(&w).expect("read wav").to_vec1::<f32>().expect("1-D f32");
    Some((codes, wav))
}

struct Diff {
    max_abs: f32,
    snr_db: f64,
}

fn compare(reference: &[f32], ours: &[f32]) -> Diff {
    assert_eq!(reference.len(), ours.len(), "lengths differ");
    let mut signal = 0f64;
    let mut noise = 0f64;
    let mut max_abs = 0f32;
    for (&r, &o) in reference.iter().zip(ours) {
        signal += f64::from(r) * f64::from(r);
        noise += f64::from(r - o) * f64::from(r - o);
        max_abs = max_abs.max((r - o).abs());
    }
    Diff { max_abs, snr_db: 10.0 * (signal / noise.max(1e-30)).log10() }
}

fn write(name: &str, decoder: &CodecDecoder, wav: &[f32]) {
    let path = fixtures().join(name);
    Wav::mono(decoder.sample_rate(), wav.to_vec()).write(&path, SampleFormat::Float32).expect("write wav");
}

/// Decodes `codes`, checks against `reference` and returns the samples.
fn check(label: &str, decoder: &CodecDecoder, codes: &Codes, reference: &[f32], opts: &DecodeOptions) -> Vec<f32> {
    let t = Instant::now();
    let ours = decoder.decode_with(codes, opts).expect("decode");
    let secs = t.elapsed().as_secs_f64();
    let audio = ours.len() as f64 / f64::from(decoder.sample_rate());
    let d = compare(reference, &ours);
    eprintln!(
        "{label}: {} frames, {audio:.2} s audio in {secs:.2} s (RTF {:.3}), max |err| {:.2e}, SNR {:.1} dB",
        codes.frames(),
        secs / audio,
        d.max_abs,
        d.snr_db
    );
    assert!(d.snr_db > 60.0, "{label}: SNR {:.1} dB", d.snr_db);
    assert!(d.max_abs < 2e-3, "{label}: max |err| {:.2e}", d.max_abs);
    ours
}

#[test]
fn real_speech_matches_reference() {
    let (Some(decoder), Some((codes, reference))) = (decoder(), fixture("speech_codes.npy", "speech_py.npy")) else {
        return;
    };
    assert_eq!(codes.quantizers(), 16);
    assert_eq!(reference.len(), codes.frames() * 1920);
    let ours = check("speech", decoder, &codes, &reference, &DecodeOptions::default());
    write("speech_rs.wav", decoder, &ours);
}

#[test]
fn long_input_follows_reference_chunking() {
    // 489 frames: the reference decodes 0..300, then 275..489 keeping 300..489.
    let (Some(decoder), Some((codes, reference))) = (decoder(), fixture("long_codes.npy", "long_py.npy")) else {
        return;
    };
    assert!(codes.frames() > 300);
    check("long, reference chunks", decoder, &codes, &reference, &DecodeOptions::default());
}

#[test]
fn streaming_matches_one_pass() {
    let (Some(decoder), Some((codes, reference))) = (decoder(), fixture("speech_codes.npy", "speech_py.npy")) else {
        return;
    };
    // Under 300 frames the reference is one pass, so a stream must match it.
    assert!(codes.frames() <= 300);
    for step in [1, 4] {
        let opts = DecodeOptions { step_frames: step, restart: None };
        check(&format!("speech, streamed {step} frame(s) at a time"), decoder, &codes, &reference, &opts);
    }
    // The public streaming API, in uneven pieces.
    let mut stream = decoder.stream();
    let mut ours = Vec::new();
    let mut at = 0;
    for len in [1, 2, 3, 5, 8].into_iter().cycle() {
        if at >= codes.frames() {
            break;
        }
        let end = (at + len).min(codes.frames());
        let wav = stream.push(&codes.slice(at, end)).expect("push");
        assert_eq!(wav.len(), (end - at) * decoder.samples_per_frame());
        ours.extend(wav);
        at = end;
    }
    assert_eq!(stream.frames(), codes.frames());
    let d = compare(&reference, &ours);
    eprintln!("speech, stream API: max |err| {:.2e}, SNR {:.1} dB", d.max_abs, d.snr_db);
    assert!(d.snr_db > 60.0);
}

#[test]
fn voice_design_korean_and_japanese() {
    let Some(decoder) = decoder() else { return };
    for lang in ["ko", "ja"] {
        let Some((codes, reference)) = fixture(&format!("vd_{lang}_codes.npy"), &format!("vd_{lang}_py.npy")) else {
            continue;
        };
        let ours = check(&format!("voice design {lang}"), decoder, &codes, &reference, &DecodeOptions::default());
        write(&format!("vd_{lang}_rs.wav"), decoder, &ours);
    }
}

fn encoder() -> Option<&'static CodecEncoder> {
    static ENCODER: OnceLock<Option<CodecEncoder>> = OnceLock::new();
    ENCODER
        .get_or_init(|| {
            let dir = find_speech_tokenizer()?;
            Some(CodecEncoder::load(dir, &common::device()).expect("load the encoder"))
        })
        .as_ref()
}

/// Encodes `audio` (a 1-D f32 `.npy`) and compares with `codes`; returns ours.
fn check_encode(label: &str, encoder: &CodecEncoder, audio: &str, codes: &str) -> Option<Codes> {
    let (a, c) = (fixtures().join(audio), fixtures().join(codes));
    if !a.is_file() || !c.is_file() {
        eprintln!("skipped: {} or {} is missing (run tests/codec_fixtures/*.py)", a.display(), c.display());
        return None;
    }
    let samples = Tensor::read_npy(&a).expect("read audio").to_vec1::<f32>().expect("1-D f32");
    let reference = Codes::read_npy(&c).expect("read codes");
    let t = Instant::now();
    let ours = encoder.encode(&samples).expect("encode");
    let secs = t.elapsed().as_secs_f64();
    assert_eq!((ours.frames(), ours.quantizers()), (reference.frames(), reference.quantizers()), "{label}");
    // Per codebook: how many frames carry the reference's code.
    let q = ours.quantizers();
    let same: Vec<usize> =
        (0..q).map(|k| (0..ours.frames()).filter(|&f| ours.frame(f)[k] == reference.frame(f)[k]).count()).collect();
    let total: usize = same.iter().sum();
    let audio_secs = samples.len() as f64 / f64::from(encoder.sample_rate());
    eprintln!(
        "encode {label}: {audio_secs:.2} s in {secs:.2} s (RTF {:.3}); codes equal to the reference: {total}/{} ({:.2} %)",
        secs / audio_secs,
        ours.frames() * q,
        100.0 * total as f64 / (ours.frames() * q) as f64
    );
    // A near-tie in a nearest-row search can flip a code, and the residual
    // then carries the change to that frame's deeper codebooks; the semantic
    // codes must agree.
    assert!(same[0] + 1 >= ours.frames(), "{label}: semantic codes differ: {same:?}");
    assert!(total as f64 >= 0.99 * (ours.frames() * q) as f64, "{label}: {same:?}");
    Some(ours)
}

#[test]
fn encoder_matches_reference_codes() {
    let (Some(encoder), Some(decoder)) = (encoder(), decoder()) else { return };
    if let Some(codes) = check_encode("speech", encoder, "speech_in.npy", "speech_codes.npy") {
        // Round trip through our own decoder.
        let wav = decoder.decode(&codes).expect("decode");
        write("speech_roundtrip_rs.wav", decoder, &wav);
    }
    for lang in ["ko", "ja"] {
        check_encode(lang, encoder, &format!("vd_{lang}_py.npy"), &format!("vd_{lang}_reenc_codes.npy"));
    }
}
