//! Encodes a 24 kHz WAV file into codec tokens (a reference clip for voice
//! cloning in context), optionally decoding them back to hear what the codes
//! keep.
//!
//! ```text
//! cargo run --release -p vts-voice --example codec_encode -- IN.wav OUT.npy [--roundtrip OUT.wav] [--tokenizer DIR]
//! ```
//!
//! `OUT.npy` is an int64 array of shape `(frames, 16)`, the reference's
//! `audio_codes` layout. Stereo input is averaged; other sample rates are
//! refused (there is no resampler yet).

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use candle_core::Device;
use vts_voice::codec::{CodecDecoder, CodecEncoder, SampleFormat, Wav, find_speech_tokenizer};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut positional = Vec::new();
    let mut roundtrip = None;
    let mut tokenizer = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--roundtrip" => roundtrip = Some(args.next().context("--roundtrip needs a path")?),
            "--tokenizer" => tokenizer = Some(PathBuf::from(args.next().context("--tokenizer needs a path")?)),
            s if s.starts_with("--") => bail!("unknown option {s}"),
            _ => positional.push(a),
        }
    }
    let [in_path, out_path] = positional.as_slice() else {
        bail!("usage: codec_encode IN.wav OUT.npy [--roundtrip OUT.wav] [--tokenizer DIR]");
    };
    let dir = match tokenizer {
        Some(d) => d,
        None => {
            find_speech_tokenizer().context("no Qwen3-TTS 12 Hz speech_tokenizer in the HF cache; pass --tokenizer")?
        }
    };

    let wav = Wav::read(in_path)?;
    let encoder = CodecEncoder::load(&dir, &Device::Cpu).with_context(|| format!("loading {}", dir.display()))?;
    if wav.sample_rate != encoder.sample_rate() {
        bail!("{in_path} is {} Hz; the encoder needs {} Hz", wav.sample_rate, encoder.sample_rate());
    }
    let samples = wav.to_mono();
    let t = Instant::now();
    let codes = encoder.encode(&samples)?;
    let secs = t.elapsed().as_secs_f64();
    eprintln!(
        "{:.2} s of audio -> {} frames in {secs:.2} s (real-time factor {:.3})",
        wav.duration_secs(),
        codes.frames(),
        secs / wav.duration_secs().max(1e-9)
    );
    codes.write_npy(out_path)?;
    eprintln!("wrote {out_path}");

    if let Some(path) = roundtrip {
        let decoder = CodecDecoder::load(&dir, &Device::Cpu)?;
        let back = decoder.decode(&codes)?;
        Wav::mono(decoder.sample_rate(), back).write(&path, SampleFormat::Float32)?;
        eprintln!("wrote {path}");
    }
    Ok(())
}
