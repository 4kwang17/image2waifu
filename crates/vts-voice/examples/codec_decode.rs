//! Decodes codec tokens to a WAV file and reports the real-time factor.
//!
//! ```text
//! cargo run --release -p vts-voice --example codec_decode -- CODES.npy OUT.wav [options]
//!   --stream N         decode N frames at a time in one causal pass (as a live stream would)
//!   --step N           frames per forward pass for the reference-chunked decode (default 4)
//!   --tokenizer DIR    the speech_tokenizer directory (default: found in the HF cache)
//!   --pcm16            write 16-bit PCM instead of 32-bit float
//! ```
//!
//! `CODES.npy` is an integer array of shape `(frames, 16)`, as `numpy.save`
//! writes the reference's `audio_codes` (C order).

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use candle_core::Device;
use vts_voice::codec::{CodecDecoder, Codes, DecodeOptions, SampleFormat, Wav, find_speech_tokenizer};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut positional = Vec::new();
    let mut stream = None;
    let mut step = DecodeOptions::default().step_frames;
    let mut tokenizer = None;
    let mut format = SampleFormat::Float32;
    while let Some(a) = args.next() {
        let mut value = |name: &str| args.next().with_context(|| format!("{name} needs a value"));
        match a.as_str() {
            "--stream" => stream = Some(value("--stream")?.parse::<usize>()?.max(1)),
            "--step" => step = value("--step")?.parse::<usize>()?.max(1),
            "--tokenizer" => tokenizer = Some(PathBuf::from(value("--tokenizer")?)),
            "--pcm16" => format = SampleFormat::Pcm16,
            s if s.starts_with("--") => bail!("unknown option {s}"),
            _ => positional.push(a),
        }
    }
    let [codes_path, out_path] = positional.as_slice() else {
        bail!("usage: codec_decode CODES.npy OUT.wav [--stream N] [--step N] [--tokenizer DIR] [--pcm16]");
    };
    let dir = match tokenizer {
        Some(d) => d,
        None => {
            find_speech_tokenizer().context("no Qwen3-TTS 12 Hz speech_tokenizer in the HF cache; pass --tokenizer")?
        }
    };

    let t = Instant::now();
    let decoder = CodecDecoder::load(&dir, &Device::Cpu).with_context(|| format!("loading {}", dir.display()))?;
    eprintln!("loaded {} in {:.2} s", dir.display(), t.elapsed().as_secs_f64());
    let codes = Codes::read_npy(codes_path).with_context(|| format!("reading {codes_path}"))?;

    let t = Instant::now();
    let mut first_packet = None;
    let wav = match stream {
        Some(n) => {
            let mut s = decoder.stream();
            let mut wav = Vec::with_capacity(codes.frames() * decoder.samples_per_frame());
            let mut at = 0;
            while at < codes.frames() {
                let end = (at + n).min(codes.frames());
                wav.extend(s.push(&codes.slice(at, end))?);
                first_packet.get_or_insert(t.elapsed().as_secs_f64());
                at = end;
            }
            wav
        }
        None => decoder.decode_with(&codes, &DecodeOptions { step_frames: step, ..DecodeOptions::default() })?,
    };
    let secs = t.elapsed().as_secs_f64();
    let audio = wav.len() as f64 / f64::from(decoder.sample_rate());
    eprintln!(
        "{} frames -> {audio:.2} s of audio in {secs:.2} s: real-time factor {:.3}{}",
        codes.frames(),
        secs / audio.max(1e-9),
        first_packet.map(|f| format!(", first packet after {:.0} ms", f * 1e3)).unwrap_or_default()
    );
    Wav::mono(decoder.sample_rate(), wav).write(out_path, format)?;
    eprintln!("wrote {out_path}");
    Ok(())
}
