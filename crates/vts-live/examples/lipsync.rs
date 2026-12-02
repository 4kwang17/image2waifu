//! Prints the lip-sync track of WAV files: per frame the loudness, the
//! formants, the strongest vowel and the mouth, and how often each vowel
//! won (for tuning and checks). With `--calibrate DIR`, the vowels are
//! matched against templates measured on `DIR/vowel-{a,i,u,e,o}.wav`.
//!
//! ```sh
//! cargo run -p vts-live --example lipsync -- voice.wav [more.wav ...] [--every 5] [--calibrate DIR]
//! ```

use anyhow::Context as _;
use clap::Parser;
use vts_live::lipsync::{Analyzer, FormantReader, LipSyncOptions, VowelProfile};

#[derive(Parser)]
struct Args {
    /// WAV files (any rate, mono or the first channel).
    wavs: Vec<std::path::PathBuf>,
    /// Print every Nth frame (10 ms each); 0 prints only the counts.
    #[arg(long, default_value_t = 0)]
    every: usize,
    /// A folder with vowel-a.wav ... vowel-o.wav of the voice.
    #[arg(long)]
    calibrate: Option<std::path::PathBuf>,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let profile = match &args.calibrate {
        Some(dir) => {
            let clips: Vec<(char, Vec<f32>)> = "aiueo"
                .chars()
                .map(|v| Ok((v, vts_voice::Audio::read_wav(dir.join(format!("vowel-{v}.wav")))?.samples)))
                .collect::<anyhow::Result<_>>()?;
            let refs: Vec<(char, &[f32])> = clips.iter().map(|(v, c)| (*v, c.as_slice())).collect();
            Some(VowelProfile::calibrate(24_000, &refs).context("the vowel clips are too short")?)
        }
        None => None,
    };
    for wav in &args.wavs {
        let audio = vts_voice::Audio::read_wav(wav).with_context(|| format!("cannot read {}", wav.display()))?;
        let rate = audio.sample_rate;
        let mut analyzer = Analyzer::new(rate, LipSyncOptions::default());
        if let Some(profile) = &profile {
            analyzer.set_profile(profile.clone());
        }
        let reader = FormantReader::new(rate);
        let frames = analyzer.push(&audio.samples);
        let window = (rate as f32 * 0.03) as usize;
        if args.every > 0 {
            println!("  time  level  F0    F1    F2    vowel  open  form  width");
        }
        let mut votes = [0usize; 5];
        for (i, frame) in frames.iter().enumerate() {
            if let Some(v) = frame.vowel().filter(|_| frame.open > 0.1) {
                votes["aiueo".find(v).unwrap_or(0)] += 1;
            }
            if args.every == 0 || i % args.every != 0 {
                continue;
            }
            let end = frame.pos as usize + analyzer.hop();
            let start = end.saturating_sub(window);
            let formants = reader.read(&audio.samples[start..end.min(audio.samples.len())]);
            let (f0, f1, f2) = formants.map_or((0.0, 0.0, 0.0), |f| (f.f0.unwrap_or(0.0), f.f1, f.f2.unwrap_or(0.0)));
            println!(
                "{:6.2}  {:.2}  {f0:5.0} {f1:5.0} {f2:5.0}  {}     {:.2}  {:+.2} {:+.2}",
                frame.pos as f32 / rate as f32,
                frame.level,
                frame.vowel().unwrap_or('-'),
                frame.open,
                frame.form,
                frame.width
            );
        }
        println!("{}: a i u e o = {votes:?}", wav.display());
    }
    Ok(())
}
