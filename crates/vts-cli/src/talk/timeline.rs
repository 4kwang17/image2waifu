//! What a scripted `vts talk` run logs and reports: every 10 ms the
//! position heard, her mouth (the lip-sync frame due there, and the
//! puppet's `ParamMouthOpenY` once the cues are applied to the project's
//! model as the companion applies them), the vowel, her expression and
//! the cues that came due; and per turn what was heard and its CER, the
//! reply, the latencies, and how the mouth followed the audio written to
//! the WAV file (the correlation of its opening with the audio's level).

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use serde_json::{Value, json};
use vts_engine::Puppet;
use vts_live::cues::{self, Cue};
use vts_live::{Heard, Live, Phase, PuppetDriver, Snapshot, TurnRecord};
use vts_model::param;

/// Where a turn came from.
#[derive(Debug)]
pub enum TurnSource {
    Heard { heard: Heard, file: Option<PathBuf> },
    Typed(String),
}

impl TurnSource {
    pub fn heard(heard: Heard, file: Option<PathBuf>) -> Self {
        Self::Heard { heard, file }
    }

    pub fn typed(text: String) -> Self {
        Self::Typed(text)
    }

    /// What the conversation got from it.
    fn text(&self) -> &str {
        match self {
            Self::Heard { heard, .. } => &heard.text,
            Self::Typed(text) => text,
        }
    }
}

/// One sample of what is heard.
struct Row {
    /// Seconds since the output started (in a WAV file: its time).
    t: f64,
    phase: Phase,
    turn: Option<u64>,
    /// The lip-sync frame's opening (0 with no frame due).
    open: f32,
    /// The puppet's mouth after the cues were applied.
    mouth: Option<f32>,
    cues: Vec<Cue>,
    /// The turn each cue is for (a cut's rest is the cut reply's, though
    /// it comes due once the next turn began).
    cue_turns: Vec<u64>,
}

pub struct Timeline {
    started: Instant,
    last: Option<Instant>,
    puppet: Option<(Puppet, PuppetDriver)>,
    file: Option<std::io::BufWriter<std::fs::File>>,
    rows: Vec<Row>,
}

const VOWELS: [&str; 5] = ["a", "i", "u", "e", "o"];

impl Timeline {
    /// Samples from `started` (when the output began), moving the
    /// project's `model` if it has one, writing to `path` if given.
    pub fn new(started: Instant, model: Option<vts_model::Model>, path: Option<&Path>) -> Result<Self> {
        let puppet = match model {
            Some(model) => {
                let mut puppet = Puppet::new(model, 1)?;
                // The mouth as the speech moves it, not the idle motion.
                puppet.set_idle_enabled(false);
                Some((puppet, PuppetDriver::new()))
            }
            None => None,
        };
        let file = match path {
            Some(path) => {
                let mut file = std::io::BufWriter::new(
                    std::fs::File::create(path).with_context(|| format!("cannot write {}", path.display()))?,
                );
                writeln!(file, "t\theard\tphase\tturn\topen\tmouth\tform\tlevel\tvowel\texpression\tcues")?;
                Some(file)
            }
            None => None,
        };
        Ok(Self { started, last: None, puppet, file, rows: Vec::new() })
    }

    /// Takes what is due now (at most every 10 ms) and logs it.
    pub fn sample(&mut self, live: &Live, snapshot: &Snapshot) {
        let now = Instant::now();
        if self.last.is_some_and(|l| now.duration_since(l).as_secs_f64() < 0.0095) {
            return;
        }
        let dt = self.last.map_or(0.0, |l| now.duration_since(l).as_secs_f32());
        self.last = Some(now);
        let heard = live.heard();
        let due = cues::lock(live.cues()).advance(heard);
        let frame = due.mouth;
        let cues = due.cues.clone();
        let cue_turns = due.turns.clone();
        let (mouth, form, expression) = match &mut self.puppet {
            Some((puppet, driver)) => {
                driver.apply(puppet, due, dt);
                puppet.update(dt);
                let params = puppet.params();
                (params.get_id(param::MOUTH_OPEN), params.get_id(param::MOUTH_FORM), driver.emotion())
            }
            None => (None, None, None),
        };
        let t = now.duration_since(self.started).as_secs_f64();
        if let Some(file) = &mut self.file {
            let vowel = frame
                .filter(|f| f.weights.iter().any(|&w| w > 0.0))
                .and_then(|f| f.weights.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| VOWELS[i]));
            let _ = writeln!(
                file,
                "{t:.3}\t{:.3}\t{}\t{}\t{:.3}\t{}\t{}\t{:.3}\t{}\t{}\t{}",
                heard as f64 / f64::from(vts_voice::SAMPLE_RATE),
                snapshot.phase.label(),
                snapshot.turn.map_or_else(String::new, |t| t.to_string()),
                frame.map_or(0.0, |f| f.open),
                mouth.map_or_else(String::new, |m| format!("{m:.3}")),
                form.map_or_else(String::new, |m| format!("{m:.3}")),
                frame.map_or(0.0, |f| f.level),
                vowel.unwrap_or("-"),
                expression.map_or("-", |e| e.as_str()),
                cues.iter().map(cue_name).collect::<Vec<_>>().join(","),
            );
        }
        self.rows.push(Row {
            t,
            phase: snapshot.phase,
            turn: snapshot.turn,
            open: frame.map_or(0.0, |f| f.open),
            mouth,
            cues,
            cue_turns,
        });
    }

    /// Closes the file; the rows logged.
    pub fn finish(&mut self) -> Result<usize> {
        if let Some(mut file) = self.file.take() {
            file.flush()?;
        }
        Ok(self.rows.len())
    }
}

fn cue_name(cue: &Cue) -> String {
    match cue {
        Cue::Expression(e) => e.as_str().to_owned(),
        Cue::Rest => "rest".to_owned(),
    }
}

/// The audio's level around `t` (20 ms, dBFS, floored at -60).
fn level_db(samples: &[f32], rate: u32, t: f64) -> f64 {
    let centre = (t * f64::from(rate)).round() as i64;
    let half = i64::from(rate / 100);
    let a = (centre - half).clamp(0, samples.len() as i64) as usize;
    let b = (centre + half).clamp(0, samples.len() as i64) as usize;
    if b <= a {
        return -60.0;
    }
    let power = samples[a..b].iter().map(|&s| f64::from(s) * f64::from(s)).sum::<f64>() / (b - a) as f64;
    (10.0 * power.max(1e-12).log10()).max(-60.0)
}

fn pearson(x: &[f64], y: &[f64]) -> Option<f64> {
    let n = x.len().min(y.len());
    if n < 10 {
        return None;
    }
    let (mx, my) = (x.iter().sum::<f64>() / n as f64, y.iter().sum::<f64>() / n as f64);
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let (dx, dy) = (x[i] - mx, y[i] - my);
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }
    (sxx > 0.0 && syy > 0.0).then(|| sxy / (sxx * syy).sqrt())
}

/// How the mouth followed the audio over one reply.
fn lipsync(rows: &[&Row], audio: &vts_voice::Audio) -> Value {
    if rows.len() < 10 {
        return Value::Null;
    }
    let times: Vec<f64> = rows.iter().map(|r| r.t).collect();
    let open: Vec<f64> = rows.iter().map(|r| f64::from(r.open)).collect();
    let mouth: Option<Vec<f64>> = rows.iter().map(|r| r.mouth.map(f64::from)).collect();
    let level = |lag: f64| -> Vec<f64> {
        times.iter().map(|&t| level_db(&audio.samples, audio.sample_rate, t + lag)).collect()
    };
    let at_zero = level(0.0);
    let r = pearson(&open, &at_zero);
    // The lag (audio after the mouth, ms) that fits best: near 0 when the
    // mouth moves with what is heard.
    let (best_lag, best_r) = (-20..=20)
        .filter_map(|k| pearson(&open, &level(f64::from(k) * 0.01)).map(|r| (k * 10, r)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((0, f64::NAN));
    let voiced = at_zero.iter().filter(|&&l| l > -45.0).count();
    let open_while_voiced = at_zero.iter().zip(&open).filter(|&(&l, &o)| l > -45.0 && o > 0.05).count();
    let open_while_quiet = at_zero.iter().zip(&open).filter(|&(&l, &o)| l <= -55.0 && o > 0.05).count();
    let quiet = at_zero.iter().filter(|&&l| l <= -55.0).count();
    json!({
        "samples": rows.len(),
        "seconds": times.last().unwrap_or(&0.0) - times.first().unwrap_or(&0.0),
        "r_open_level": r,
        "r_puppet_mouth_level": mouth.as_deref().and_then(|m| pearson(m, &at_zero)),
        "best_lag_ms": best_lag,
        "r_at_best_lag": best_r,
        "open_share_while_voiced": open_while_voiced as f64 / voiced.max(1) as f64,
        "open_share_while_quiet": if quiet > 0 { Some(open_while_quiet as f64 / quiet as f64) } else { None },
        "mean_open_while_voiced": at_zero.iter().zip(&open).filter(|&(&l, _)| l > -45.0).map(|(_, &o)| o).sum::<f64>()
            / voiced.max(1) as f64,
    })
}

/// Which source each record answers: the one whose text it took (a
/// spoken turn polled after a typed one sent later still finds its own),
/// else the first left, in order.
fn match_sources<'a>(records: &[TurnRecord], sources: &'a [TurnSource]) -> Vec<Option<&'a TurnSource>> {
    let mut used = vec![false; sources.len()];
    records
        .iter()
        .map(|record| {
            let same = (0..sources.len()).find(|&i| !used[i] && sources[i].text().trim() == record.user);
            let index = same.or_else(|| (0..sources.len()).find(|&i| !used[i]))?;
            used[index] = true;
            Some(&sources[index])
        })
        .collect()
}

/// One entry per finished turn.
pub fn report(records: &[TurnRecord], sources: &[TurnSource], timeline: &Timeline, wav: &Path) -> Result<Vec<Value>> {
    let audio = vts_voice::Audio::read_wav(wav).with_context(|| format!("cannot read {}", wav.display()))?;
    let matched = match_sources(records, sources);
    let mut turns = Vec::new();
    for (record, source) in records.iter().zip(matched) {
        let rows: Vec<&Row> =
            timeline.rows.iter().filter(|r| r.turn == Some(record.turn) && r.phase == Phase::Speaking).collect();
        let cues: Vec<Value> = timeline
            .rows
            .iter()
            .flat_map(|r| {
                r.cues
                    .iter()
                    .zip(&r.cue_turns)
                    .filter(|&(_, &turn)| turn == record.turn)
                    .map(move |(c, _)| json!({ "t": r.t, "cue": cue_name(c) }))
            })
            .collect();
        let speech = rows.first().map(|r| json!({ "from": r.t, "to": rows.last().map(|r| r.t) }));
        let source = match source {
            Some(TurnSource::Heard { heard, file }) => {
                let reference = file.as_ref().and_then(|f| std::fs::read_to_string(f.with_extension("txt")).ok());
                let reference = reference.map(|r| r.trim().to_owned());
                json!({
                    "kind": "spoken",
                    "file": file,
                    "reference": reference,
                    "heard": heard.text,
                    "language": heard.code,
                    "cer": reference.as_deref().map(|r| vts_stt::cer::cer(r, &heard.text)),
                    "confidence": heard.confidence,
                    "speech_seconds": heard.speech_secs,
                    "transcribe_seconds": heard.transcribe_secs,
                    "end_of_speech_to_transcript": heard.delay(),
                })
            }
            Some(TurnSource::Typed(text)) => json!({ "kind": "typed", "text": text }),
            None => Value::Null,
        };
        let l = record.latencies;
        turns.push(json!({
            "turn": record.turn,
            "source": source,
            "user": record.user,
            "reply": record.said,
            "interrupted": record.interrupted,
            "error": record.error,
            "latencies_after_end_of_speech": {
                "turn_received": l.received,
                "first_token": l.first_token,
                "first_sentence": l.first_sentence,
                "first_audio": l.first_audio,
                "first_sound": l.first_sound,
                "voice_rtf": l.real_time_factor,
                "gaps": l.gaps,
            },
            "speech_in_wav": speech,
            "lipsync": lipsync(&rows, &audio),
            "cues": cues,
        }));
    }
    Ok(turns)
}

/// The report in a few lines.
pub fn print(turns: &[Value]) {
    for turn in turns {
        let source = &turn["source"];
        if source["kind"] == "spoken" {
            println!(
                "turn {}: heard [{}] {} (CER {}, {:.2} s after the end of speech)",
                turn["turn"],
                source["language"].as_str().unwrap_or("?"),
                source["heard"].as_str().unwrap_or(""),
                source["cer"].as_f64().map_or("-".into(), |c| format!("{c:.3}")),
                source["end_of_speech_to_transcript"].as_f64().unwrap_or(f64::NAN),
            );
        } else {
            println!("turn {}: typed {}", turn["turn"], turn["user"].as_str().unwrap_or(""));
        }
        println!("  reply: {}", turn["reply"].as_str().unwrap_or(""));
        let l = &turn["latencies_after_end_of_speech"];
        let s = |k: &str| l[k].as_f64().map_or("-".into(), |v| format!("{v:.2}"));
        println!(
            "  after the end of speech: transcript {} · token {} · audio {} · sound {} s; voice RTF {}",
            s("turn_received"),
            s("first_token"),
            s("first_audio"),
            s("first_sound"),
            s("voice_rtf")
        );
        let lip = &turn["lipsync"];
        if !lip.is_null() {
            let f = |k: &str| lip[k].as_f64().map_or("-".into(), |v| format!("{v:.2}"));
            println!(
                "  mouth vs audio level: r {} (puppet {}), best lag {} ms (r {}); open {} of the voiced time",
                f("r_open_level"),
                f("r_puppet_mouth_level"),
                lip["best_lag_ms"],
                f("r_at_best_lag"),
                f("open_share_while_voiced"),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(turn: u64, user: &str) -> TurnRecord {
        TurnRecord {
            turn,
            user: user.into(),
            said: String::new(),
            interrupted: false,
            latencies: vts_live::Latencies::default(),
            error: None,
        }
    }

    fn heard(text: &str) -> TurnSource {
        let now = Instant::now();
        TurnSource::heard(
            Heard {
                text: text.into(),
                code: "ko".into(),
                language: None,
                confidence: 0.9,
                speech_secs: 1.0,
                transcribe_secs: 1.0,
                ended_at: now,
                sent_at: now,
            },
            None,
        )
    }

    /// A spoken turn polled after a typed one that was sent later: each
    /// record still gets its own source (not the other's CER and text).
    #[test]
    fn records_find_their_own_sources() {
        let records = [record(1, "타이핑했어"), record(2, "말했어")];
        let sources = [heard("말했어"), TurnSource::typed("타이핑했어".into())];
        let matched = match_sources(&records, &sources);
        assert!(matches!(matched[0], Some(TurnSource::Typed(t)) if t == "타이핑했어"));
        assert!(matches!(matched[1], Some(TurnSource::Heard { heard, .. }) if heard.text == "말했어"));
        // Without a text to go by, in order.
        let matched = match_sources(&[record(1, "?"), record(2, "!")], &sources);
        assert_eq!(
            matched.iter().map(|s| s.map(TurnSource::text)).collect::<Vec<_>>(),
            [Some("말했어"), Some("타이핑했어")]
        );
    }
}
