//! Measuring the lip-sync's vowel templates on the voice itself: the voice
//! holds each vowel once (`아아아아.`, `ああああ。`, ...), and the templates
//! are the median envelopes of those clips ([`VowelProfile::calibrate`]).
//! Templates measured on the voice read its vowels better than the
//! defaults (measured on another voice) or the synthetic ones
//! (docs/design/live.md, section 4). The TTS worker
//! does it while the conversation is idle, and keeps the result in the
//! user's cache, keyed by the voice, so it happens once per voice.

use std::path::PathBuf;

use crate::lipsync::{BANDS, VOWEL_COUNT, VowelProfile};

/// The first line of a cached profile.
const HEADER: &str = "vts-live vowel templates 1";

/// The syllables the voice holds for each vowel (`a i u e o`).
pub fn vowel_texts(language: vts_voice::Language) -> [(char, &'static str); VOWEL_COUNT] {
    match language {
        vts_voice::Language::Japanese => {
            [('a', "ああああ。"), ('i', "いいいい。"), ('u', "うううう。"), ('e', "ええええ。"), ('o', "おおおお。")]
        }
        _ => [('a', "아아아아."), ('i', "이이이이."), ('u', "우우우우."), ('e', "에에에에."), ('o', "오오오오.")],
    }
}

/// FNV-1a, 64 bits: a stable name for a voice in the cache.
pub fn fingerprint(parts: &[&[u8]]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for part in parts {
        for byte in part.iter().chain(&[0xff]) {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    format!("{hash:016x}")
}

/// The user's cache folder for vowel templates: `vtuber-studio/lipsync`
/// in `$XDG_CACHE_HOME` (or `~/.cache`), `~/Library/Caches` on macOS,
/// `%LOCALAPPDATA%` on Windows; `VTS_LIVE_CACHE` names another.
pub fn cache_dir() -> Option<PathBuf> {
    let env = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(dir) = env("VTS_LIVE_CACHE") {
        return Some(dir);
    }
    let base = if cfg!(windows) {
        env("LOCALAPPDATA")?
    } else if cfg!(target_os = "macos") {
        env("HOME")?.join("Library/Caches")
    } else {
        env("XDG_CACHE_HOME").or_else(|| Some(env("HOME")?.join(".cache")))?
    };
    Some(base.join("vtuber-studio").join("lipsync"))
}

/// The cached templates of the voice named `key`, if any.
pub fn load(key: &str) -> Option<VowelProfile> {
    let text = std::fs::read_to_string(cache_dir()?.join(format!("{key}.txt"))).ok()?;
    parse(&text)
}

/// Keeps `profile` for the voice named `key` (a failure only costs a
/// measurement next time).
pub fn save(key: &str, profile: &VowelProfile) {
    let Some(dir) = cache_dir() else { return };
    if let Err(e) = save_in(&dir, key, profile) {
        eprintln!("vts-live: cannot keep the vowel templates in {}: {e}", dir.display());
    }
}

/// Writes the profile to `dir/key.txt` through a temporary file, so a
/// reader never sees half of it.
fn save_in(dir: &std::path::Path, key: &str, profile: &VowelProfile) -> std::io::Result<()> {
    let mut text = format!("{HEADER}\nspread {}\n", profile.spread);
    for (vowel, template) in "aiueo".chars().zip(&profile.templates) {
        let values: Vec<String> = template.iter().map(|v| format!("{v:.3}")).collect();
        text.push_str(&format!("{vowel} {}\n", values.join(" ")));
    }
    let path = dir.join(format!("{key}.txt"));
    // Unique per save, also between the threads of one process.
    static SAVES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SAVES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = dir.join(format!(".{key}.{}.{n}.tmp", std::process::id()));
    let written = std::fs::create_dir_all(dir)
        .and_then(|()| std::fs::write(&tmp, text))
        .and_then(|()| std::fs::rename(&tmp, &path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

fn parse(text: &str) -> Option<VowelProfile> {
    let mut lines = text.lines();
    if lines.next()? != HEADER {
        return None;
    }
    let spread: f32 = lines.next()?.strip_prefix("spread ")?.trim().parse().ok()?;
    let mut templates = [[0.0; BANDS]; VOWEL_COUNT];
    for (vowel, template) in "aiueo".chars().zip(templates.iter_mut()) {
        let line = lines.next()?;
        let mut fields = line.split_whitespace();
        if fields.next()? != vowel.to_string() {
            return None;
        }
        for slot in template.iter_mut() {
            *slot = fields.next()?.parse().ok().filter(|v: &f32| v.is_finite())?;
        }
        if fields.next().is_some() {
            return None;
        }
    }
    (spread.is_finite() && spread > 0.0).then_some(VowelProfile { templates, spread })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiles_round_trip_through_the_cache_text() {
        let mut profile = VowelProfile::synthetic(24_000);
        profile.templates[2][5] = -3.25;
        let dir = std::env::temp_dir().join(format!("vts-live-cache-{}", std::process::id()));
        let key = fingerprint(&[b"voice", b"Qwen/Qwen3-TTS-12Hz-0.6B-Base"]);
        assert_eq!(key.len(), 16);
        assert_ne!(key, fingerprint(&[b"voic", b"eQwen/Qwen3-TTS-12Hz-0.6B-Base"]), "parts are kept apart");
        let path = dir.join(format!("{key}.txt"));
        std::fs::create_dir_all(&dir).unwrap();
        let mut text = format!("{HEADER}\nspread {}\n", profile.spread);
        for (vowel, template) in "aiueo".chars().zip(&profile.templates) {
            let values: Vec<String> = template.iter().map(|v| format!("{v:.3}")).collect();
            text.push_str(&format!("{vowel} {}\n", values.join(" ")));
        }
        std::fs::write(&path, &text).unwrap();
        let back = parse(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(back.templates[2][5], -3.25);
        for (a, b) in back.templates.iter().flatten().zip(profile.templates.iter().flatten()) {
            assert!((a - b).abs() < 1e-3);
        }
        assert!(parse(&text.replace("spread", "spead")).is_none());
        assert!(parse(&text.replace(HEADER, "something else")).is_none());
        assert!(parse(&text.replacen(" -3.250", " NaN", 1)).is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Two conversations in one process measuring the same voice save at
    /// once: each save has a temporary file of its own.
    #[test]
    fn saves_of_one_voice_at_once_do_not_collide() {
        let dir = std::env::temp_dir().join(format!("vts-live-saves-{}", std::process::id()));
        let profile = VowelProfile::synthetic(24_000);
        let failures = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..25 {
                        if save_in(&dir, "voice", &profile).is_err() {
                            failures.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        }
                    }
                });
            }
        });
        assert_eq!(failures.into_inner(), 0);
        assert!(parse(&std::fs::read_to_string(dir.join("voice.txt")).unwrap()).is_some());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
