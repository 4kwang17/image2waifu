//! The Rust tokenizer gives the same IDs as the Python one Qwen3-TTS uses.
//!
//! `fixtures/tokenizer_ids.json` was dumped once from
//! `Qwen3TTSProcessor` (`Qwen2TokenizerFast`, transformers 4.57.3): Korean,
//! Japanese, English and mixed text, NFD Hangul, full-width forms, emoji,
//! odd whitespace and the chat templates with their special tokens. The
//! test needs a Qwen3-TTS snapshot in the Hugging Face cache (any of the
//! three: they share the tokenizer files) and is skipped without one.

use vts_voice::talker::{Checkpoint, TextTokenizer};

#[derive(serde::Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

#[derive(serde::Deserialize)]
struct Case {
    text: String,
    ids: Vec<u32>,
}

fn tokenizer() -> Option<TextTokenizer> {
    let dir = Checkpoint::ALL.into_iter().find_map(|c| c.locate().ok())?;
    Some(TextTokenizer::from_dir(&dir).expect("tokenizer files load"))
}

#[test]
fn ids_match_the_python_tokenizer() {
    let Some(tok) = tokenizer() else {
        eprintln!("skipped: no Qwen3-TTS snapshot in the Hugging Face cache");
        return;
    };
    let fixture: Fixture = serde_json::from_str(include_str!("fixtures/tokenizer_ids.json")).unwrap();
    assert!(fixture.cases.len() >= 20);
    let mut failures = Vec::new();
    for case in &fixture.cases {
        let ids = tok.encode(&case.text).unwrap();
        if ids != case.ids {
            failures.push(format!("{:?}\n  rust:   {ids:?}\n  python: {:?}", case.text, case.ids));
        }
    }
    assert!(failures.is_empty(), "{} mismatches:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn special_tokens_have_the_config_ids() {
    let Some(tok) = tokenizer() else {
        eprintln!("skipped: no Qwen3-TTS snapshot in the Hugging Face cache");
        return;
    };
    assert_eq!(tok.token_id("<|im_start|>"), Some(151644));
    assert_eq!(tok.token_id("<|im_end|>"), Some(151645));
    assert_eq!(tok.token_id("<tts_pad>"), Some(151671));
    assert_eq!(tok.token_id("<tts_text_bos>"), Some(151672));
    assert_eq!(tok.token_id("<tts_text_eod>"), Some(151673));
    assert_eq!(tok.token_id("assistant"), Some(77091));
}
