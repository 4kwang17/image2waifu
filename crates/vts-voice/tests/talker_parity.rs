//! The talker, code predictor and speaker encoder against tensors dumped
//! from the Python reference (CPU, float32).
//!
//! The fixture is `workspace/out/voice/fixtures/talker_0.6b.safetensors`
//! (about 11 MB, not committed), written by the dump script described in
//! `docs/design/voice.md` ("Parity") from Qwen3-TTS-12Hz-0.6B-Base. The tests
//! are skipped when the fixture or the model is absent. They are heavy: run
//! them with `cargo test --release -p vts-voice --test talker_parity`; on a
//! GPU with `--features cuda` and `VTS_TEST_DTYPE=bf16` for the reduced
//! precision (see `tests/common/mod.rs`).

mod common;

use std::path::PathBuf;
use std::sync::MutexGuard;

use candle_core::{DType, Device, Tensor};
use vts_voice::talker::mel::{MelConfig, log_mel};
use vts_voice::talker::weights::SafeTensors;
use vts_voice::talker::{Checkpoint, Conditioning, GenerateOptions, LoadOptions, Request, Talker};
use vts_voice::{Frame, Language};

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../workspace/out/voice/fixtures/talker_0.6b.safetensors")
}

fn setup() -> Option<(SafeTensors, Talker, MutexGuard<'static, ()>)> {
    let path = fixture_path();
    if !path.is_file() {
        eprintln!("skipped: no fixture at {}", path.display());
        return None;
    }
    let Ok(dir) = Checkpoint::Base0_6B.locate() else {
        eprintln!("skipped: Qwen3-TTS-12Hz-0.6B-Base is not in the Hugging Face cache");
        return None;
    };
    let fixture = SafeTensors::open(&path).unwrap();
    let turn = common::model_turn();
    let talker = Talker::load(&dir, &common::load_options()).unwrap();
    Some((fixture, talker, turn))
}

fn get(f: &SafeTensors, name: &str) -> Tensor {
    f.get(name, DType::F32, &Device::Cpu).unwrap()
}

/// `max |a - b| / max |b|`.
fn rel_err(a: &Tensor, b: &Tensor) -> f32 {
    let a = a.to_device(&Device::Cpu).unwrap().to_dtype(DType::F32).unwrap().flatten_all().unwrap();
    let b = b.to_device(&Device::Cpu).unwrap().to_dtype(DType::F32).unwrap().flatten_all().unwrap();
    assert_eq!(a.dims(), b.dims(), "shapes differ");
    let diff = (a - &b).unwrap().abs().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap();
    let scale = b.abs().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap().max(1e-12);
    diff / scale
}

fn codes(f: &SafeTensors, name: &str) -> Vec<Frame> {
    let t = f.get(name, DType::I64, &Device::Cpu).unwrap();
    t.to_vec2::<i64>()
        .unwrap()
        .into_iter()
        .map(|row| {
            let mut frame = [0u32; 16];
            for (d, s) in frame.iter_mut().zip(row) {
                *d = s as u32;
            }
            frame
        })
        .collect()
}

struct Case {
    name: &'static str,
    language: Language,
    non_streaming: bool,
}

const TEXT: &str = "안녕하세요, 저는 가상 유튜버예요. 오늘도 즐겁게 이야기해요!";
const INSTRUCT: &str = "明るく元気な若い女性の声。少し高めで、はきはきと話す。";

fn check_case(f: &SafeTensors, talker: &Talker, case: &Case, conditioning: Conditioning) {
    let name = case.name;
    let req = Request { text: TEXT, language: case.language, conditioning, non_streaming: case.non_streaming };

    let ids: Vec<u32> = f
        .get(&format!("{name}.input_ids"), DType::I64, &Device::Cpu)
        .unwrap()
        .to_vec1::<i64>()
        .unwrap()
        .into_iter()
        .map(|i| i as u32)
        .collect();
    let ours = talker
        .tokenizer()
        .encode(&format!("<|im_start|>assistant\n{TEXT}<|im_end|>\n<|im_start|>assistant\n"))
        .unwrap();
    assert_eq!(ours, ids, "{name}: input ids");

    let prompt = talker.prompt(&req).unwrap();
    let e = rel_err(&prompt.embeds.squeeze(0).unwrap(), &get(f, &format!("{name}.embeds")));
    let tr = rel_err(&prompt.trailing.squeeze(0).unwrap(), &get(f, &format!("{name}.trailing")));
    let pad = rel_err(&prompt.tts_pad.flatten_all().unwrap(), &get(f, &format!("{name}.tts_pad")));
    eprintln!("{name}: prompt {:?} rel err {e:.2e}, trailing {tr:.2e}, tts_pad {pad:.2e}", prompt.embeds.dims());
    let tol = common::loose(1e-5);
    assert!(e < tol && tr < tol && pad < tol, "{name}: prompt differs");

    let (states, logits) = talker.prefill_trace(&prompt).unwrap();
    let mut worst = 0f32;
    for (i, h) in states.iter().enumerate() {
        let err = rel_err(&h.squeeze(0).unwrap(), &get(f, &format!("{name}.hidden{i}")));
        worst = worst.max(err);
        if i % 7 == 0 || i + 1 == states.len() {
            eprintln!("{name}: layer {i:2} input rel err {err:.2e}");
        }
    }
    let l = rel_err(&logits, &get(f, &format!("{name}.logits0")));
    eprintln!("{name}: worst hidden rel err {worst:.2e}, logits rel err {l:.2e}");
    assert!(worst < common::loose(1e-3), "{name}: hidden states differ ({worst:.2e})");
    assert!(l < common::loose(1e-3), "{name}: logits differ ({l:.2e})");

    let expected = codes(f, &format!("{name}.codes"));
    let opts = GenerateOptions::greedy(talker.generation_config(), expected.len() + 1);
    let start = std::time::Instant::now();
    let generation = talker.generate_from(&prompt, &opts, |_| true).unwrap();
    let secs = start.elapsed().as_secs_f64();
    eprintln!(
        "{name}: prefill {:.2} s, talker {:.2} s, code predictor {:.2} s",
        generation.prefill.as_secs_f64(),
        generation.talker.as_secs_f64(),
        generation.predictor.as_secs_f64()
    );
    let frames = generation.frames;
    let same = frames.iter().zip(&expected).take_while(|(a, b)| a == b).count();
    let tokens_equal: usize =
        frames.iter().zip(&expected).map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x == y).count()).sum();
    eprintln!(
        "{name}: {} frames in {secs:.1} s (RTF {:.2}); first {same} frames identical, {tokens_equal}/{} tokens equal",
        frames.len(),
        secs / (frames.len() as f64 / 12.5),
        expected.len() * 16
    );
    if same < expected.len() {
        eprintln!(
            "{name}: frame {same}: rust {:?}\n{name}:          python {:?}",
            frames.get(same),
            expected.get(same)
        );
    }
    greedy_agrees(name, frames.len(), expected.len(), same);
}

/// Greedy codes: in f32 the same as the reference's for at least half the
/// frames (then a near tie may go the other way), and as many. In reduced
/// precision only reported.
fn greedy_agrees(name: &str, frames: usize, expected: usize, same: usize) {
    if common::reduced() {
        return eprintln!("{name}: reduced precision: {same}/{expected} frames identical, {frames} made");
    }
    assert_eq!(frames, expected, "{name}: frame count");
    assert!(same >= expected / 2, "{name}: greedy codes diverge at frame {same}");
}

#[test]
fn talker_matches_the_reference() {
    let Some((f, talker, _turn)) = setup() else { return };
    let spk = get(&f, "speaker_embedding").to_vec1::<f32>().unwrap();
    check_case(
        &f,
        &talker,
        &Case { name: "xvec_ko", language: Language::Korean, non_streaming: false },
        Conditioning::SpeakerEmbedding(&spk),
    );
    check_case(
        &f,
        &talker,
        &Case { name: "design_ja", language: Language::Japanese, non_streaming: true },
        Conditioning::Description(INSTRUCT),
    );
    check_case(
        &f,
        &talker,
        &Case { name: "auto", language: Language::Auto, non_streaming: false },
        Conditioning::Nothing,
    );
}

#[test]
fn code_predictor_heads_match_on_the_first_frame() {
    let Some((f, talker, _turn)) = setup() else { return };
    let spk = get(&f, "speaker_embedding").to_vec1::<f32>().unwrap();
    let req = Request {
        text: TEXT,
        language: Language::Korean,
        conditioning: Conditioning::SpeakerEmbedding(&spk),
        non_streaming: false,
    };
    let prompt = talker.prompt(&req).unwrap();
    let expected = codes(&f, "xvec_ko.codes");
    let heads: Vec<Tensor> = (0..15).map(|i| get(&f, &format!("xvec_ko.head{i}"))).collect();
    let ours = talker.predictor_trace(&prompt, &expected[0]).unwrap();
    let mut worst = 0f32;
    for (i, (a, b)) in ours.iter().zip(&heads).enumerate() {
        let err = rel_err(a, b);
        worst = worst.max(err);
        assert!(err < common::loose(1e-3), "head {i}: rel err {err:.2e}");
    }
    eprintln!("code predictor heads: worst rel err {worst:.2e}");
    assert_eq!(ours.len(), 15);
}

#[test]
fn speaker_encoder_matches_the_reference() {
    let Some((f, talker, _turn)) = setup() else { return };
    let audio = get(&f, "audio").to_vec1::<f32>().unwrap();
    let (mel, frames) = log_mel(&audio, &MelConfig::SPEAKER);
    let mel = Tensor::from_vec(mel, (frames, 128), &Device::Cpu).unwrap();
    let mel_err = rel_err(&mel, &get(&f, "mel"));
    let emb = talker.speaker_embedding(&audio).unwrap();
    let emb = Tensor::new(emb.as_slice(), &Device::Cpu).unwrap();
    let emb_err = rel_err(&emb, &get(&f, "speaker_embedding"));
    eprintln!("mel rel err {mel_err:.2e}, embedding rel err {emb_err:.2e}");
    assert!(mel_err < 1e-4, "mel differs ({mel_err:.2e})");
    assert!(emb_err < common::loose(1e-3), "speaker embedding differs ({emb_err:.2e})");
}

/// The 1.7B VoiceDesign model: the instruction prompt, the wider talker and
/// the projection into the code predictor. The fixture
/// (`talker_1.7b_design.safetensors`) keeps every fourth layer's input.
#[test]
fn voice_design_1_7b_matches_the_reference() {
    let path = fixture_path().with_file_name("talker_1.7b_design.safetensors");
    if !path.is_file() {
        eprintln!("skipped: no fixture at {}", path.display());
        return;
    }
    let Ok(dir) = Checkpoint::VoiceDesign1_7B.locate() else {
        eprintln!("skipped: Qwen3-TTS-12Hz-1.7B-VoiceDesign is not in the Hugging Face cache");
        return;
    };
    let f = SafeTensors::open(&path).unwrap();
    let _turn = common::model_turn();
    let talker = Talker::load(&dir, &common::load_options()).unwrap();
    let name = "design_ko";
    let req = Request {
        text: TEXT,
        language: Language::Korean,
        conditioning: Conditioning::Description(
            "A bright, cheerful young woman's voice, slightly high-pitched, speaking clearly and warmly.",
        ),
        non_streaming: true,
    };
    let prompt = talker.prompt(&req).unwrap();
    let e = rel_err(&prompt.embeds.squeeze(0).unwrap(), &get(&f, &format!("{name}.embeds")));
    eprintln!("1.7B: prompt {:?} rel err {e:.2e}", prompt.embeds.dims());
    assert!(e < common::loose(1e-5), "prompt differs ({e:.2e})");

    let (states, logits) = talker.prefill_trace(&prompt).unwrap();
    let mut worst = 0f32;
    for (i, h) in states.iter().enumerate() {
        let key = format!("{name}.hidden{i}");
        if f.contains(&key) {
            let err = rel_err(&h.squeeze(0).unwrap(), &get(&f, &key));
            eprintln!("1.7B: layer {i:2} input rel err {err:.2e}");
            worst = worst.max(err);
        }
    }
    let l = rel_err(&logits, &get(&f, &format!("{name}.logits0")));
    assert!(worst < common::loose(1e-3) && l < common::loose(1e-3), "hidden {worst:.2e}, logits {l:.2e}");

    let expected = codes(&f, &format!("{name}.codes"));
    let heads = talker.predictor_trace(&prompt, &expected[0]).unwrap();
    let mut worst_head = 0f32;
    for (i, h) in heads.iter().enumerate() {
        let err = rel_err(h, &get(&f, &format!("{name}.head{i}")));
        worst_head = worst_head.max(err);
        assert!(err < common::loose(1e-3), "head {i}: rel err {err:.2e}");
    }
    eprintln!("1.7B: logits rel err {l:.2e}, code predictor heads worst rel err {worst_head:.2e}");

    let opts = GenerateOptions::greedy(talker.generation_config(), expected.len() + 1);
    let generation = talker.generate_from(&prompt, &opts, |_| true).unwrap();
    let same = generation.frames.iter().zip(&expected).take_while(|(a, b)| a == b).count();
    eprintln!(
        "1.7B: {} frames, first {same} identical; prefill {:.2} s, talker {:.2} s, predictor {:.2} s (RTF {:.2})",
        generation.frames.len(),
        generation.prefill.as_secs_f64(),
        generation.talker.as_secs_f64(),
        generation.predictor.as_secs_f64(),
        generation.real_time_factor()
    );
    greedy_agrees("1.7B", generation.frames.len(), expected.len(), same);
}

/// In-context cloning (the Base models' ICL prompt): the reference clip's
/// transcript and codes, streaming and not. The codes and the speaker
/// embedding come from the fixture, so only the talker is compared here
/// (the codec encoder has its own parity test).
#[test]
fn in_context_prompt_matches_the_reference() {
    let Some((f, talker, _turn)) = setup() else { return };
    if !f.contains("icl.ref_codes") {
        eprintln!("skipped: the fixture has no in-context cases");
        return;
    }
    let spk = get(&f, "icl.speaker_embedding").to_vec1::<f32>().unwrap();
    let reference = codes(&f, "icl.ref_codes");
    let ref_text = "안녕하세요! 저는 오늘부터 여러분과 함께할 버튜버, 미카예요. 잘 부탁드려요!";
    for (name, non_streaming) in [("icl_ko", false), ("icl_ko_ns", true)] {
        let req = Request {
            text: TEXT,
            language: Language::Korean,
            conditioning: Conditioning::Reference { embedding: &spk, text: ref_text, frames: &reference },
            non_streaming,
        };
        let prompt = talker.prompt(&req).unwrap();
        let e = rel_err(&prompt.embeds.squeeze(0).unwrap(), &get(&f, &format!("{name}.embeds")));
        let tr = rel_err(&prompt.trailing.squeeze(0).unwrap(), &get(&f, &format!("{name}.trailing")));
        eprintln!(
            "{name}: prompt {:?} rel err {e:.2e}, trailing {:?} {tr:.2e}",
            prompt.embeds.dims(),
            prompt.trailing.dims()
        );
        assert!(e < common::loose(1e-5) && tr < common::loose(1e-5), "{name}: prompt differs");
        let expected = codes(&f, &format!("{name}.codes"));
        let opts = GenerateOptions::greedy(talker.generation_config(), expected.len() + 1);
        let frames = talker.generate_from(&prompt, &opts, |_| true).unwrap().frames;
        let same = frames.iter().zip(&expected).take_while(|(a, b)| a == b).count();
        eprintln!("{name}: {} frames, first {same} identical", frames.len());
        greedy_agrees(name, frames.len(), expected.len(), same);
    }
}

/// One-token texts ("네", "!") in the x-vector streaming prompt: the
/// reference's `text[4:-5]` is empty, so only the end marker trails. And an
/// in-context prompt whose text and frames are equally long, which needs no
/// padding. Neither may build a zero-length tensor (a GPU refuses some).
#[test]
fn one_token_texts_and_equal_lengths_make_prompts() {
    let Some((f, talker, _turn)) = setup() else { return };
    let spk = get(&f, "speaker_embedding").to_vec1::<f32>().unwrap();
    // tts_eos as the prompt makes it (beside tts_bos and tts_pad: a GPU's
    // products may round a lone row differently).
    let c = talker.config();
    let specials = talker.text_embed(&[c.tts_bos_token_id, c.tts_eos_token_id, c.tts_pad_token_id]).unwrap();
    let eos = specials.narrow(1, 1, 1).unwrap();
    for text in ["네", "응", "!", "아", "あ", "😀"] {
        let req = Request {
            text,
            language: Language::Auto,
            conditioning: Conditioning::SpeakerEmbedding(&spk),
            non_streaming: false,
        };
        let prompt = talker.prompt(&req).unwrap_or_else(|e| panic!("{text}: {e}"));
        assert_eq!(prompt.trailing.dims(), eos.dims(), "{text}: only tts_eos trails");
        assert!(rel_err(&prompt.trailing, &eos) == 0.0, "{text}: the trailing input is tts_eos");
        let opts = GenerateOptions::greedy(talker.generation_config(), 4);
        let frames = talker.generate_from(&prompt, &opts, |_| true).unwrap().frames;
        assert_eq!(frames.len(), 3, "{text}");
    }
    if !f.contains("icl.ref_codes") {
        return eprintln!("skipped the in-context case: the fixture has none");
    }
    let ref_text = "안녕하세요!";
    let ref_ids = talker.tokenizer().encode(&format!("<|im_start|>assistant\n{ref_text}<|im_end|>\n")).unwrap();
    let text_ids = talker
        .tokenizer()
        .encode(&format!("<|im_start|>assistant\n{TEXT}<|im_end|>\n<|im_start|>assistant\n"))
        .unwrap();
    // text' = reference transcript, text, tts_eos; codec' = codec BOS, frames.
    let t1 = (ref_ids.len() - 5) + (text_ids.len() - 8) + 1;
    let reference: Vec<Frame> = codes(&f, "icl.ref_codes").into_iter().cycle().take(t1 - 1).collect();
    let req = Request {
        text: TEXT,
        language: Language::Korean,
        conditioning: Conditioning::Reference { embedding: &spk, text: ref_text, frames: &reference },
        non_streaming: false,
    };
    let prompt = talker.prompt(&req).unwrap();
    assert_eq!(prompt.trailing.dim(1).unwrap(), 1, "tts_pad trails");
    assert!(rel_err(&prompt.trailing, &prompt.tts_pad) == 0.0);
}

/// A frame's input is the sum of its 16 token embeddings, which the
/// reference forms as one reduction (`cat(...).sum(1)`): in bf16 that is
/// the f32 sum rounded once, not a running bf16 sum.
#[test]
fn frame_inputs_round_once_in_bf16() {
    let Some((f, _, _turn)) = setup() else { return };
    let dir = Checkpoint::Base0_6B.locate().unwrap();
    let talker = Talker::load(&dir, &LoadOptions { dtype: DType::BF16, ..common::load_options() }).unwrap();
    let frames: Vec<Frame> =
        if f.contains("icl.ref_codes") { codes(&f, "icl.ref_codes") } else { codes(&f, "xvec_ko.codes") };
    let ours = talker.frame_embeds(&frames).unwrap().to_dtype(DType::F32).unwrap();
    let mut exact: Option<Tensor> = None;
    for (g, table) in talker.codebook_tables().into_iter().enumerate() {
        let ids: Vec<u32> = frames.iter().map(|fr| fr[g]).collect();
        let ids = Tensor::new(ids.as_slice(), table.device()).unwrap();
        let rows = table.index_select(&ids, 0).unwrap().to_dtype(DType::F32).unwrap();
        exact = Some(match exact {
            None => rows,
            Some(sum) => (sum + rows).unwrap(),
        });
    }
    let once = exact.unwrap().to_dtype(DType::BF16).unwrap().to_dtype(DType::F32).unwrap().unsqueeze(0).unwrap();
    let diff = (ours - once).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap();
    let diff = diff.to_device(&Device::Cpu).unwrap().to_scalar::<f32>().unwrap();
    eprintln!("{} frames: bf16 frame inputs differ from one rounding by {diff:.1e}", frames.len());
    assert_eq!(diff, 0.0);
}
