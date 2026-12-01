# Voice

Status: v1. The text tokenizer, the talker, the code predictor and the
speaker encoder (`crates/vts-voice/src/talker/`) and the codec decoder and
encoder (`crates/vts-voice/src/codec/`) are ported from Qwen3-TTS
(Apache-2.0, <https://github.com/QwenLM/Qwen3-TTS>) and match the reference
token for token (greedy) and sample for sample. A voice is designed from a
description once and then reused for any Korean or Japanese text, on the CPU
at about real time with the 0.6B model.

```
           "A bright, cheerful young woman..."            reference clip (24 kHz) + transcript
                        │                                          │
text ─► tokenizer ─► talker (28-layer Qwen3 decoder) ─► code predictor (5 layers) ─► frames [T × 16]
         Qwen2 BPE   │ VoiceDesign: the description             codebooks 1–15         12.5 / s
                     │ Base: speaker embedding (ECAPA-TDNN on the clip)                  │
                     │       + the clip's frames and transcript in context (ICL)         ▼
                     └───────────────────────────────────────────── codec decoder ─► 24 kHz audio
```

The design flow is the one every stage follows: show the result, let the
user check and redo it. Here the result is a sample sentence in the
designed voice; once the user accepts it, that clip *is* the voice.

| checkpoint | role | talker width | memory (CPU, compact) | real-time factor (CPU) |
|---|---|---|---|---|
| `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | voice from a description | 2048 | 4.4 GB | 1.6 |
| `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | speak in a stored voice | 2048 | 4.4 GB | 1.6 |
| `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | the same, smaller | 1024 | 2.4 GB | 1.1 |

Memory is the whole process with the codec loaded; the factor is generation
time over audio time (lower is faster) with the talker's weights in bf16
(see "Precision" below), measured on the development laptop (Core Ultra 7
255HX, 20 threads, with four other agents building). The checkpoints are
read from the Hugging Face cache (`$HF_HUB_CACHE`, else `$HF_HOME/hub`, else
`$XDG_CACHE_HOME/huggingface/hub`, else `~/.cache/huggingface/hub`;
`talker::hub`) or an explicit directory; nothing
is downloaded yet (a download behind a feature can come later).

## Public API

`crates/vts-voice/src/lib.rs` is the contract between the two halves and
with the rest of the project:

- `Frame = [u32; 16]` (`NUM_CODEBOOKS`), `FRAME_RATE` = 12.5,
  `SAMPLE_RATE` = 24 000. The talker writes `Vec<Frame>`; the codec reads
  `codec::Codes` (frame-major, `Codes::new(16, frames.flatten())`).
- `Language` (`Auto`, `Korean`, `Japanese`, ... with `Language::parse("ko")`).
- `Audio { samples: Vec<f32>, sample_rate }` with `read_wav` / `write_wav`
  (through `codec::Wav`).
- `VoiceProfile` (serde, below): what the project stores per character.
- `VoiceDesigner::load(dir, &LoadOptions)` (1.7B VoiceDesign + codec):
  `speak(description, text, language, &SpeakOptions)` and
  `design(name, description, sample_text, language, audio_file, &opts)`,
  which returns the profile and the sample (`Utterance { audio, generation }`).
- `Speaker::load(Checkpoint::Base0_6B | Base1_7B, dir, &LoadOptions)` (a
  Base model, its speaker encoder, the codec encoder and decoder):
  `prepare(&mut profile, &clip)` adds this checkpoint's speaker embedding
  and the clip's frames; `speak(text, language, &profile) -> Audio`;
  `speak_with(..., &SpeakOptions) -> Utterance`;
  `speak_stream(..., &opts, chunk_frames, on_audio) -> Utterance` (below).
- `SpeakOptions { seed, in_context, greedy, max_seconds }`: a seed makes an
  utterance reproducible; `in_context` (default on) shows the Base model
  the reference clip too; `greedy` is for parity checks only (arg-max
  speech soon stalls into silence); `max_seconds` defaults to 3 s plus
  0.5 s per character.
- Lower level, `talker::Talker`: `load`, `prompt(&Request)`,
  `generate(&Request, &GenerateOptions) -> Generation` and
  `generate_from(&Prompt, &opts, on_frame)`, whose callback sees each frame
  as it is made (for `codec::CodecDecoder::stream`) and can stop early.
  `Generation` carries the frames, whether the model ended the utterance
  itself, and the prefill, talker and code-predictor times.
- `Error` wraps `codec::Error` and candle's.

```rust
let designer = VoiceDesigner::load(None, &LoadOptions::default())?;
let (mut voice, sample) = designer.design("mika", "A bright, cheerful young woman...",
    "안녕하세요! 저는 미카예요.", Language::Korean, "mika.wav", &SpeakOptions::default())?;
sample.audio.write_wav(dir.join("mika.wav"))?;
drop(designer);                                     // 1.7B and Base need not share memory

let speaker = Speaker::load(Checkpoint::Base0_6B, None, &LoadOptions::default())?;
speaker.prepare(&mut voice, &sample.audio)?;        // embedding + the clip's frames
voice.save(dir.join("mika.voice.json"))?;
let audio = speaker.speak("こんにちは、ミカです。", Language::Japanese, &voice)?;
```

`crates/vts-voice/examples/voice.rs` runs the same steps from the command
line (`design`, `speak`, `codes`, `similarity`); the integration step wires
them into `vts`.

### Voice profile

```jsonc
{
  "format": "vts-voice", "version": 1,          // anything else is refused
  "name": "mika",
  "description": "A bright, cheerful young woman ...",   // the VoiceDesign instruction
  "reference": {
    "audio": "mika.wav",                         // 24 kHz WAV beside the profile
    "text": "안녕하세요! 저는 ... 미카예요.",       // its transcript (for in-context cloning)
    "language": "korean",
    "seed": 7,                                   // how it was generated
    "frames": [[1995, 1180, ...], ...]           // the clip's codec frames (any 12 Hz model)
  },
  "embeddings": [                                // one per Base checkpoint prepared
    { "model": "Qwen/Qwen3-TTS-12Hz-0.6B-Base", "values": [ ... 1024 ] },
    { "model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "values": [ ... 2048 ] }
  ]
}
```

Unknown fields are refused. Embeddings are per checkpoint because the two
Base models' speaker encoders have different widths (the talker's); the
clip can always make more, so the clip is the voice and the rest is a
cache. A profile with only an embedding still speaks (x-vector only).

## Talker

`talker::Talker` loads a snapshot directory: `config.json`,
`generation_config.json`, the tokenizer files and `model.safetensors`.

### Text tokenizer

`TextTokenizer` is the Qwen2 byte-level BPE the reference loads through
transformers (`Qwen2TokenizerFast`, built from `vocab.json`, `merges.txt`
and `tokenizer_config.json` by `Qwen2Converter`), written here: added
tokens (all 33, special or not) are split off first, leftmost-longest, on
the raw text; the rest is NFC-normalised (`unicode-normalization`), split by
the Qwen2 pattern (`fancy-regex`, for its `\s+(?!\S)` look-ahead), mapped
through GPT-2's byte-to-unicode table and merged by rank (lowest first,
leftmost on ties). No BOS or EOS is added. The `tokenizers` crate would do
the same with a much larger dependency tree.

### Prompt

Every request is tokenised as the reference's chat template,
`<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n`:
the first 3 IDs are the role, the last 5 the closing, the rest the text.
`T(ids)` is `text_projection(text_embedding(ids))` (a SiLU MLP from the
2048-wide text embedding to the talker width), `C(ids)` the codec embedding.
With `tts_bos/eos/pad = T(<tts_text_bos>/<tts_text_eod>/<tts_pad>)`:

```
codec  = C(think, think_bos, <language>, think_eos)    or C(nothink, think_bos, think_eos) for Auto
         [+ speaker embedding]                          Base models
         + C(codec_pad, codec_bos)                      L positions in all
prompt = [T(<|im_start|>user\n{description}<|im_end|>\n)]     VoiceDesign only
         T(role)
         (tts_pad × (L-2), tts_bos) + codec[..L-1]
then one of:
  streaming      T(text[0]) + codec[L-1];   trailing = (T(text[1..]), tts_eos)
  non-streaming  (T(text), tts_eos) + C(codec_pad × (n+1)), tts_pad + C(codec_bos);
                 trailing = tts_pad
  in context     text' = (T(ref_text ++ text), tts_eos), codec' = (C(codec_bos), frames(ref));
                 streaming: text'[..|codec'|] + codec', trailing = the rest of text'
                 (or text' padded with tts_pad when shorter, trailing = tts_pad);
                 non-streaming: text' + C(codec_pad × |text'|), codec' + tts_pad
```

`frames(f)` is a frame's input: the sum of its 16 token embeddings
(codebook 0 through the talker's table, codebooks 1–15 through the code
predictor's). VoiceDesign speaks non-streaming and Base streaming, the
reference's defaults.

### Generation

The prompt runs once through the talker (prefill, filling the KV cache).
Then, per frame:

1. `codec_head` of the talker's last (normed) hidden state gives codebook
   0's logits. The control tokens (the top 1024 of the 3072) except the
   end token are suppressed, the end token is too for the first two steps
   (`min_new_tokens = 2`), and the tokens drawn so far are penalised
   (`repetition_penalty` 1.05). The end token ends the utterance.
2. The code predictor reads `[talker hidden, C(code 0)]` (through
   `small_to_mtp_projection`, 2048 → 1024, on the 1.7B models), with a fresh
   KV cache per frame, and draws codebooks 1–15 one by one, each read back
   through its own embedding and predicted by its own head.
3. The next talker input is `frames(frame) + trailing[i]` (or `tts_pad`
   once the text has run out).

Sampling follows `generation_config.json` (both stages: temperature 0.9,
top-k 50, top-p 1; the talker also the repetition penalty), in
transformers' order: penalty, end-token ban, suppression, temperature,
top-k, top-p, then a draw from the softmax. The random source is our own
seeded SplitMix64, so one seed gives the same utterance everywhere; it
cannot match torch's draws, so parity is checked greedily. The talker's RoPE
is the multimodal kind (interleaved sections 24/20/20), but its positions
are always text-like, all three axes equal, and then it is exactly the plain
rotate-half RoPE (θ = 10⁶) that the code is.

### Precision and speed

Activations are f32. On the CPU the checkpoint's bf16 weight matrices stay
bf16 in memory (`LoadOptions::compact_weights`, on by default) and are
widened inside each product: the f32 product of the same weight values the
reference multiplies (it widens them once at load), in half the memory (the
1.7B talker in 3.9 GB instead of about 7 GB) and, since one-token steps are
bound by reading the weights, about half the time. `talker::linear` does
those steps itself (one pass over each weight row, its dot products with up
to 16 input rows): candle's matmul packs the whole matrix even for one
input row and reached about a third of the memory bandwidth. Prompts (more
rows) widen each matrix on all threads and use candle's matmul. Other
devices, or `compact_weights: false`, use plain candle products in `dtype`.
The safetensors are read tensor by tensor with plain file reads
(`talker::weights`), so loading peaks at the final size (memory-mapping
would need `unsafe`, which the workspace forbids).

Per frame the code predictor's 15 sequential steps cost about twice the
talker's one (0.6B: 60 ms against 25 ms on the laptop under load), both near
the memory bandwidth. The reference in Python (float32, CPU, 8 threads) runs
at a real-time factor of about 2.1 (0.6B) and 6.5 (1.7B).

### GPU

The `cuda` feature needs the CUDA toolkit: `cargo check -p vts-voice
--features cuda` stops in `cudarc`'s build script without `nvcc`. On CUDA
run with `dtype: BF16` (the 1.7B talker in f32 would not fit 8 GB); this
path is untested until the toolkit is installed.

### Streaming

A companion should start talking before the sentence is done.
`Speaker::speak_stream` decodes every `chunk_frames` frames (4 = 0.32 s
is a good size) as soon as the talker has made them, through the codec's
causal state (`codec::DecoderState`, see "Codec"), and hands the samples to
a callback that can stop generation. The pieces join into exactly the
samples a one-pass decode of the same frames gives (checked: within 1e-6 of
`speak_with` with the same seed). For in-context cloning the codec state
must first have decoded the reference clip's frames; `Speaker` keeps that
primed state for the last voice it used, so only the first utterance in a
voice pays for it. With the 0.6B model under load, the first audio arrives
about 0.6 s (embedding only) to 0.9 s (in context, primed) after the call;
priming a 6.6 s clip costs about 3 s once.

## Voice reuse: design once, then reuse

1. **Design** (1.7B VoiceDesign): the user writes a description; the model
   speaks a sample sentence in that voice. Redo with another seed or
   wording until it is right.
2. **Keep the clip**: the accepted sample, its transcript and language
   become the profile's reference.
3. **Prepare** (a Base model): the speaker encoder turns the clip into this
   checkpoint's embedding, and the codec encoder turns it into frames.
4. **Speak** (Base, 0.6B or 1.7B): any text, Korean or Japanese, with the
   embedding and, in context, the clip's transcript and frames. The
   reference decodes the clip's frames in front of the new ones and drops
   their audio; so do we.

The speaker encoder (`talker::speaker`) is the reference's ECAPA-TDNN:
a log-mel spectrogram (`talker::mel`: 24 kHz, 1024-point FFT, hop 256, 128
Slaney mel bands to 12 kHz, reflect padding, the librosa filter bank), a
TDNN, three SE-Res2Net blocks (dilations 2, 3, 4), multi-layer aggregation,
attentive statistics pooling and a 1×1 projection to the talker width. All
convolutions pad "same" by reflection. Clips must be 24 kHz (our own
designed clips are); resampling other rates is not built yet.

In-context cloning (ICL) is on by default: on the test voice it kept the
voice a little closer than the embedding alone, followed the reference's
livelier pitch, and left shorter pauses at the start and between sentences
(the Korean sentence below took 4.6 s against 6.3 s).

| Mika (designed in Korean), spoken by | cosine to the reference | Whisper-small transcript |
|---|---|---|
| 0.6B Base, Korean, embedding / in context | 0.989 / 0.991 | word for word |
| 0.6B Base, Japanese, embedding / in context | 0.987 / 0.990 | word for word |
| 1.7B Base, Korean, embedding / in context | 0.988 / 0.993 | word for word |
| 1.7B Base, Japanese, embedding / in context | 0.988 / 0.991 | word for word |
| control: a deep male voice designed from the same sentence | 0.867 | |

(Cosine similarity of the 0.6B speaker encoder's embeddings; the
VoiceDesign sample itself transcribes word for word but for the coined
"버튜버".) The WAVs are in `workspace/out/voice/` (gitignored).

## Talker parity

`crates/vts-voice/tests/talker_fixtures/` holds the Python that dumps the
reference (CPU, float32, `python -I`, the project's existing env) into
`workspace/out/voice/fixtures/` (gitignored), and the transcription and
spectrogram checks. The tests skip when a fixture or checkpoint is absent;
`tests/fixtures/tokenizer_ids.json` (3.6 KB) is committed.

| check | model | result |
|---|---|---|
| token IDs of 20 strings: Korean, Japanese, English, mixed, NFD Hangul, full-width, emoji, odd whitespace, the chat templates | all | identical |
| prompt embeddings: embedding (ko, streaming), description (ja, non-streaming), auto, in context (streaming and not) | 0.6B | ≤ 4.1e-7 relative |
| each layer's prefill input and the normed output | 0.6B | ≤ 5.6e-6 relative |
| first codebook-0 logits | 0.6B | ≤ 2.4e-6 relative |
| code predictor's 15 head logits, frame 0, teacher-forced | 0.6B | ≤ 3.7e-6 relative |
| greedy frames, 39 × 16 tokens, five prompts | 0.6B | all 3120 tokens identical |
| log-mel / speaker embedding of a 3 s test signal | 0.6B | 2.0e-6 / 2.3e-7 relative |
| description prompt (ko), every fourth layer, logits, heads, 23 greedy frames | 1.7B VoiceDesign | ≤ 2.3e-6; all frames identical |

Relative error is `max |rust − python| / max |python|`. These hold with the
compact bf16 weights (the same values; only the summation order differs).

## Not built yet

- Resampling reference clips from other rates than 24 kHz.
- The `cuda` path is untested (no toolkit yet); Metal likewise.
- Downloading checkpoints (hf-hub, behind a feature).
- The CustomVoice checkpoints' built-in speakers (`spk_id`) are parsed but
  not offered.

## Codec

Status: decoder and encoder are ported and match the reference. Code:
`crates/vts-voice/src/codec/`.

The codec is the Qwen3-TTS 12 Hz speech tokenizer
(`qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py`,
Apache-2.0). The talker writes **16 codes per frame at 12.5 frames per
second**; the decoder turns each frame into **1920 samples at 24 kHz**, and
the encoder turns 24 kHz audio back into codes (for in-context cloning).
Every 12 Hz checkpoint (0.6B/1.7B Base, 1.7B VoiceDesign) ships the same
tokenizer in its `speech_tokenizer/` folder (`config.json` and a 680 MB
float32 `model.safetensors` holding both halves).

### Decoder

```
codes [16, T]
  ─► split RVQ dequantise: codebook 0 (semantic) and codebooks 1..15 (acoustic),
     rows summed per group, each group's 1x1 projection 256 → 512, groups added
  ─► causal conv k3, 512 → 1024
  ─► transformer: 1024 → 512, 8 pre-RMSNorm layers (16 heads × 64, RoPE θ 1e4,
     sliding-window causal attention: a frame sees itself and the 71 before it,
     SwiGLU MLP 1024, layer scales), RMSNorm, 512 → 1024
  ─► 2 × (causal transposed conv ×2, ConvNeXt block)             12.5 → 50 Hz
  ─► causal conv k7, 1024 → 1536
  ─► 4 decoder blocks (×8, ×5, ×4, ×3; channels halve 1536 → 96):
     SnakeBeta, causal transposed conv (kernel 2r, stride r),
     3 residual units (SnakeBeta, conv k7 dilation 1/3/9, SnakeBeta, conv k1)
  ─► SnakeBeta, causal conv k7, 96 → 1, clamp to [-1, 1]      waveform [T × 1920]
```

Codebook rows are `embedding_sum / max(cluster_usage, 1e-5)`, computed once
at load. The reference hard-codes one semantic codebook; so do we.

**Causality is the design.** Every layer is causal: convolutions pad only on
the left, a transposed convolution's output is cut to `stride` samples per
input step (the reference trims `kernel - stride` on the right), attention is
causal within its window, and SnakeBeta, layer norm and the MLPs act per
step. So each layer keeps, between calls, exactly the input it still needs:

| layer | state carried |
|---|---|
| causal conv (kernel k, dilation d) | last `(k - 1)·d` input steps |
| causal transposed conv (kernel K, stride s) | last `ceil(K/s) - 1` input steps (1 here) |
| transformer | keys/values of the last 71 frames per layer, and the frame count (RoPE position) |

Zeros stand in for the state before the first call, which is exactly the
reference's left zero padding. Feeding frames one at a time, or in any
pieces, therefore gives the same samples as one pass over the whole
sequence. `DecoderState` holds all of it; `CodecDecoder::stream()` wraps it
for the talker: push frames as they are generated, get `frames × 1920`
samples back at once. RoPE angles are formed in f64 so an hours-long stream
keeps its precision (the reference forms them in f32 but restarts at 0).

**Whole sequences** (`CodecDecoder::decode`) follow the reference's
`chunked_decode` exactly: chunks of 300 frames (24 s), each decoded from a
fresh state after re-decoding up to 25 frames of left context whose audio is
dropped. That restart is an approximation of one causal pass (the
transformer alone could see 8 × 71 frames back), kept for parity; it only
changes utterances longer than 24 s, and only near the chunk seams.
`DecodeOptions { restart: None, .. }` gives the exact one-pass decode that
streaming gives. Inside either, frames go through the network
`step_frames` at a time (default 4, 0.32 s): this changes only memory and
speed, not the samples, and on CPU small passes keep the 24 kHz layers'
working set in cache.

**CPU speed.** A second of audio costs about 60 GFLOP, almost all in the
last three decoder blocks. Two things matter on CPU:

- A dense convolution is one matrix product: the kernel's taps laid side by
  side (`[out, k·in]`, tap-major) times the input's `k` shifted copies
  stacked along channels. candle's `conv1d` (im2col into time-major rows,
  then a transposing copy) was 2-10× slower at these shapes. A 1×1
  convolution is a plain matrix product.
- SnakeBeta (`x + sin²(x·eᵅ) / (eᵝ + 1e-9)`) runs as one fused, parallel
  CPU kernel (a candle `CustomOp1` on candle's rayon pool) instead of five
  elementwise passes; other devices use the composed operations.

Depthwise convolutions (ConvNeXt) are a sum of per-tap products, since
candle runs a grouped convolution one group at a time.

Weights load from `model.safetensors` by reading its header and then only
the `decoder.*` tensors (450 MB), with plain file reads (memory-mapping
would need `unsafe`). Without a filesystem (the browser),
`CodecDecoder::from_var_builder` takes any candle `VarBuilder`, e.g.
`VarBuilder::from_buffered_safetensors(bytes, ..).pp("decoder")`. The config
is read from `config.json` with the Python defaults for missing fields; only
`silu` MLPs and even head widths are accepted.

Besides the parity tests below, a unit test runs a tiny decoder with
pseudo-random weights (any name, any shape) to check, without the
checkpoint, that pass size and streaming do not change the samples and that
the restarts cut exactly where the reference's do.

### Codes and audio I/O

`Codes` is frame-major (`frames × 16`, the reference's `audio_codes`
layout), checked against the codebook size before decoding; it reads and
writes `.npy` (C order: candle refuses Fortran order, so fixtures are saved
with `np.ascontiguousarray`). `Wav` reads 8/16/24/32-bit PCM, 32/64-bit
float and the extensible header, and writes 16-bit PCM or 32-bit float, from
and to bytes, so the browser build needs no filesystem.

### Parity and speed

`crates/vts-voice/tests/codec_parity.rs` compares against the reference run
in Python (float32, CPU). The fixtures are made by
`crates/vts-voice/tests/codec_fixtures/*.py` into `workspace/out/voice/codec/`
(gitignored); the tests skip when the fixtures or the weights are missing.

| input | frames | max abs error | SNR |
|---|---|---|---|
| real speech (ALSA speaker-test voice, 13 s), encoded by the reference | 163 | 4.6e-6 | 116 dB |
| the same three times (39 s: reference chunking restarts once) | 489 | 6.2e-6 | 116 dB |
| the same speech streamed 1, 4, and 1-8 uneven frames at a time | 163 | ≤ 5.1e-6 | ≥ 116 dB |
| Korean, VoiceDesign 1.7B (6.8 s) | 85 | 1.3e-5 | 104 dB |
| Japanese, VoiceDesign 1.7B (7.6 s) | 95 | 5.5e-6 | 113 dB |

The encoder's parity is in "Encoder" below.

`check_wavs.py` then draws reference/Rust/difference spectrograms and
transcribes the Rust WAVs with Whisper-small: the Korean and Japanese
sentences come back word for word.

Real-time factor on the development laptop's CPU (Core Ultra 7 255HX,
float32, 6 threads): 0.38-0.40 for whole sequences and 4-frame passes, about
0.5 streaming one frame at a time, whose first 80 ms of audio is ready about
70 ms after the frame arrives. Those runs shared the machine with other
builds (load about 6 on 20 cores); with it saturated (load 16-21) the same
runs took 0.8-1.0. Decoding costs about 2.5 CPU-seconds per second of audio,
so more threads help when they are free. Peak memory is about 600 MB
(the decoder's weights are 450 MB of it).

### Encoder

Voice cloning in context (the Base models' ICL mode) feeds the talker the
reference clip's codes, which the encoder makes. It is transformers'
`MimiModel` without its decoder (`Qwen3TTSTokenizerV2Encoder`; transformers'
`modeling_mimi.py`, Apache-2.0):

```
24 kHz mono
  ─► SEANet: conv k7 1 → 64; for each stride 4, 5, 6, 8: a residual block
     (ELU, conv k3 → half the channels, ELU, conv k1 back, plus the input),
     ELU, conv kernel 2s stride s doubling the channels; ELU, conv k3 1024 → 512   25 Hz
  ─► transformer: 8 layers (LayerNorm, 8 heads × 64, RoPE θ 1e4, causal,
     GELU MLP 2048, layer scales), no final norm
  ─► conv k4 stride 2, no bias, edge padding                                     12.5 Hz
  ─► split RVQ encode: codebook 0 from its own 1x1 projection 512 → 256;
     codebooks 1..15 from another, residual by residual (nearest row, subtract)
  ─► the first 16 codes per frame, ceil(samples / 1920) frames
```

Every convolution pads causally as `MimiConv1d` does: `kernel - stride`
on the left, and on the right whatever makes the length a multiple of the
stride (zeros, or the edge sample for the downsampling convolution).
Attention is causal over the whole clip: `MimiConfig` says
`sliding_window: 250`, but transformers' sdpa and eager paths, which the
reference runs, ignore it (only its flash-attention path applies it); our
parity clip is 13 s, longer than 250 frames at 25 Hz, so this is checked.
The nearest-row search computes distances as torch.cdist does for large
inputs, one product of `[-2x, |x|², 1]` and `[e, 1, |e|²]`, clamped and
square-rooted, so near-ties round alike; the acoustic quantiser stops after
the 15 codebooks the kept codes reach (the reference runs all 31 and drops
16). The encoder is not streamed: it runs once per reference clip, at a
real-time factor of about 0.15 on 6 threads.

Parity with the reference encoder: **every code equal** on the 13 s speech
clip (2608 codes) and on the Korean and Japanese VoiceDesign clips (1360 and
1520 codes). Input must be 24 kHz; resampling other rates is not built yet.
