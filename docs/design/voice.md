# Voice

Status: v1. The text tokenizer, the talker, the code predictor and the
speaker encoder (`crates/vts-voice/src/talker/`) and the codec decoder and
encoder (`crates/vts-voice/src/codec/`) are ported from Qwen3-TTS
(Apache-2.0, <https://github.com/QwenLM/Qwen3-TTS>) and match the reference
token for token (greedy) and sample for sample, on the CPU and on an NVIDIA
GPU. A voice is designed from a description once and then reused for any
Korean or Japanese text: on the CPU at about real time with the 0.6B model,
on a GPU four to five times faster than real time (see "GPU").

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

| checkpoint | role | talker width | memory (CPU, compact) | real-time factor (CPU) | GPU memory, RTF (bf16) |
|---|---|---|---|---|---|
| `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | voice from a description | 2048 | 4.4 GB | 1.6 | 4.6 GB, 0.26 |
| `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | speak in a stored voice | 2048 | 4.4 GB | 1.6 | 4.6 GB, 0.26 |
| `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | the same, smaller | 1024 | 2.4 GB | 1.1 | 2.6 GB, 0.19 |

Memory is the whole process with the codec loaded; the factor is generation
time over audio time (lower is faster) with the talker's weights in bf16
(see "Precision" below), measured on the development laptop (Core Ultra 7
255HX, 20 threads, with four other agents building; the GPU column on its
RTX 5070 Laptop, 8 GB, see "GPU"). The checkpoints are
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
  (through `codec::Wav`) and `check_reference` (24 kHz, every sample a
  number: what the speaker and codec encoders take).
- `VoiceProfile` (serde, below): what the project stores per character.
- `VoiceDesigner::load(dir, &LoadOptions)` (1.7B VoiceDesign + codec):
  `speak(description, text, language, &SpeakOptions)` and
  `design(name, description, sample_text, language, audio_file, &opts)`,
  which returns the profile and the sample (`Utterance { audio, generation }`).
  `speak_with_progress` and `design_with_progress` take a callback that is
  told how many frames are made (80 ms each) and stops generation when it
  returns `false` (the wizard's progress line and Stop button);
  `max_frames(text, &opts)` is the length limit in frames
  (`SpeakOptions::max_frames`, the most frames `speak` can make).
- `Speaker::load(Checkpoint::Base0_6B | Base1_7B, dir, &LoadOptions)` (a
  Base model, its speaker encoder and the codec decoder; the codec encoder,
  0.2 GB, is loaded the first time a clip is encoded, since speaking a
  prepared voice never needs it):
  `prepare(&mut profile, &clip)` adds this checkpoint's speaker embedding
  and the clip's frames; `speak(text, language, &profile) -> Audio`;
  `speak_with(..., &SpeakOptions) -> Utterance`;
  `speak_stream(..., &opts, chunk_frames, on_audio) -> Utterance` (below).
- `SpeakOptions { seed, in_context, greedy, max_seconds }`: a seed makes an
  utterance reproducible; `in_context` (default on) shows the Base model
  the reference clip too; `greedy` is for parity checks only (arg-max
  speech soon stalls into silence); `max_seconds` defaults to 3 s plus
  0.5 s per character. The limit becomes a frame count clamped as a float
  (one frame at least, the model's `max_new_tokens - 1` at most): an
  infinite or huge limit is the model's own, and one that is not a positive
  number (0, negative, NaN) one frame; before, `inf` overflowed `usize`.
- Lower level, `talker::Talker`: `load`, `prompt(&Request)`,
  `generate(&Request, &GenerateOptions) -> Generation` and
  `generate_from(&Prompt, &opts, on_frame)`, whose callback sees each frame
  as it is made (for `codec::CodecDecoder::stream`) and can stop early.
  `Generation` carries the frames, whether the model ended the utterance
  itself, and the prefill, talker and code-predictor times.
- `Error` wraps `codec::Error` and candle's.
- Devices (`device.rs`): `DeviceChoice::{Auto, Cpu, Cuda(n), Metal(n)}`
  (`parse("auto" | "cpu" | "cuda:1" | "gpu" ...)`, `device()`): `Auto` is a
  GPU when the crate is built with `cuda` or `metal`, the machine has one
  and it has room for the smallest model, else the CPU, and never fails; a
  named GPU the build or machine lacks is an error that says so.
  `LoadOptions::choose(choice)` (or `LoadOptions::on(device)`) picks the
  precision too: f32 on the CPU, bf16 on a GPU that computes in it;
  `LoadOptions::choose_for(choice, dir)` lets `Auto` weigh that
  checkpoint's size (see "Room on the card"); callers can still set
  `dtype`, which `Talker::load` accepts as f32 or bf16 only.
  `describe_device`, `gpu_backends()`, `gpu_memory`, `check_room`, and
  candle's `Device` and `DType` are re-exported or public in `device`.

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

`vts voice` (crates/vts-cli/src/voice.rs) runs the same steps from the
command line:

- `vts voice design (--description TEXT --text SAMPLE | --card CARD) -o
  NAME.voice.json [--lang ko|ja] [--seed N] [--prepare 0.6b|1.7b |
  --no-prepare]` writes the profile and its clip `NAME.wav` beside it, and
  prepares the voice for a Base model (0.6B by default) so it can speak at
  once. Both checkpoints are found before anything runs, and the profile
  is saved before preparing, so a failure there keeps the designed voice
  (`say` prepares it later). With `--card` the description is the persona card's
  `voice.instruction()` and the sample its first example line in the
  card's language (`docs/design/persona.md` 1.4).
- `vts voice say (--voice PROFILE | --description TEXT) --text T [--lang
  ko|ja|auto] -o OUT.wav [--base 0.6b|1.7b] [--seed N] [--x-vector]
  [--stream] [--max-seconds S]`: a stored voice spoken by a Base model
  (preparing it for that model first if needed, and saving that; with
  `--x-vector` only the embedding is needed, not the clip's frames), or a
  description spoken straight by VoiceDesign. `--text` must say something
  and `--max-seconds` be a positive, finite number of seconds; the WAV's
  folder is created.
- `vts voice similarity A.wav B.wav ...` (the speaker encoder alone: 0.1 GB
  and 0.3 s, where it loaded the whole Base model and both codec halves),
  `vts voice encode IN.wav OUT.npy`, `vts voice decode IN.npy OUT.wav`;
  these three run in f32 whatever `--dtype` says, and their first line says
  so.
- `--hf-cache DIR` looks for the checkpoints (and the speech tokenizer)
  in another Hugging Face cache, and only there;
  `--device auto|cpu|cuda|cuda:N|metal` (or `VTS_DEVICE`) picks where the
  models run (auto by default: a GPU with room for the model at hand,
  `LoadOptions::choose_for`; the first line of output says where they
  did); `--dtype f32|bf16` overrides the precision (f16 is refused:
  the 0.6B model never ends a sentence in it); `--f32-weights` widens the
  weights at load.
- `vts project voice DIR` designs a project's voice from its approved
  persona (`voice.json` and `voice.wav`, `docs/design/app.md` 2.5).

`crates/vts-voice/examples/voice.rs` (`design`, `speak`, `codes`,
`similarity`) and the codec examples remain for development runs. In the
dev profile `vts-voice` itself is built at `opt-level = 3`
(`Cargo.toml`), since its own products and convolutions are the inner
loops of speech: unoptimised, a sentence took minutes in the CLI and the
wizard.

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

Unknown fields are refused. `save` refuses a profile with a NaN or
infinite embedding value (`VoiceProfile::check`): JSON would hold `null`
there and the file would not load again. Embeddings are per checkpoint because the two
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
the same with a much larger dependency tree. An empty added token in
`tokenizer_config.json` is refused (it would match everywhere without
advancing). Merging rescans a piece's pairs after each merge, quadratic in
the piece's length: a sentence takes 0.02 ms, 1000 characters of
Japanese without a break (one piece) 0.19 s and 4000 such characters
2.7 s, against minutes of talker time to speak them.

`config.json` is checked when read (`ModelConfig::validate`): key/value
heads that share the attention heads evenly, an even head width, every
codec token id inside the codec vocabulary and every text token id inside
the text vocabulary, a speaker encoder whose Res2Net scale splits its
channels and whose spectrogram is the 128-band, 24 kHz one, no sliding
window and no RoPE scaling other than the default (neither is
implemented). A damaged file is an error, not a panic deep in the model.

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
                 (just tts_eos for a one-token text: "네", "!")
  non-streaming  (T(text), tts_eos) + C(codec_pad × (n+1)), tts_pad + C(codec_bos);
                 trailing = tts_pad
  in context     text' = (T(ref_text ++ text), tts_eos), codec' = (C(codec_bos), frames(ref));
                 streaming: text'[..|codec'|] + codec', trailing = the rest of text'
                 (or text' padded with tts_pad when shorter, or as is when as
                 long, trailing = tts_pad);
                 non-streaming: text' + C(codec_pad × |text'|), codec' + tts_pad
```

`frames(f)` is a frame's input: the sum of its 16 token embeddings
(codebook 0 through the talker's table, codebooks 1–15 through the code
predictor's), formed as the reference's one `cat(...).sum(1)` reduction:
accumulated in f32 and rounded once to the working precision (a running
sum in bf16 rounded 15 times: on a voice's 83 frames the review measured
5 times the largest relative error of one rounding; the
`frame_inputs_round_once_in_bf16` test now finds them equal). Every code of a reference clip's frames must be in its
codebook (they come from a profile file, and a GPU would index past the
table unchecked). VoiceDesign speaks non-streaming and Base streaming, the
reference's defaults.

No zero-length tensor is built: the reference's empty `text[4:-5]` of a
one-token text and its zero `tts_pad` padding of an in-context text exactly
as long as the clip are left out, since some GPU kernels refuse empty
inputs (the one-token case failed with `CUDA_ERROR_INVALID_VALUE`, and on
the CPU with a reshape error). The text, the description and the
reference transcript are taken without any control token they spell out
(`TextTokenizer::strip_added_tokens`: `<|im_end|>`, `<tts_text_eod>`, ...):
text from a language model can hold them, and the reference would read
them as control tokens in the middle of its prompt.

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

The prompt and the frames share the positions the model was trained for
(`max_position_embeddings`, 32 768): a longer prompt is refused (split the
text; the companion's TTS chunker already does, `docs/design/persona.md`),
and generation stops where the positions run out. Attention keeps each
layer's keys and values in buffers with room to grow (doubling up to 1024
positions, then 1024 at a time) and writes each step in place; the cos and
sin of RoPE are a table on the device, grown the same way. Concatenating
the history at every step had copied all of it each time: on the GPU in
bf16 a 114 s utterance (1430 frames) took 21 ms per frame against 18 ms
for a 13 s one; now a 101 s one takes 17 ms per frame against 16 ms. The attention softmax runs in f32
and its weights are rounded once, as the reference's
`softmax(..., dtype=torch.float32)` does (candle's bf16 softmax rounds each
exponential, and on the CPU sums in bf16).

Sampling follows `generation_config.json` (both stages: temperature 0.9,
top-k 50, top-p 1; the talker also the repetition penalty), in
transformers' order: penalty, end-token ban, suppression, temperature,
top-k, top-p, then a draw from the softmax. A key set to `null` takes the
reference's default; a temperature or penalty that is not a positive
number, or `top_p` outside (0, 1], is refused when the file is read and
when generation starts (`GenerateOptions::validate`; transformers' warpers
raise too), and `sampling::choose` itself treats such a temperature as
arg-max rather than divide the suppressed tokens' −∞ into +∞. The random source is our own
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
rows) widen each matrix on all threads and use candle's matmul. On a GPU
in f32 the compact matrices are widened for each product and multiplied by
cuBLAS: the reference's arithmetic in 3.4 GB for the 1.7B talker, which in
plain f32 (7 GB) does not fit an 8 GB card. Other precisions, or
`compact_weights: false`, use plain candle products in `dtype`. The speaker
encoder always runs in f32 (it is small and runs once per clip), so a
voice's embedding does not depend on the talker's precision.
The safetensors are read tensor by tensor with plain file reads
(`talker::weights`), so loading peaks at the final size (memory-mapping
would need `unsafe`, which the workspace forbids). Before a tensor's bytes
are allocated or read, its offsets must be in order and inside the file
and hold exactly its shape's bytes (checked arithmetic, shared with the
codec's reader, `codec::tensor_bytes`): a damaged file is an error, never a
panic or an allocation the size of its claim.

Per frame the code predictor's 15 sequential steps cost about twice the
talker's one (0.6B: 60 ms against 25 ms on the laptop under load), both near
the memory bandwidth. The reference in Python (float32, CPU, 8 threads) runs
at a real-time factor of about 2.1 (0.6B) and 6.5 (1.7B).

### GPU

`--features cuda` (on `vts-voice`, and passed through by `vts-cli` and
`vts-studio`) builds candle's CUDA kernels; `metal` does the same for Apple
GPUs (untested). Both are off by default, so a build without the CUDA
toolkit keeps working. At run time `DeviceChoice::Auto` takes the GPU when
the build has one, the machine too, and it has room (see "Room on the
card" below), else the CPU; `vts voice --device cpu` (or `VTS_DEVICE=cpu`)
and the wizard's "Runs on" choice force one. The wizard asks which GPU
Auto would take once, on a thread of its own (`wizard/voice.rs`: starting
a GPU runtime takes a moment the window must not wait for), and says
"looking for a GPU…" until it knows; "Reused by" and "Runs on" are fixed
while a job runs, "Design the voice" waits for a voice description, and
the clip's line says when no Base model is prepared yet. Its audio
output (`wizard/audio.rs`) is opened again on the next play after the
stream reports an error (a device unplugged, the sound server restarted),
instead of feeding a dead output whose clips never end.

Setup on the development laptop (Ubuntu 26.04, RTX 5070 Laptop, Blackwell
`sm_120`): NVIDIA driver R615 or newer (615.71.09; `nvidia-smi` shows the
newest CUDA it supports, 13.4) and the CUDA 13.4 toolkit (nvcc, cuBLAS,
cuRAND headers and libraries; NVIDIA's `cuda-toolkit-13-4` package, the
toolkit only, since the driver is installed separately). Blackwell needs
CUDA 12.8 or newer, and the toolkit must not be newer than the driver
supports. The toolkit is not on `PATH` by default:

```sh
export PATH=/usr/local/cuda-13.4/bin:$PATH   # nvcc; the libraries are in ldconfig
export CUDA_COMPUTE_CAP=120                  # build the kernels for this GPU only (faster)
nvcc --version                                # release 13.4
cargo build --release -p vts-cli --features cuda
vts voice say --voice mika.voice.json --text "안녕하세요" -o hi.wav   # "running on the CUDA GPU 0 in BF16"
```

The first build compiles candle's kernels with nvcc (about 2 minutes on 6
jobs; nvcc 13.4 works with GCC 15). cudarc 0.19.10 takes the CUDA version
from the build system.

**Precision.** On a GPU the talker runs in the checkpoint's own bf16 by
default: four to five times faster than f32 there, and as intelligible.
f32 stays available (`--dtype f32`) and is the reference's arithmetic, now
with the weights widened per product (above), which is slower on a GPU
than wide f32 weights but fits the 1.7B models; the 0.6B model also fits
wide (`--f32-weights`, 4.5 GB). f16 overflows: the 0.6B Base model said
"아, 진짜?" and ran on to the 25 s limit, so `Talker::load` refuses it (and
any precision but f32 and bf16, `device::check_dtype`), and so does the
CLI's `--dtype`. bf16 is the default only on a GPU that computes in it
(`device::bf16_works`): CUDA from compute capability 8.0 (Ampere; candle's
bf16 kernels need it), elsewhere a few bf16 operations are tried; other
GPUs default to f32 with compact weights. The codec runs in f32 on any
device.

**Room on the card.** `DeviceChoice::Auto` takes the GPU only with at
least 2.6 GB of it free (`device::AUTO_MIN_FREE`, what the 0.6B model needs
with the codec), and `DeviceChoice::device_for(bytes)` /
`LoadOptions::choose_for(choice, dir)` only with room for that checkpoint
(`device::load_bytes`: its weights as held, plus 0.7 GB for the codec and
working memory; 2.5 GB for the 0.6B Base model, 4.5 GB for the 1.7B
ones). Otherwise Auto is the CPU. `VoiceDesigner::load` and
`Speaker::load` check a GPU before loading (`device::check_room`): too
little free is an error that says how much is free and needed and to use
`--device cpu`, and a CUDA out-of-memory error while loading says the
same (`device::explain_out_of_memory`). Free memory is known for CUDA
(`device::gpu_memory`), not yet for Metal.

Real-time factor (generation time over audio time; one Korean sentence,
seed 1, the Base models in context with a 9.6 s clip; `vts voice say`,
the machine otherwise idle):

| model | CPU f32 | GPU f32 (compact) | GPU f32 (wide) | GPU bf16 | GPU memory (bf16) |
|---|---|---|---|---|---|
| 1.7B VoiceDesign | 1.68 | 1.22 | does not fit | 0.26 | 4.6 GB |
| 1.7B Base | 1.83 | 1.20 | does not fit | 0.26 | 4.6 GB |
| 0.6B Base | 1.18 | 0.70 | 0.30 | 0.19 | 2.6 GB |
| codec decoder (whole sentence; 1 frame at a time) | 0.36; 0.55 | 0.028; 0.056 | | | 0.5 GB |
| codec encoder (13 s clip) | 0.11 | 0.009 | | | |

GPU memory is the card's peak use during the call (`nvidia-smi`), the codec
included (the Base models' figures since the codec encoder loads only to
prepare a voice: 0.15 GB less). Loading takes 1 to 2 s (0.6B) and 3 to 4 s (1.7B) from the page
cache on either device. Streaming on the GPU in bf16 gives the first audio
0.07 s after the call with a primed voice (0.25 s in f32, 0.9 s on the
CPU); the first call in a voice also primes the codec with the reference
clip (about 0.5 s for a 9 s clip, against 4 to 5.5 s on the CPU).

**Parity on the GPU** (`VTS_TEST_DEVICE=cuda cargo test --release -p
vts-voice --features cuda`, see `tests/common/mod.rs`; on any device the
tests take turns, so one model is in memory or on the card at a time). In f32 every parity check
above and in "Codec" holds with the same thresholds, and the errors are
the CPU's or smaller:

| check | GPU f32 | GPU bf16 |
|---|---|---|
| prompt embeddings | ≤ 1.6e-7 | 1.6e-3 to 5.3e-3 |
| prefill hidden states (0.6B) | ≤ 1.4e-6 | ≤ 2.4e-2 |
| first logits (0.6B; 1.7B) | ≤ 8.2e-7; 5.0e-7 | ≤ 1.6e-2; 6.8e-3 |
| code predictor heads (0.6B; 1.7B) | 2.6e-6; 2.5e-6 | 7.0e-2; 3.5e-2 |
| greedy frames, 0.6B (5 prompts × 39) and 1.7B (23) | all identical | 0 to 39 of 39 identical |
| frame inputs (83 frames) against one rounding of the f32 sum | | equal |
| speaker embedding; log-mel | 7.7e-8; 2.0e-6 | the same (f32) |
| codec decoder SNR; encoder codes | 105-118 dB; 5488/5488 | (f32) |

In f32 a sampled utterance comes out as on the CPU: with the same seed the
0.6B and 1.7B Base sentences above were the same frames (the WAVs differ
by at most one PCM step), and the VoiceDesign one the same for its first
92 of 105 frames, where a near tie went the other way. In bf16 greedy
decoding leaves the reference's path within a few frames, as any reduced
precision does once two logits are close; the speech is as good, which the
end-to-end check below measures: on the same Korean sentence, VoiceDesign
and both Base models had the same CER in bf16 on the GPU, f32 on the GPU
and f32 on the CPU (0.065 each, whisper-small), and the GPU bf16
end-to-end set scored like the CPU set.

### Streaming

A companion should start talking before the sentence is done.
`Speaker::speak_stream` decodes every `chunk_frames` frames (4 = 0.32 s
is a good size) as soon as the talker has made them, through the codec's
causal state (`codec::DecoderState`, see "Codec"), and hands the samples to
a callback that can stop generation. The pieces join into exactly the
samples a one-pass causal decode of the reference frames and the new ones
gives (`DecodeOptions { restart: None, .. }`). `speak_with` decodes as the
reference does, restarting every 300 frames (see "Codec"), so the two
agree (checked: within 1e-4 with the same seed, 1.4e-6 measured) while the
clip's frames and the new ones come to at most 300 (24 s), and differ near
and after that seam otherwise: with an 83-frame clip, a 252-frame line
differed by up to 4257 PCM steps after frame 300 (the reviewer's
measurement). Both are causal decodes of the same frames; the stream's has
no seam. For in-context cloning the codec state
must first have decoded the reference clip's frames; `Speaker` keeps that
primed state for the last voice it used, so only the first utterance in a
voice pays for it. The clip is decoded outside the cache's lock, so a
stream in another voice need not wait for it. With the 0.6B model under load, the first audio arrives
about 0.6 s (embedding only) to 0.9 s (in context, primed) after the call;
priming a 6.6 s clip costs about 3 s once. Priming runs 4 frames per pass
like the rest of the stream: decoded in one pass, the 83 frames of a 6.6 s
clip raised the CPU peak from 2.58 GB (`say`) to 3.30 GB (`say --stream`);
in passes, both peak at 2.43 GB, with the same samples (at most one PCM
step apart), and the first audio came after 3.9-4.0 s instead of 5.6 s on
the loaded laptop.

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
designed clips are); resampling other rates is not built yet. A clip needs
at least 512 samples (two spectrogram frames; torch's reflect padding
needs more than its 384-sample pad, which this also ensures), every sample
a number, and gives an embedding of numbers or an error: a NaN embedding
would be saved as JSON `null` and leave the profile unreadable.
`SpeakerEncoder::load_checkpoint(dir, device)` loads the encoder alone
(about 0.1 GB of the checkpoint), for comparing voices.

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

### End to end through `vts` (integration run)

On the CPU (f32). A persona card drafted from the silver-haired girl by Qwen3-VL-2B (`vts
persona draft`, `docs/design/persona.md` 5.1) gave the description
"female, 20, slightly higher than normal, soft and warm, slow and calm,
gentle and kind, a soft and soothing voice ...". `vts voice design --card`
designed the voice (seed 1) from its first Korean example line; then one
Korean and one Japanese sentence were said by VoiceDesign straight from the
description and by both Base models in the stored voice (in context):

- 안녕하세요, 여러분. 오늘 밤도 등불을 켜고 여러분과 함께 이야기하고 싶어요.
- こんばんは、皆さん。今夜もランタンを灯して、一緒にゆっくりお話ししましょうね。

| clip | seconds (RTF) | peak memory | cosine to the clip | CER whisper-small | CER kotoba-whisper-v2.0 |
|---|---|---|---|---|---|
| design sample, ko (the voice) | 9.0 (1.74) | 4.5 GB | — | 0.000 | |
| VoiceDesign, ko | 8.4 (1.72) | 4.5 GB | 0.979 | 0.065 | |
| VoiceDesign, ja | 8.6 (1.68) | 4.5 GB | 0.980 | 0.114 (kana 0.024) | 0.114 (kana 0.024) |
| 0.6B Base, ko | 7.6 (1.19) | 2.6 GB | 0.991 | 0.065 | |
| 0.6B Base, ja (streamed) | 7.9 (1.17) | 3.6 GB* | 0.993 | 0.086 (kana 0.049) | 0.086 (kana 0.049) |
| 1.7B Base, ko | 7.4 (1.91) | 4.7 GB | 0.984 | 0.097 | |
| 1.7B Base, ja | 7.2 (1.78) | 4.7 GB | 0.994 | 0.086 (kana 0.024) | 0.143 (kana 0.024) |

CER is the character error rate of the transcript against the text, with
punctuation and spaces removed (NFKC); "kana" compares pyopenjtalk's kana
readings, so 皆さん and みなさん agree. Every Korean error is 등불을 written
등부를 (which is how it sounds: the ㄹ carries over, so this one is Whisper's
spelling more than a mistake) or 등구를, and once 밤도 as 반도; every
Japanese kana error is 灯して
(ともして), read as とごして, はずして or とおして: a rare kanji reading the
talker gets wrong, not noise. The streamed Japanese take's first audio came
5.5 s after the call, most of it priming the 9 s clip once. Memory is the
whole `vts` process (`/usr/bin/time`). *Priming then decoded the whole clip
in one pass; it now runs 4 frames per pass, and a streamed take peaks
where a whole one does (2.4 GB, see "Streaming"). Similarity is the 0.6B speaker
encoder's cosine to the voice's clip; the control voice above scored 0.867.

On the GPU (the default bf16, `--features cuda`), the same card, seed and
sentences: `vts voice design --card` designed a new voice there (its clip
differs from the CPU's, since bf16 samples other tokens), and the same
six clips were said in it:

| clip | seconds (RTF) | cosine to the clip | CER whisper-small | CER kotoba-whisper-v2.0 |
|---|---|---|---|---|
| design sample, ko (the voice) | 9.6 (0.26) | — | 0.000 | |
| VoiceDesign, ko | 6.7 (0.29) | 0.981 | 0.065 | |
| VoiceDesign, ja | 9.4 (0.25) | 0.976 | 0.114 (kana 0.024) | 0.057 (kana 0.024) |
| 0.6B Base, ko | 7.9 (0.22) | 0.979 | 0.097 | |
| 0.6B Base, ja (streamed: first audio after 0.48 s) | 8.6 (0.18) | 0.994 | 0.114 (kana 0.049) | 0.114 (kana 0.049) |
| 1.7B Base, ko | 8.3 (0.26) | 0.979 | 0.097 | |
| 1.7B Base, ja | 8.0 (0.26) | 0.990 | 0.086 (kana 0.049) | 0.114 (kana 0.049) |

The errors are the same two words as on the CPU (등불을 as 등부를 or
듬뿌를, 밤도 as 반도; 灯して read as とこして, おとして, とじて, どうして).
Each call took 3 to 7 s from start to exit, loading included, against 17
to 26 s on the CPU.

A whole project through `vts project` on the GPU (`docs/design/app.md`
2.6): the silver-haired picture, its layers and rig, a card drafted live by
Qwen3-VL-2B and refined twice, then `vts project voice` designed the voice
from the card's first line ("안녕하세요, 오늘은 잘 지내셨어요?", 3.9 s, in
1.1 s after 3.5 s loading; 6.2 s for the whole command) and prepared it for
the 0.6B Base model. Two new lines said in it, a Korean and a Japanese one,
scored CER 0.067 (등불을 as 등부를 again) and 0.000 with both recognisers;
the clip itself 0.000. The WAVs are in `workspace/out/integrate/voice/` (CPU) and
`workspace/out/integrate/gpu/e2e/` (GPU); `tests/talker_fixtures/cer.py`
computes the CER from a manifest of WAVs and texts.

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
- The Metal path is untested (no Mac at hand): its bf16 check is a probe
  of a few operations and its free memory is unknown, so `Auto` takes an
  Apple GPU without weighing its room. CUDA is tested on one Blackwell
  laptop GPU only; the bf16 fallback for compute capability below 8.0 has
  not met such a card.
- Choosing a smaller precision or model by free memory: without room
  `Auto` takes the CPU, and a named GPU is a clear error, but nothing tries
  compact f32 or the 0.6B model on the GPU instead.
- The wizard keeps its Base model loaded between takes (2.6 GB of the GPU
  for the 0.6B model in bf16, 4.6 GB for the 1.7B), next to whatever else
  (the persona step's local language model) wants the card, and loads
  with `LoadOptions::choose`, which weighs the smallest model's room rather
  than the chosen one's (`choose_for`): the app's side
  (`crates/vts-studio/src/wizard/work.rs`, `docs/design/app.md`).
- Loading the codec decoder holds its raw `decoder.*` tensors (0.45 GB)
  beside the layers built from them until the build ends, a short peak
  that far above the decoder's steady size.
- A merge queue for the BPE (a heap of pairs, as `tokenizers` does), for
  very long unbroken pieces; quadratic now, see "Text tokenizer".
- Splitting long text: the talker refuses a prompt past its trained
  positions; splitting an LLM's reply into sentences is the companion's
  TTS chunker's job (`docs/design/persona.md`).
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
samples back at once. However many frames one `decode_step` (or
`Stream::push`) gets, they go through the network `codec::STEP_FRAMES` (4)
at a time, so memory does not grow with them; `CodecDecoder::prime` runs
context frames (a reference clip) through a state the same way without
keeping their audio. RoPE angles are formed in f64 so an hours-long stream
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
working set in cache. Memory grows with a pass's length: the late decoder
blocks hold tap-stacked tensors of `7 × channels × samples`, so a 6.6 s
clip in one pass took 0.7 GB more on the CPU (and the reviewer measured
0.9 GB more on the GPU) than in passes of 4.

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
`silu` MLPs and even head widths are accepted, and as many decoder blocks as
`decoder_dim` can halve (the check cannot overflow its shift). The encoder
needs a downsampling layer (`frame_rate` below the SEANet rate): Mimi
has none when the two are equal, and the port always builds one. Its
stride is 2 whatever the ratio, as in transformers' `MimiModel`.

Besides the parity tests below, a unit test runs a tiny decoder with
pseudo-random weights (any name, any shape) to check, without the
checkpoint, that pass size and streaming do not change the samples and that
the restarts cut exactly where the reference's do.

### Codes and audio I/O

`Codes` is frame-major (`frames × 16`, the reference's `audio_codes`
layout), checked against the codebook size before decoding; it reads and
writes `.npy` (C order: candle refuses Fortran order, so fixtures are saved
with `np.ascontiguousarray`), and refuses a floating-point array rather
than cut it to integers. `CodecDecoder::forward`, which takes a raw tensor,
checks it too (integers, each in `0..codebook_size`): on a GPU nothing else
would stop a bad code from indexing past its table. `Wav` reads
8/16/24/32-bit PCM, 32/64-bit float and the extensible header (refusing 0
channels or 0 Hz), and writes 16-bit PCM or 32-bit float, from and to
bytes, so the browser build needs no filesystem.

`codec::find_speech_tokenizer` looks at `$VTS_SPEECH_TOKENIZER`, then the
hub cache as `talker::hub` resolves it (`$HF_HUB_CACHE`, `$HF_HOME/hub`,
`$XDG_CACHE_HOME/huggingface/hub`, `~/.cache/huggingface/hub`, empty
variables ignored), in each 12 Hz snapshot `refs/main` names first;
`find_speech_tokenizer_in(cache)` looks in one given cache.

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
