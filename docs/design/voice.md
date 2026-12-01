# Voice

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
