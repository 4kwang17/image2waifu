# Speech recognition

Status: v1. `crates/vts-stt` hears Korean and Japanese: Whisper runs on our
own candle code (the log-mel front end, the encoder and decoder, and
transformers' decoding rules), and matches transformers token for token on
the voice clips. Around it an energy voice activity detector cuts the
microphone (or a file) into turns, and a listener transcribes them and
sends events over a channel, muted while the character speaks. On the CPU
whisper-small has the text 2 to 3.5 s after the end of a turn is detected
(which takes 600 ms of quiet).

```
mic (cpal) / WAV ─► resample ─► VAD + turns ─► utterance ─► log-mel ─► encoder ─► decoder ─► text
 any rate           16 kHz      20 ms frames    ≤ 28 s        n_mels × 3000   30 s window   greedy,
                                │ pre-roll 300 ms, end of turn 600 ms,        (1500 frames) fallback,
                                │ gated while the character speaks                          checks
                                ▼
                      Event channel: SpeechStarted, SpeechEnded, Utterance { text, language,
                      start, end, confidence }, Discarded, Error, Finished
```

| checkpoint | weights | CER ko | CER ja (kana) | CPU: encoder per utterance, RTF | memory (CPU, f32) |
|---|---|---|---|---|---|
| `openai/whisper-small` (MIT) | 244M, 80 filters, 12+12 layers | 0.063 | 0.100 (0.037) | 2.5 s, 0.39 | 1.3 GB |
| `openai/whisper-large-v3-turbo` (MIT) | 809M, 128 filters, 32+4 layers | **0.005** | 0.110 (0.037) | 8.5 to 13 s, 1.1 to 1.6 | 3.7 GB |
| `kotoba-tech/kotoba-whisper-v2.0` (Apache-2.0) | 756M, 128 filters, 32+2 layers, Japanese | — | 0.105 (0.037) | 8.3 s, 1.0 | 3.5 GB |

CER is over the voice stage's 24 valid clips (18 Korean, 6 Japanese,
"Accuracy" below); the real-time factor is computing time over audio time
on the development laptop's CPU (Core Ultra 7 255HX, 20 threads) while two
other agents compiled (load average 9 to 12), so an idle machine is faster.
On the GPU (RTX 5070 Laptop, f16) both run in well under half a second
per utterance with the same tokens as on the CPU ("Devices and
precision").

**Defaults** (`ModelId::preference`): on the CPU, whisper-small for both
languages: the large encoders cost 8 to 13 s per utterance whatever its
length, too slow to answer in, and on these clips small's Japanese is as
good as kotoba's and turbo's (the same kana CER). On a GPU,
large-v3-turbo for Korean (CER 0.005 against small's 0.063: it gets
등불을 right, which small hears as 등부를 or 등구를) and for detecting the
language, and kotoba-whisper-v2.0 for Japanese (trained on Japanese, and
two decoder layers make it the fastest decoder of the three; on these clips
its CER equals the others').

## Public API

`crates/vts-stt/src/lib.rs`:

- `Transcriber::load(dir, &LoadOptions { device, dtype })` or
  `Transcriber::load_id(ModelId::Small, ..)`; `transcribe(&samples_16k,
  &TranscribeOptions) -> Transcript` for one utterance of at most 30 s.
  `Transcript { text, language, language_probability, tokens, avg_logprob,
  no_speech_prob, compression_ratio, temperature, no_speech, truncated,
  audio_secs, encode_secs, decode_secs }` with `confidence()`
  (`exp(avg_logprob)`) and `real_time_factor()`.
- `TranscribeOptions { decode: DecodeOptions, window: EncoderWindow }`;
  `TranscribeOptions::language("ja")` fixes the language, the default
  detects Korean or Japanese (`LanguageChoice::Detect(["ko", "ja"])`).
  `DecodeOptions` holds the temperatures, thresholds and token limit
  ("Decoding"); `DecodeOptions::greedy("ko")` turns the checks off.
- `ModelId` (`Small`, `LargeV3Turbo`, `KotobaV2`): `repo_id`, `locate`,
  `preference(Option<Language>, cpu)`, `default_for`; `hub::resolve(spec)`
  takes a name, a repository id or a directory.
- `audio::Audio` (`read_wav`, `write_wav`, `to_16k`), `audio::resample`,
  `audio::Resampler` (streaming), `audio::check_rate`.
- `vad::{Vad, VadConfig, Segmenter, Mode, Segment, SegmentEvent, split}`.
- `listener::{Listener, ListenerConfig, ListenerHandle, Source, Event,
  Utterance, Discard, NotStarted}`; `Listener::try_start` hands the
  transcriber back when the source cannot open, so the live runtime's ears
  (`docs/design/live.md` 6.3) can try another source without loading the
  model again.
- `mic::{open, input_devices, StreamError}` (the default `mic` feature).
- `cer::{normalise, distance, cer}`.
- `DeviceChoice` (`cpu`, the default; `auto`; `cuda:N`; `metal`),
  `device::{default_dtype, parse_dtype, describe}`.

The listener in use:

```rust
let t = Transcriber::load_id(ModelId::Small, &LoadOptions::default())?;
let listener = Listener::start(t, Source::Microphone { device: None }, ListenerConfig::default())?;
let ear = listener.handle();
for event in listener.events() {
    match event {
        Event::Utterance(u) => { /* u.text, u.language: send to the chat */ }
        Event::SpeechStarted { .. } => { /* the user speaks: hold the reply */ }
        _ => {}
    }
}
// When the character's voice starts and stops playing:
ear.set_speaking(true); /* ... */ ear.set_speaking(false);
```

## Models

Checkpoints are found as `huggingface_hub` and the `hf-hub` crate store them
(`hub.rs`): `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else
`$XDG_CACHE_HOME/huggingface/hub`, else `~/.cache/huggingface/hub`;
`models--org--name/refs/main` names the snapshot, else the newest snapshot
that has `config.json`, `generation_config.json`, `tokenizer.json` and
`model.safetensors` (`hub::REQUIRED_FILES`). An explicit directory with
those files works too. Nothing is downloaded: a missing model is an error
that names the `hf download` command. Any Whisper checkpoint in the
transformers layout with a single `model.safetensors` loads (distil-whisper
too; sharded weights do not); the three above are the ones measured. The
configurations are checked before use: no size may be 0, and every special
token (start, end, `<|notimestamps|>` and the `<|nospeech|>` before it,
tasks, languages) must be in the vocabulary, so a malformed checkpoint is
an error, not a panic. A suppress list written as `null` is empty.

Weights are read tensor by tensor with plain file reads
(`whisper/weights.rs`; memory-mapping would need `unsafe`, which the
workspace forbids), offsets and shapes checked before anything is
allocated, f16 and bf16 widened straight from the bytes when the model
runs in f32. Loading peaks at the final size: 1.3 GB of process memory for
small, 3.5 to 3.7 GB for the large encoders.

## Front end

`mel.rs` ports transformers' `WhisperFeatureExtractor` (the torch path) and
`audio_utils.mel_filter_bank`: the utterance is zero-padded to 30 s, framed
by a 400-sample periodic Hann window every 160 samples (a centred STFT with
reflect padding, `realfft`), power spectra projected onto `n_mels` Slaney
filters (0 to 8 kHz, area-normalised, computed in f64), then
`log10(max(·, 1e-10))`, floored at the maximum minus 8, `(x + 4) / 4`, and
the last frame dropped: `[n_mels][3000]`. `n_mels` comes from the
checkpoint (80 for small, 128 for the large-v3 family). Filters are
evaluated only over their non-zero bins and frames past the audio are not
transformed (they are silence), so a short utterance costs a few
milliseconds.

| features | max \|Rust − transformers\| | mean |
|---|---|---|
| synthetic 1.5 s (tones and noise), 80 / 128 filters (committed fixture) | 2.0e-6 / 1.1e-5 | 3e-7 |
| speech (voice clips, Korean and Japanese), 80 / 128 filters, all 3000 frames | ≤ 4.1e-5 | ≤ 1.6e-7 |

The values span about −1.5 to 1.5.

## Model

`whisper/model.rs` ports transformers' `WhisperEncoder` and
`WhisperDecoder`: two convolutions (GELU, the second with stride 2) and
positions (the encoder's fixed sinusoids, the decoder's learned, both read
from the checkpoint), pre-norm transformer layers (attention without a key
bias, erf GELU, LayerNorm ε 1e-5, its weights in the working precision:
candle normalises f16 and bf16 in f32), and the output projection tied to
the token embedding. The decoder keeps its own keys and values per layer, and
each layer's cross-attention keys and values are computed once per
utterance, so a step costs one position; a temperature retry starts from
the cached prompt. Softmax runs in f32 in every precision.

One-token steps multiply a single row by every matrix and by the
vocabulary (51 865 rows). `whisper/linear.rs` does those itself on the CPU
in f32 (each weight row read once, its dot products with up to four input
rows, rows split over threads): candle's matmul packs the whole matrix
even for one row. Longer inputs and other devices use candle's matmul.
Decoding then costs about 25 ms a token for small, 16 ms for turbo and
11 ms for kotoba under the load above; the encoder is the cost that
matters.

| check (`tests/model.rs`) | small | large-v3-turbo |
|---|---|---|
| encoder output, three frames, relative to its largest value | 1.5e-7 | 9.1e-5 |
| top-5 logits after `<|startoftranscript|>` and after the prompt | same tokens, 9.1e-7 | same tokens, 7.0e-5 |

## Decoding

`whisper/decode.rs` follows transformers' Whisper generation (which follows
OpenAI's `decoding.py` and `transcribe.py`):

- The prompt is `<|startoftranscript|> <|ko|> <|transcribe|>
  <|notimestamps|>`. With the language detected, the decoder first reads
  `<|startoftranscript|>` alone and the likeliest of the allowed language
  tokens (Korean and Japanese by default; every language when the list is
  empty) is taken, its probability among them reported.
- Every step masks `generation_config.json`'s `suppress_tokens`; the first
  also masks `begin_suppress_tokens` (a leading space, an immediate end).
- Temperature 0 is arg-max. A result whose compression ratio is above 1.35
  (a repetition loop) or whose average log probability is below −1 is
  decoded again at 0.2, 0.4, ... 1.0, sampling from the 50 likeliest tokens
  (transformers' default top-k, which it keeps during fallback) with our
  own seeded SplitMix64. The compression ratio is transformers' own: the
  tokens as two little-endian bytes each over their zlib size
  (`miniz_oxide`), not OpenAI's ratio over the text (whose threshold is
  2.4). The average log probability counts `<|endoftext|>` and uses the
  masked, top-k distribution at temperature 1.
- When the probability of `<|nospeech|>` after `<|startoftranscript|>` is
  above 0.6 and the average log probability below −1, the audio has no
  speech: empty text, `no_speech: true`, no further retries. (transformers
  needs both thresholds; with `logprob_threshold: None` OpenAI's rule
  applies, the no-speech probability alone.) `Transcript::tokens` keeps the
  decoded tokens even then. An average log probability that is not a number
  (every logit masked, an overflow in half precision) counts as below any
  threshold, and `confidence()` is 0 for it, so such a result is never
  passed on as a confident utterance.
- At most 448 positions, or the checkpoint's `max_length` if smaller (448
  in all three); text is decoded from GPT-2's byte-level vocabulary
  (`tokenizer.json`), special tokens and timestamps skipped, with
  `clean_up_tokenization_spaces` as `tokenizer_config.json` sets it (true
  in all three; transformers 4.57 defaults it to false when absent, as
  this port does), and trimmed.

Two limits keep a turn of noise from costing more than the turn
(`DecodeOptions::max_new_tokens`, `decode::ends_in_loop`). Without them a
28 s clip of one syllable repeated, which sends every temperature into a
loop up to 444 tokens, took 33.4 s to decode with small on the CPU (RTF
1.26; the reviewers measured 43.5 s under more load), longer than the turn,
for a result the checks then drop as unsure; noise from a fan or a TV makes
such turns.

- **Loops**: an attempt whose tokens end in the same stretch of up to 48
  tokens repeated three times in a row, over at least 24 tokens, stops
  there and falls back at once. Greedy decoding that gets there goes on to
  the token limit and fails the compression-ratio check anyway; speech does
  not repeat itself that exactly. The same clip now decodes in 1.2 s.
- **Tokens by length**: `Transcriber::transcribe` caps each attempt at
  `16 + 20 × seconds` tokens and at most 224 (OpenAI's `sample_len` for a
  30 s window), unless `max_new_tokens` is set; the voice clips take 2.2
  to 4.7 tokens a second.

Over the 38 distinct clips the reviewers compared (the voice clips and
adversarial ones: silence, noise, 8 to 44.1 kHz, 24-bit, clipped, speech
at 29.5 s), the token sequences are what they were but one, and 36 are
transformers' (whose limit is 444 tokens), as before: the two others are
the failed f16 clip, sampled at temperature 1 with other random numbers
(the one that changed: its earlier attempts stop sooner now), and
white noise, where both find no speech.

No timestamps, no beam search, no conditioning on previous text (each turn
stands alone).

### Encoder window

Whisper's encoder always reads 30 s; a 3 s utterance costs as much as a
29 s one. `EncoderWindow::Fitted { margin_secs, min_secs }` feeds only the
utterance and some silence (whisper.cpp's `audio_ctx`). Measured with 1 s
of margin and at least 4 s: small's encoder went from 2.5 to 0.6 s, but
Korean CER rose from 0.063 to 0.113 (it dropped the first words of four
clips), and kotoba repeated whole sentences on two clips (Japanese CER 0.33
against 0.10). `Full` stays the default and `Fitted` is for experiments.

## Accuracy

The test set is the voice stage's TTS clips with known text,
`workspace/out/integrate/gpu/cer.json`: 31 entries, 25 distinct WAVs (some
were measured twice), resampled to 16 kHz by our resampler. One,
`bench/b06-cuda-f16-ko.wav`, is a failed synthesis (24.6 s of babble where
the text needs 8 s; voice.md explains why f16 fails), so it is left out of
the CER: every model invents text for it, at temperature 1. CER is the
edit distance over the reference length after NFKC with punctuation,
symbols and spaces removed (`cer.rs`, as the voice stage's `cer.py`); for
Japanese the kana CER compares pyopenjtalk's readings too, so 皆さん and
みなさん agree.

| model | Korean CER (18 clips, exact) | Japanese CER (6) | Japanese kana CER |
|---|---|---|---|
| whisper-small | 0.063 (2 exact) | 0.100 | 0.037 |
| whisper-large-v3-turbo | 0.005 (15 exact) | 0.110 | 0.037 |
| kotoba-whisper-v2.0 | — | 0.105 | 0.037 |

The Japanese errors are the clips', not the recognisers': the TTS says 灯して
as something like とごして, which every model writes as it hears it. The
clips are one speaker's synthetic speech in a quiet room, so they rank the
models on Korean but say little about real microphones; a set of real
recordings is still to come ("Not built yet").

### Parity with transformers

`tests/fixtures/dump_whisper.py transcribe` runs transformers 4.57.3
`generate()` on the same 16 kHz files with the same settings (language
fixed, no timestamps, temperatures 0 to 1, thresholds 1.35 / −1.0 / 0.6),
CPU, float32:

| model | identical token sequences |
|---|---|
| whisper-small | 24 / 25 |
| whisper-large-v3-turbo | 24 / 25 |
| kotoba-whisper-v2.0 (Japanese clips) | 6 / 6 |

The one difference is the failed clip, where both fall back to sampling at
temperature 1 and draw different text (torch's random numbers are not
ours). `tests/fixtures/transformers_tokens.json` keeps seven of the
reference sequences, which `tests/model.rs` compares token for token.
transformers (limited to 6 threads, the port uses all 20) took 1.1 to 1.4
times as long.

## Speed

Measured with `stt cer` on a Korean (9.0 s) and a Japanese (8.6 s) clip,
three runs each, CPU, f32, under the load above:

| model | encoder | decoder (ko / ja) | RTF |
|---|---|---|---|
| whisper-small | 2.5 to 2.8 s | 0.65 s / 0.97 s | 0.39 |
| whisper-large-v3-turbo | 8.5 to 13.3 s | 0.4 to 0.55 s / 0.5 to 0.7 s | 1.1 to 1.6 |
| kotoba-whisper-v2.0 | 8.2 to 8.4 s | — / 0.32 s | 1.0 |

With less load small's encoder took 1.7 s. The encoder's time does not
depend on the utterance's length (the 30 s window), so short turns have
the highest RTF; what matters for conversation is the delay after the
turn: the end-of-turn silence (600 ms) plus encoder and decoder, about 2.5
to 4.5 s with small on this CPU (2.5 to 2.9 s in the half-duplex test,
which ran with less load).

## Devices and precision

The CPU is the default (`DeviceChoice::Cpu`): a companion shares the GPU
with the chat model and the voice. `--features cuda` (and `metal`) builds
candle's GPU kernels; `DeviceChoice::Auto` takes the GPU when it has 2.5 GB
free, else the CPU. On a GPU the default precision is f16, the precision
the checkpoints are published in (turbo is stored in f16, kotoba in bf16),
with the softmax in f32.

Measured on the RTX 5070 Laptop (8 GB; the integration run, with a small
LLM holding 4.2 GB of it) over the same clips (`stt cer --device cuda`):

| model, GPU f16 | Korean CER (18, exact) | Japanese CER (6) | tokens as on the CPU in f32 | encoder (mean, max) | decoder per clip |
|---|---|---|---|---|---|
| whisper-small | 0.063 (2) | 0.100 | 19 / 20 distinct clips | 0.06 s, 0.26 s | 0.07 s |
| whisper-large-v3-turbo | 0.005 (15) | 0.110 | 20 / 20 | 0.23 s, 0.42 s | 0.04 s |

f16 loses nothing measurable here: the CERs are the CPU's to the third
decimal, and turbo's token sequences are the f32 ones on every clip. The
whole 216.6 s of clips took 7.6 s with turbo (RTF 0.035) and 4.1 s with
small (RTF 0.019), against 8.5 to 13 s per utterance for turbo's encoder on
the CPU. turbo in f32 did not fit beside that LLM (out of memory); f32 is
the CPU's precision anyway. Through the live runtime, with Whisper on the
GPU the text came 0.95 to 1.13 s after the end of speech (600 ms of it the
end-of-turn silence), against 2.55 to 2.62 s with small on the CPU
(`docs/design/live.md` 7). Memory is the limit on an 8 GB card: with a 2B
LLM (4.2 to 4.6 GB under transformers) and the voice in bf16 (2.6 GB),
whisper-small's activations ran out of memory in the middle of a turn
(that turn is `Discarded { Failed }`, and listening goes on), so beside
both the recogniser stays on the CPU.
## Audio input

- **Files**: `Audio::read_wav` (`hound`) reads 8 to 32-bit integer and
  32-bit float PCM, averages channels and refuses non-finite samples, no
  channels, and sample rates that are not audio (`check_rate`: 1 Hz to
  384 kHz; a header with a rate of 0 used to panic in the resampler);
  `write_wav` writes 32-bit float (exact samples, so the transformers
  comparison reads what the port read). `Source::Samples` is checked the
  same way.
- **Resampling**: `audio/resample.rs`, our own band-limited interpolation
  at a rational ratio (the rates over their greatest common divisor, `L`
  phases of a Kaiser-windowed sinc, β 8.6, 24 lobes each side, cutoff at
  0.92 of the lower Nyquist frequency, each phase normalised to unit DC
  gain). Output sample `n` sits at input time `n·M/L`, so input and output
  stay aligned. Streaming in any chunk sizes gives the same samples as one
  pass. A 1 kHz tone comes through from 48, 44.1, 24 and 22.05 kHz within
  0.003 of the ideal 16 kHz tone, and a 9.5 kHz tone (which would alias)
  comes out about 100 dB down. A rate that shares no factor with 16 kHz
  (44 101 Hz: `L` = 16 000) would need 16 000 phases (80 MB and seconds of
  set-up at 384 kHz); past 1024 the table holds 1024 evenly spaced phases
  and interpolates linearly between two, with the same pass and stop
  figures. Every common rate needs fewer (11.025 kHz: 640) and keeps its
  exact table.
- **Microphone**: `mic.rs` opens cpal's default input device (or the one
  whose id or name contains a given string) in its default configuration,
  averages channels and converts every integer and float sample format
  (8 to 64-bit, 24-bit packed in 32 included) to f32 in the audio callback,
  which only copies the samples, with their rate, into a channel (so the
  first callbacks, which run before `open` returns, are not lost). A
  stream error that ends capture (the device unplugged, the sound server
  gone, the stream invalidated) is `StreamError { fatal: true }`: the
  listener reports it and finishes. Others (an overrun) are reported at
  most once every 10 s, and capture goes on. cpal 0.18.2 is the version
  rodio already brought into the workspace (ALSA on Linux, which PipeWire
  serves; CoreAudio; WASAPI). Checked here for a few seconds on the
  laptop's default ALSA input (PipeWire behind it) at 48 kHz.

## Turn detection

`vad.rs`. The detector scores 20 ms frames: the RMS level in dBFS after an
80 Hz one-pole high-pass, against a noise floor that is the 10th
percentile of the last 5 s of background levels. A frame can start speech
12 dB above the floor and keeps it 7 dB above (hysteresis), and nothing
quieter than −55 dBFS is speech. Background is every frame outside speech
and the quiet frames inside it, so the floor follows a room that gets
louder or quieter without being pulled up by the speech itself. A sound
that never pauses (a fan switched on) runs into the utterance length limit;
the cut utterance's levels then count as background, the floor rises to
the fan, and what follows is quiet again.

The segmenter (continuous mode): 60 ms of starting frames in a row is an
onset (`SpeechStarted` at the first of them); the utterance keeps 300 ms of
audio from before it, so the first consonant is not cut; 600 ms of quiet
ends the turn, and the utterance keeps 200 ms of that quiet; less than
200 ms of speech (counted in whole frames) is `Discarded { TooShort }` (a
cough, a click, a door). An utterance reaching 28 s is cut (`cut: true`)
and the next one starts at once with nothing lost between them, since
Whisper hears at most 30 s; it is announced with its own `SpeechStarted`,
so every utterance and discard follows one and a listener knows the
speaker goes on. Push-to-talk mode takes what lies between press and
release, with the same pre-roll and 200 ms after the release, and discards
it when the detector heard less than 200 ms of speech in it. There speech
is judged against the floor alone once the floor rests on half a second
of background: the press says someone speaks, and a quiet microphone
(speech peaking at −50 dBFS, its loudest frame at −60, which whisper-small
transcribes perfectly) was discarded as too short by the −55 dBFS minimum.
In continuous mode the minimum stays (below it is mostly the room).

A stream that begins mid-word has no background to learn the floor from:
its first frames become the floor, and the onset waits for the speaker's
first pause (0.3 to 0.5 s into the voice clips cut to start inside a
word), past the 300 ms pre-roll. So before the first onset, within the
stream's first second, the pre-roll reaches back to the stream's start.
Not learning the levels of a possible onset at all (a reviewer's
suggestion) would fix that too, but a microphone that opens on a steady
noise above −55 dBFS (a fan, a PC) would then start a 28 s "turn" of it
at once; learned, the noise is the floor from its first frame.

Gated frames start nothing, drop speech in progress, do not move the
floor, and are dropped from the pre-roll buffer: a user who starts within
300 ms of the character's last word does not carry her voice (or its
echo) into the utterance. Samples that are not numbers are taken as
silence (one NaN used to leave the high-pass filter's state NaN, and the
detector deaf for good); the listener reports the first chunk that has
them.

| setting (`VadConfig`) | default |
|---|---|
| `start_margin_db`, `keep_margin_db`, `min_level_db` | 12, 7, −55 |
| `floor_window_secs`, `floor_percentile`, `initial_floor_db` | 5, 0.1, −70 |
| `onset_ms`, `end_silence_ms`, `min_speech_ms` | 60, 600, 200 |
| `pre_roll_ms`, `tail_ms`, `max_utterance_secs` | 300, 200, 28 |

A silence-only end of turn splits a sentence at a long pause: the TTS clips
pause 0.6 to 1.1 s at commas, and with 600 ms each phrase is its own
utterance (with 1500 ms the Korean clip is one). People pause less in
conversation, but a thinking pause will split a turn too. The listener
reports `SpeechStarted` for the next phrase at once, so the chat runtime can
hold or cancel its reply when the user goes on (AIRI pairs the silence with
an LLM's judgement of whether the sentence is complete; "Not built yet").
The detector is energy only: loud non-speech that lasts longer than 200 ms
reaches Whisper, whose no-speech checks are the second line ("Listener").
Silero VAD would be the better first line; it is not on candle yet.

## Echo

A desktop companion speaks through the speakers, and the microphone hears
it: without care the character transcribes its own voice and answers
itself. The options:

1. **Push-to-talk**: the user holds a key. Nothing is heard otherwise, so
   no echo, at the price of a hand. `Mode::PushToTalk`; a press opens the
   microphone even while the character speaks (the app should stop the
   character's voice: the user is interrupting), and the utterance it
   starts finishes, its 200 ms after the release included, whatever the
   character does then; only the mute stops it.
2. **Half-duplex** (the default for continuous listening): while the
   character speaks the microphone is ignored. The app calls
   `ListenerHandle::set_speaking(true)` when its audio starts playing and
   `false` when it ends, or `mute_for(clip length)`; 300 ms more are
   ignored after it ends (`echo_tail_ms`: the output's latency and the
   room's reverberation). Gated frames start nothing, drop speech in
   progress (`Discarded { Muted }`), do not move the noise floor and do not
   become pre-roll. The cost: the user cannot interrupt by voice.
3. **Echo cancellation** (later): subtract the known playback signal from
   the microphone (an adaptive filter such as WebRTC's AEC3, or the
   platform's: PipeWire's echo-cancel module, the browser's
   `echoCancellation`), then listen during playback for barge-in. AIRI
   accepts speech while the character speaks only when the input has echo
   cancellation (`stage-ui/src/stores/voice.ts`); so would we.

`set_muted` is the user's own switch and always wins.

## Listener

`listener.rs`, three threads so a slow transcription never holds up the
microphone:

```
source thread ──chunks──► turns thread ──Segment──► transcriber thread
mic (cpal) or file        resample to 16 kHz,       Whisper, then the checks
(real time or fast)       gate, VAD + segmenter     below
        └──────────── Event channel (std mpsc), in order per thread ─────────┘
```

`Listener::start(transcriber, source, config)` moves the transcriber into
its thread; `stop()` (or `wait()` for a file) finishes what was said,
joins the threads and gives the transcriber back. Stopping runs
downstream: the source thread ends (the microphone stream, and the senders
in its callbacks, go with it), the turns thread finishes the utterance in
progress once its channel closes, the transcriber answers what it was
given, and `Finished` is the last event; `Started` is sent before any
thread runs, so it is the first. A microphone that is lost mid-stream
ends the listener the same way, after an `Error`. `Source::Microphone`,
`Source::File { path, realtime }` and `Source::Samples { audio, realtime }`
(a file or samples at the pace of real time, as a microphone delivers
them, or as fast as possible). Events: `Started`, `SpeechStarted { at }`
(tentative), `SpeechEnded { start, end }` (the turn is over and is being
transcribed: show "thinking"), `Utterance { text, language, start, end,
confidence, avg_logprob, no_speech_prob, speech_secs, transcribe_secs,
cut, ended_at }`, `Discarded { start, end, reason }`, `Error`, `Finished`.
Times are seconds of audio since the start; `ended_at` places the end of
speech on the wall clock (the live runtime counts its latencies from it,
`docs/design/live.md` 6.3). `ListenerHandle` (cloneable, any thread):
`set_muted`, `set_speaking`, `mute_for`, `set_pressed`, `set_mode`,
`level_db` (a meter), `position_secs`, `gated`, `stop`.

The channels between the threads are unbounded: when transcription runs
slower than real time (a large model on the CPU, RTF 1.1 to 1.6) turns
queue up and none is shed ("Not built yet").

`ListenerConfig::judge` decides what a transcript is; a turn becomes
`Discarded` when:

- **NoSpeech**: Whisper's own check, empty text, or `<|nospeech|>` above
  0.6 with confidence below 0.5. The last is stricter than transformers'
  rule, which needs an average log probability below −1: over 3 s of
  silence whisper-small writes "MBC 뉴스 김지경입니다." with an average log
  probability of −1.00, just above the threshold, and a no-speech
  probability of 0.94.
- **Phrase**: the whole text is one of `DEFAULT_DROP_PHRASES`, the endings
  of videos Whisper learned from (시청해주셔서 감사합니다,
  ご視聴ありがとうございました, ...), compared after normalising. A user who
  says exactly that is not heard; the list can be emptied.
- **LowConfidence**: confidence below 0.4 (`min_confidence`; `None` keeps
  everything). Real turns on the clips scored 0.72 to 0.97; the one false
  start in the microphone check scored 0.38.
- **Failed**: the transcription itself failed (out of GPU memory, a model
  error). Every `SpeechEnded` is answered by an `Utterance` or a
  `Discarded`, so a caller counting turns in transcription never waits
  for one that will not come.

## Tools

`vts listen [WAV] [--lang ko|ja|auto] [--stt-model M] [--stt-device D]
[--reference TEXT] [--raw] [--ptt] [--input NAME] [--seconds N] [--meter]
[--devices]` (the command line, `crates/vts-cli/src/listen.rs`): a file
transcribed (with the CER against `--reference`), or the microphone,
always or push-to-talk with Enter. Each piece of a file passes the
listener's checks (`ListenerConfig::judge`), so what is printed is what
the conversation would hear: over 3 s of silence whisper-small writes
"MBC 뉴스 김지경입니다." (no-speech 0.94), which is now "dropped: no
speech" on stderr and left out of the CER; `--raw` prints Whisper's text
unjudged. A file longer than 30 s is cut with the listener's detector
settings (`--end-silence` clamped to 200 to 5000 ms as there). `vts talk`
hears through the live runtime's ears (`docs/design/live.md` 8).

`cargo run --release -p vts-stt --example stt --`:

- `transcribe clip.wav [--model small|large-v3-turbo|kotoba-v2|DIR]
  [--lang ko|ja|auto] [--device cpu|cuda] [--dtype f32|f16|bf16]
  [--window full|fitted] [--greedy]`: one file (longer than 30 s: cut into
  utterances by the detector), with timings and the model's confidence.
- `listen [--file X.wav [--realtime] | --input NAME] [--seconds N]
  [--end-silence MS] [--ptt] [--meter]`: prints events; `--ptt` toggles
  push-to-talk with Enter, `--meter` prints the input level each second.
- `devices`: the input devices.
- `cer MANIFEST [--model ..] [--only ko|ja] [--out results.json]
  [--write-16k DIR]`: CER and RTF over `[{"wav", "lang", "reference" or
  "text"}]`, one line per clip; `--write-16k` keeps the resampled clips for
  `dump_whisper.py transcribe`.

## Tests

`cargo test -p vts-stt` runs the unit tests (front end, filters, resampler,
WAV and its rates, VAD and segmenter on synthetic scenes, decoding helpers
and checks, configuration checks, weights reader, hub lookup, the
listener's gate and turns: a push-to-talk tail while the character speaks,
samples that are not numbers, the shutdown order) and the committed
front-end fixture. `cargo test --release -p vts-stt --test model` needs the
checkpoints in the Hugging Face cache and the clips in
`workspace/out/integrate`, and says what it skips without them:
token-for-token parity with the committed transformers sequences (small,
turbo, kotoba), the encoder and logits against `dump_whisper.py model`
dumps (in `workspace/out/stt/fixtures`), language detection, silence and
noise judged as no speech, the listener on a file with a Korean and a
Japanese turn (and muted from the start: nothing), and half-duplex at the
pace of real time (the character's clip ignored, the user's heard).
`tests/fixtures/dump_whisper.py` makes every reference (read-only use of
the project's Python environment, `python -I`).

## Not built yet

- kotoba-whisper-v2.0 on the GPU (only small and turbo were measured
  there; it is stored in bf16 and runs in f16 there by default), and GPU
  numbers on other cards. The output projection runs in the working
  precision before the logits become f32 (as transformers does in f16), so
  near ties between the top tokens are exposed to f16 rounding.
- Silero VAD on candle (its weights are an ONNX or TorchScript graph with an
  LSTM, not a safetensors checkpoint), and an end-of-turn judgement from
  the text (a sentence that ends in て or 고 is probably not finished). The
  energy detector takes any sound that starts (a fan, a TV, a notification
  from the PC's own speakers) as a `SpeechStarted`; a steady one runs into
  the 28 s cut, and its levels then become the floor. Measured: a fan at
  −38 dBFS from 5 s made one 27.7 s turn, dropped as unsure, and the
  speech after it was heard. A monologue that runs 28 s without a 600 ms
  pause raises the floor the same way, which can end its continuation
  early.
- `min_level_db` (−55 dBFS) for continuous listening on a quiet microphone:
  the ears' settings do not expose it yet, and there is no input gain or
  AGC.
- Echo cancellation, for barge-in while the character speaks.
- An initial prompt (`<|startofprev|>` and text) to bias spelling towards
  the character's name: needs the BPE encoder; only decoding is built.
- Starting the encoder during the end-of-turn silence, cancelled when the
  speaker goes on, to hide part of its 2.5 s on the CPU.
- Partial transcripts while the user speaks, timestamps, beam search, and
  long-form transcription with conditioning on the previous text (files
  are cut by the detector instead).
- A test set of real recordings (several speakers, real microphones and
  rooms), with consent, to rank the models beyond TTS clips, and to tune
  the listener's checks (no-speech above 0.6 with confidence below 0.5,
  `min_confidence` 0.4, the drop phrases), which were set on one TTS
  speaker: short real answers (네, うん) may fall below them, and a 0.66 s
  fragment at the end of a 32 s file came through as "오늘은
  여기까지입니다." at confidence 0.50.
- Bounded queues: shedding turns that went stale while transcription fell
  behind real time, a time limit on a turn's whole fallback chain, and a
  capture callback that does not allocate (it copies each buffer into a
  new `Vec` for the channel).
- Reopening the microphone after it is lost (the listener finishes and a
  new one has to be started), and following a changed default input.
- Languages beyond Korean and Japanese in the default detection (others
  are forced into one of the two), and refusing detection with a
  Japanese-only checkpoint (kotoba-whisper's vocabulary still names every
  language).
- The browser: Whisper on wasm would be slow on the CPU; the web player
  would use the browser's own recognition or a server.
- Downloading checkpoints (hf-hub, behind a feature).
