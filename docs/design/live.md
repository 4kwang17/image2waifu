# The live conversation runtime

Status: v1, implemented by `vts-live` and used by the desktop companion
(`vts-studio --companion --project DIR`, `docs/design/app.md` section 5).
Speech recognition (`vts-stt`) plugs into its input (6.3); until then the
user types.

```
user turn ──► ChatSession ──► LLM stream ──► ReplyParser ──► [smile] ──────────────────────► cues ──► expressions
(text, lang,   (vts-persona)   (a thread     (vts-persona)   sentences ──► TTS worker              │
 ended at)                      per turn)                    (in order)   (vts-voice, streamed,     │
                                                                           the model's thread) ──► playout ──► audio output
                                                                                    └─► lip-sync analysis ─► cues ──► mouth
```

A user turn starts the character's reply streaming from the LLM. The reply
parser (`docs/design/persona.md` 4.4) cuts it into expression markers and
speakable sentences; each sentence goes to the voice as soon as it is
complete, so the first is heard while the LLM still writes the rest. The
voice's audio goes into the playout, the queue of samples on their way to
the speakers, and is analysed as it arrives: per 10 ms frame the loudness
opens the mouth and the vowel shapes it. Those mouth frames and the
expression changes are scheduled at playout positions, and the UI applies
them at the position being heard, so the puppet moves with what the
listener hears, not with what the voice has made. A new turn or a stop
cuts everything at once; the history keeps what was heard.

AIRI (MIT, <https://github.com/moeru-ai/airi>) is the reference: its speech
pipeline (ordered TTS results, intents that interrupt one another), its
audio level meter and its lip-sync vowel driver. Files with ported logic
carry AIRI's copyright line and name their AIRI sources in a header
comment; `NOTICE` lists them.

## 1. Crate layout

| module | |
|---|---|
| `conductor` | the pure core: a state machine with no threads, sockets or models (2, 3) |
| `playout` | the sample queue and the playback clock (5) |
| `lipsync`, `calibrate` | the mouth from the voice's samples; vowel templates measured on the voice (4) |
| `cues` | mouth frames and expression changes at playout positions; `PuppetDriver` applies them to a `vts_engine::Puppet` (4.4) |
| `runtime` | `Live`: the conductor's thread, the LLM threads, the TTS worker; `TurnSender` (6) |
| `backend` | the `Llm` and `Tts` traits; `Client` (vts-persona) and `VoiceTts` (vts-voice) behind them (6.2) |
| `device`, `sink` | the sound device (cpal) and the WAV file sink (5) |
| `character` | a character project's card, voice and model, read without changing it |
| `clock` | the system clock, and a manual one for tests |

The crate is native only (cpal, threads, ureq); vts-studio depends on it
behind `cfg(not(target_arch = "wasm32"))`.

## 2. The pipeline (`Conductor`)

The conductor takes `Event`s and returns `Effect`s; the runtime carries the
effects out and feeds the results back as events, so tests drive it step by
step with a manual clock, fake replies and fake audio.

| event | from | effect |
|---|---|---|
| `User(Turn { text, language, ended_at })` | the UI, speech recognition | cut the reply under way (3); `StartLlm { turn, request }` |
| `Stop` | Esc, the stop button, the user starting to speak | cut the reply under way |
| `LlmDelta`, `LlmDone`, `LlmFailed` | the turn's LLM thread | `Speak(SpeechJob { turn, seq, text, language })` per sentence |
| `Audio { turn, seq, samples }`, `SpeechDone`, `SpeechFailed`, `SpeechTime` | the TTS worker | audio into the playout, frames and cues into the cues |
| `Voice(state)`, `VoiceSpeed`, `Vowels(profile)` | the TTS worker | |
| `Language(l)` | the settings | |

Every effect and event of a turn carries its `TurnId`; anything that
arrives for another turn is dropped. Segments are numbered in parse order
and played strictly in that order: audio that arrives for a later segment
waits until the segments before it are complete (the one TTS worker makes
them in order anyway; the reorder buffer keeps the rule if that changes).
A segment's first sample sets its playout position; its marker (`[smile]`)
becomes an expression cue there.

- **Expressions** hold from the sentence that carries the marker to the
  next marker, and the face rests (`Cue::Rest`, the expression fading out
  over its own fade-out) where the reply's speech ends. `[neutral]` stops
  the expression where its sentence starts. A model without an expression
  shows its fallback (`Emotion::fallback`: shy and laugh as smile), and the
  system prompt offers only the model's (`PromptOptions::expressions`). A
  reply that is only a marker shows it at once. Blinking, breath and the
  idle motion keep running underneath (the puppet's own order: idle,
  expressions, lip-sync, physics).
- **Pauses** (`[pause 1.5]`, at most 5 s) are silence pushed before the
  next sentence (with closed-mouth frames).
- **Language**: the reply is spoken in the session's language (the card's
  default, or the settings'). A turn that says its language (speech
  recognition does) switches the session to it when `follow_language` is
  on (the default); the history carries over. Each sentence goes to the
  voice in the language its letters are in (`script_language`: more
  Hangul is Korean, more kana Japanese, neither the session's): a small
  LLM asked for Japanese still writes Korean sentences now and then, and
  the voice would garble them in Japanese.
- **No voice** (none in the project, or it failed to load): the reply
  shows as text and ends with the LLM stream; what waited for the voice
  becomes text at once.
- **A slow voice** (real-time factor over 1, the voice on a CPU): each
  sentence is held back until enough of it is made that the rest arrives
  before it is needed (`estimate × (1 − 1/RTF) − queued + 0.08 s`, at most
  3 s; the estimate is 0.12 s per character), so a sentence is delayed
  rather than broken into stutters. The real-time factor starts from the
  voice's hint (1.2 for the 0.6B model on the CPU, 1.8 for the 1.7B, 0.3 on
  a GPU) and follows each segment's measurement (`SpeechTime`, averaged).

**Status.** `Phase::Thinking` from the turn until the first sample is
heard, `Speaking` until the reply's last sample is heard, `Listening`
otherwise. The `Snapshot` has the phase, the voice's state, the user's
line, the subtitle (the sentences heard so far; the whole text without a
voice), the reply as written, the latencies and the last error; finished
turns become `TurnRecord`s (what was said as the history keeps it, whether
it was cut, the latencies).

**Latencies**, seconds after the user's turn ended (`ended_at`, given by
the input: Enter, or the end of speech): the turn received, the first LLM
token, the first sentence parsed, the first audio from the voice, the first
sample heard (the playback clock, so a sound device's own delay counts),
and per reply the voice's real-time factor and the gaps heard inside it
(the playout ran dry before the reply ended).

## 3. Interruption (barge-in)

A new turn or a stop cuts the reply under way, in the conductor's thread,
at once:

1. the playout drops everything queued but a 5 ms fade-out (no click); what
   the sound device already holds (its own buffer, tens of milliseconds)
   still plays;
2. the cues after the position heard are dropped and `Cue::Rest` scheduled
   there: the mouth closes, the expression fades out;
3. `CancelLlm`: the LLM thread's flag is set; its next delta stops the
   stream, and dropping the stream closes the connection, which stops the
   server generating. A thread waiting for a slow token stays until it
   comes (or the stream's idle timeout), and what it sends is dropped;
4. `CancelSpeech`: the TTS worker's active turn is cleared; the segment
   being made stops at its next piece (`on_audio` returns false, within
   0.32 s of audio), queued segments are skipped;
5. the history keeps what was heard (`History`, `docs/design/persona.md`
   4.2): whole segments heard to their end as they are, markers included;
   the segment cut in the middle up to the share heard (by its samples, or
   its estimated length while it was still being made), ended at a space
   when one is past its first half, with `…`; nothing after. When nothing
   was heard, the viewer's turn stays and the next one joins it (the
   session joins turns of one role in a row). A reply whose request failed
   with nothing said takes its turn back (`undo_user_turn`).

## 4. Lip-sync

### 4.1 Analysis (`lipsync::Analyzer`)

The voice's samples are analysed when the TTS worker hands them over, not
when they are heard: the analysis runs ahead on the conductor's thread, and
its frames wait in the cues for their positions. Pieces of any size give
the frames the whole would (tested), and a cut starts over at the cut.

Per 10 ms hop:

- **Loudness**: the RMS of the last 20 ms in dBFS. Under −50 dBFS is
  silence (the mouth closes); above, the level is linear in dB over the
  22 dB under the voice's recent peak (the peak follows louder frames at
  once and falls 3 dB/s), so the mouth moves with syllables and consonants
  whatever the voice's level (AIRI's `levelOf` with an adaptive full
  scale).
- **Vowel**: the 30 ms window is decimated to about 12 kHz (a 31-tap
  windowed-sinc low-pass), pre-emphasised from 50 Hz, windowed (Hamming)
  and modelled by linear prediction (order 12, Levinson-Durbin); the
  envelope `1/|A|²` is read every 10 Hz from 100 to 4500 Hz and averaged
  into 18 bands evenly spaced in log frequency from 250 to 4000 Hz, less
  their mean. The vowel shares are a Gaussian of the distance (dB, RMS over
  the bands) to each vowel's template, relative to the closest (spread
  2.5 dB), normalised. A frame crossing zero on more than 22 % of its
  samples is a fricative: it keeps the vowel it follows and opens half as
  far.
- **Mouth**: the shares blend the rig's vowel poses
  (`vts_rig::profile::VOWELS`: `ParamMouthOpenY`, `ParamMouthForm`,
  `ParamMouthWidth` for a i u e o); the opening is the level times the
  blend's opening, smoothed with a 15 ms time constant opening and 60 ms
  closing (AIRI's vowel driver opens faster than it closes too), the shape
  with 35 ms (60 ms back to rest in silence). Under 0.01 with nothing
  coming, the mouth is shut.

Why templates and not formants: the first two formants read from the
envelope's peaks (kept as `FormantReader::read`, and tested on synthetic
vowels) failed on the designed voices. Their breathy, high voices put a
peak on the first harmonic (about 250 Hz), which the reader took for F1,
and the real F1 merged into it or into F2: the sample voice's 아 read as
i, its 오 as e. Matching the whole envelope against templates is robust to
which peak is which.

### 4.2 Templates and calibration

- **Measured default** (`VowelProfile::default`): templates measured with
  `VowelProfile::calibrate` on the sample character's voice (Qwen3-TTS 0.6B
  Base, a soft, breathy young woman) holding 아, 이, 우, 에, 오: the median
  bands of each clip's loud frames, 90 numbers in `lipsync.rs`.
- **Measured on the voice** (`calibrate`): once the voice is ready and the
  conversation idle, the TTS worker speaks the five vowels in the voice's
  language (`아아아아.` ... or `ああああ。` ...), one clip at a time, each
  abandoned when a turn comes (and spoken again later), and sends the
  templates to the conductor. They are kept in the user's cache
  (`vtuber-studio/lipsync/<voice>.txt` in `$XDG_CACHE_HOME` or `~/.cache`,
  `~/Library/Caches`, `%LOCALAPPDATA%`; `VTS_LIVE_CACHE` names another),
  named by an FNV-1a hash of the checkpoint, the clip's transcript and its
  codec frames, so it happens once per voice. On the CPU it takes about a
  minute of idle time; meanwhile a turn can wait for one prefill (up to
  about a second). `VoiceSettings::calibrate = false` skips it.
- **Synthetic** (`VowelProfile::synthetic`): pulse trains at 260 Hz through
  resonators at the formant table (a 880/1450, i 340/2800, u 390/1350,
  e 530/2350, o 500/950 Hz): a fallback with the right mouth shapes.

Measured on the sample voice holding each vowel (`tests/real_audio.rs`,
`VTS_TEST_VOICE=1`; votes of the frames with the mouth open):

| templates | Korean clips | Japanese clips |
|---|---|---|
| synthetic | 3 / 5 right (o as u, e as i), 5 / 5 shapes (open, spread, rounded) | 3 / 5 (o as u, e as i), 5 / 5 shapes |
| measured on the Korean clips | (the clips themselves) | 5 / 5 |

Seoul Korean's raised 오 and its 에 sit near u and i, so the synthetic
templates' errors keep the lips' rounding or spreading. On real sentences
(the sample clip and the integration run's six sentences in two voices,
Korean and Japanese) the mouth opens for 56 to 87 % of the clip, rises and
falls 2.3 to 3.3 times a second, at least three vowels shape it, and it is
shut in the silence around the speech; the plots are in
`workspace/out/live/lipsync-*.png` (waveform, opening, form and width,
strongest vowel).

### 4.3 Scheduling

Frames are pushed to the cues as their samples are pushed to the playout,
at the same positions; a pause pushes closed-mouth frames; the last partial
frame of a segment is flushed when the segment ends. `Cues::advance(heard)`
takes the expression cues at or before the position heard and returns the
mouth there, interpolated between two consecutive frames; a position no
frame covers (the playout ran dry, or after the speech) is a closed mouth.
A cut drops what was not heard and schedules the rest cue at the cut.

### 4.4 Driving the puppet (`PuppetDriver`)

Each UI frame, before `Puppet::update`: the cues due are applied
(`play_expression`, with the fallback; `stop_expression` for neutral and
rest), and the mouth follows the frame with a 20 ms time constant (hiding a
frame step at high refresh rates): `set_lip_sync(open)`; the vowel's form
within what the expression leaves, `form_expr + form_vowel × (1 −
|form_expr|)` (the expression's form read by applying the expressions to a
copy of the base values), so a smile keeps smiling while it talks;
`ParamMouthWidth` as a base value. With no frame and the mouth shut, the
mouth is handed back to the expressions (`set_lip_sync(None)`, width 0).

## 5. Audio output and the playback clock (`Playout`)

Every sample pushed has a position: the number of samples pushed before it
(cut samples are taken back). An output takes samples with `render(out,
delay)`, which stamps the time, the first position taken, how many real
samples it took and the output's delay until `out[0]` is heard. `heard()`
is that position plus the time since it was due, within what the render
took, never moving back; while the queue is empty the output plays silence
and positions stand still, so a cue waits for its sample however late the
speech arrived. A render that takes no samples leaves the stamp of the last
one that did: the silence follows those samples, which are heard to their
end.

- **Sound device** (`DeviceOutput`, cpal 0.18.2, the version rodio 0.23
  already pulls in): the default output, at the voice's 24 kHz when the
  device offers it (PipeWire and PulseAudio through ALSA do: no
  resampling), else at its default rate with Catmull-Rom resampling (one
  render per callback, so the stamp covers the block), mono to every
  channel, f32 or integer formats. The delay is cpal's `playback −
  callback` timestamp. The stream lives on a thread of its own (cpal
  streams cannot move between threads everywhere); an error other than an
  underrun marks it failed and the companion opens a new one.
- **File sink** (`FileSink`): a thread renders 10 ms every 10 ms (absolute
  deadlines, no drift) into a 16-bit WAV, silences included, as a listener
  would have heard it; or nowhere, a silent output that keeps the clock
  running (no sound device, tests).

## 6. Threads and the API

### 6.1 `Live`

`Live::start(card, options, llm, voice, playout)` starts:

- the **conductor's thread**: events in through one channel (from the UI,
  speech recognition, the LLM threads and the TTS worker), effects carried
  out, the playback clock checked every 5 ms while a reply is under way (the
  first sound, gaps, the reply's end), the snapshot published (and an
  optional `notify` called, which asks the UI for a frame);
- one **LLM thread** per turn, streaming the reply (`Llm::stream`) with a
  cancel flag;
- the **TTS worker**, which builds the voice (`TtsFactory`, so the model is
  made on the thread that uses it and owns its device), speaks the jobs of
  the active turn in order and skips the rest, and measures the vowels when
  idle (4.2). `set_voice` drops the old model before the new one loads.
- the **audio output** only renders from the playout; the **UI** sends
  messages, reads the snapshot (a lock held for a clone) and the cues: it
  never waits for a model or the network.

`Live` methods: `say`, `user_turn(text, language, ended_at: Instant)`,
`interrupt`, `set_language`, `set_llm`, `set_voice`, `set_notify`,
`snapshot`, `records`, `cues`, `heard`, `turns`, `shutdown(wait)`.
Dropping it stops the threads (a voice still loading finishes on its own).

### 6.2 The models

- `Llm` for `vts_persona::llm::Client<T>`: `chat_stream`, deltas until the
  callback says stop.
- `VoiceTts::load(profile, clip_dir, &VoiceSettings)`: the Base model
  (`Checkpoint::Base0_6B` by default) on the device the settings pick
  (`LoadOptions::choose_for`: auto takes the GPU only with room for that
  checkpoint, 2.5 GB for 0.6B and 4.5 GB for 1.7B, else the CPU); the voice
  prepared in memory for it if the profile was prepared for another; then
  primed once: a two-frame utterance decodes the reference clip into the
  codec's cached state and warms the model, so the first reply does not pay
  for it. Each utterance streams 4 frames (0.32 s) per piece with its own
  seed.
- `Character::open(dir)`: a project's card (read to use, not to judge: an
  approved card that a later rule catches still talks, with a note), its
  voice profile and model path; stages not approved are notes.

### 6.3 Speech recognition's input

`Live::turns()` gives a `TurnSender` (cloneable, any thread): speech
recognition calls `interrupt()` when the user starts speaking (vts-stt's
`SpeechStarted`: the voice stops at once) and `user_turn(text, language,
ended_at)` with the transcript (`Utterance`), the end of speech as
`ended_at` so the latencies count from it. The snapshot's phase tells the
recogniser when the character speaks (`ListenerHandle::set_speaking`), for
echo suppression.

## 7. The GPU memory budget

An 8 GB card cannot hold the recommended local drafter, Qwen3-VL-8B
(llama.cpp, `Q4_K_M`, 7.1 to 7.2 GB with an 8k context), and the voice
(0.6B Base in bf16, 2.6 GB with the codec; 1.7B, 4.6 GB) at once. The
voice's device is a setting (the companion's settings popover and the
wizard's "Runs on", `voice_device` in `wizard.json`; `--voice-device` for a
session): auto takes the GPU only when the checkpoint fits in what is free
(6.2), so with the 8B server running (about 0.5 GB free) auto is the CPU.

| setup | GPU memory | voice | notes |
|---|---|---|---|
| 8B LLM on the GPU, voice on the CPU | 7.2 GB (LLM) | 0.6B f32 on the CPU: RTF 1.2 to 1.3 measured here, 2.1 to 2.3 with two builds running | measured end to end (below): first sound 1.3 to 1.5 s; each sentence is held back so it plays whole, with gaps between sentences |
| small local LLM and the voice on the GPU | LLM + 2.6 GB | 0.6B bf16: RTF 0.19, first audio 0.07 s after the call (voice.md) | e.g. a 2 to 4B model in `Q4_K_M` (the chat needs no vision); not measured end to end here (the GPU was taken) |
| cloud LLM, the voice on the GPU | 2.6 GB (4.6 GB for 1.7B) | as above | the key from an environment variable or typed for the session, never in the project |
| no GPU | — | 0.6B on the CPU | the LLM on another machine or a cloud provider |

**End to end** (`tests/e2e.rs`, `VTS_TEST_LIVE=1`; the sample project, the
user's llama.cpp server with Qwen3-VL-8B on the RTX 5070 Laptop, the 0.6B
voice on the CPU in f32, a WAV file sink; Core Ultra 7 255HX, 20 threads,
with other agents' builds coming and going). The voice loads and primes in
4 to 5 s. Three turns: a greeting, a request for a long story cut 1.5 s
into it by the third (the history kept `[eyes_closed] 밤하늘은 내 마음을…`),
and a one-sentence answer as asked. Seconds after the end of the user's
turn:

| machine load (1 min average) | first token | first sentence | first audio | first sound | voice RTF | gaps in the reply |
|---|---|---|---|---|---|---|
| 3 to 5 (with the sentence hold) | 0.02 to 0.04 | 0.24 to 0.40 | 0.93 to 1.12 | 1.32 to 1.52 | 1.22, 1.23 | 1.7 s in three sentences, 0.2 s in one |
| about 7 (before the hold) | 0.04 to 0.05 | 0.26 to 0.54 | 1.03 to 1.37 | audio + 0.01 | 1.29, 1.30 | not measured yet |
| about 14, two builds (with the hold) | 0.04 | 0.26 to 0.42 | 1.03 to 1.91 | 1.47 to 4.66 | 2.14, 2.29 | 12 s, 2.2 s |

The first token comes at once (the 8B model on the GPU, a warm cache); the
first audio is the first sentence plus about 0.7 s of the voice's prefill
and first piece on the CPU; the hold adds 0.4 s at an RTF of 1.2. What is
left is the gap between sentences while the next one's prefill runs. The
voice on the GPU (RTF 0.19, first audio 0.07 s after its call) removes
both, beside a small or cloud LLM.

## 8. Tools and tests

- `cargo run --release -p vts-live --example talk -- --project DIR
  [--wav OUT.wav | --speakers [--volume 0.5]] [--device auto|cpu|gpu]
  [--base 0.6b|1.7b] [--no-voice] [--lang ko|ja] [--say TEXT ...
  [--barge-after S]]`: a terminal chat that speaks (typing while she
  speaks cuts her off; `/stop`, `/quit`), with the LLM from
  `VTS_LLM_BASE_URL` and `VTS_LLM_MODEL` (or `--base-url`, `--model`,
  `--key-env`); prints the status, the subtitle as heard and each turn's
  latencies. The voice goes to a WAV file unless `--speakers`.
- `--example lipsync -- WAV ... [--every N] [--calibrate DIR]` prints a
  track (loudness, F0, F1, F2, vowel, mouth) and the vowel counts;
  `--example templates [DIR]` prints the synthetic and measured templates.
- Tests: the playout (positions, the clock with a delay, silence, the cut
  and its fade), the resampler (a tone, every source sample taken once),
  the file sink (real time, a WAV), the lip-sync on synthetic vowels
  (formants found, each vowel's pose, silence, loudness, opening faster
  than closing, pieces as the whole), the cues and their cut, the cache
  text; the conductor step by step with a manual clock (the first sentence
  spoken while the LLM writes, audio out of order kept in order, cues at
  the sentences, latencies, the subtitle as heard, history; barge-in
  cutting audio, cues, LLM and voice with the history up to the cut; a
  sentence cut halfway; a stop before anything is heard; a failed request;
  no voice; a voice that fails to load; a pause; the user's language; a
  slow voice held back); the threads with a fake LLM, a fake voice and a
  silent real-time output (order and latencies, barge-in stopping the
  audio, the LLM and the voice, a stop from another thread, no LLM); the
  sample project opened; with the sample audio present, the lip-sync on
  real sentences (and plots); with `VTS_TEST_VOICE=1`, the real voice
  holding the five vowels in Korean and Japanese (4.2); with
  `VTS_TEST_LIVE=1`, the end-to-end run (7); with `VTS_TEST_AUDIO=1`, 0.3 s
  of a quiet tone on the default sound device (on the laptop: PipeWire
  through ALSA, opened at 24 kHz stereo f32; first heard 46 ms after the
  push, the whole tone heard 351 ms after it). That check found the clock
  stuck short of the end: silent blocks stamped with the device's delay
  put the last samples back in time, so a reply would never have ended on
  a sound device; a silent block now leaves the last stamp alone.

## 9. Deferred

- Voice activity from the microphone (vts-stt) wired to `interrupt` and
  `user_turn`, and the companion's push-to-talk (the integration step).
- Echo: the character's own voice reaching a microphone; the recogniser
  is told when she speaks, nothing subtracts her audio yet.
- A web build: the browser needs a fetch LLM transport (persona.md 6), an
  AudioWorklet output and the voice in wasm or on a server.
- Streaming TTS across sentences (one prompt per reply instead of per
  sentence) and a voice that runs ahead in parallel with the LLM's
  prefill; a GPU voice measured end to end beside a small LLM.
- Underruns are measured (gaps) but not hidden beyond holding a sentence's
  start: no time-stretching, and a slow voice still stops between
  sentences while the next one's prefill runs.
- Long-term memory and summaries (persona.md 6); the history keeps an
  interrupted reply's text but not that it was interrupted.
- Calibration per speaking rate and a check of the measured templates
  against more voices (a man's voice, a child's); the default templates
  are one voice's.
- A cancelled LLM thread waiting for a slow first token lingers until it
  comes or the stream's idle timeout (60 s in the companion).
