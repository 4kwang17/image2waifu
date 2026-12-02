# The live conversation runtime

Status: v1, implemented by `vts-live` and used by the desktop companion
(`vts-studio --companion --project DIR`, `docs/design/app.md` section 5)
and the terminal (`vts talk`, 8). The user types or speaks: speech
recognition (`vts-stt`, `docs/design/stt.md`) is the conversation's ears
(6.3), push-to-talk or always listening, and a spoken turn goes through
the same pipeline as a typed one.

```
mic / WAV ──► ears (Whisper) ──┐ start of speech ──► hold (she pauses; a turn heard cuts her)
                               ▼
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
cuts everything at once; the history keeps what was heard. The user
starting to speak pauses her at once, and only a turn heard cuts her: a
cough lets her go on (3).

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
| `ears` | speech recognition as the input: `Ears` (the listener on the microphone or a file, the model loaded off the UI thread), `Bridge` (its events into turns and stops), `ListenMode` (6.3) |
| `backend` | the `Llm` and `Tts` traits; `Client` (vts-persona) and `VoiceTts` (vts-voice) behind them (6.2) |
| `device`, `sink` | the sound device (cpal) and the WAV file sink (5) |
| `character` | a character project's card, voice and model, read without changing it |
| `clock` | the system clock, and a manual one for tests |

The crate is native only (cpal, threads, ureq, Whisper on candle);
vts-studio depends on it behind `cfg(not(target_arch = "wasm32"))`. Its
`cuda` and `metal` features build the voice's and Whisper's GPU kernels.

## 2. The pipeline (`Conductor`)

The conductor takes `Event`s and returns `Effect`s; the runtime carries the
effects out and feeds the results back as events, so tests drive it step by
step with a manual clock, fake replies and fake audio.

| event | from | effect |
|---|---|---|
| `User(Turn { text, language, ended_at })` | the UI, speech recognition | cut the reply under way (3); `StartLlm { turn, request }` |
| `Stop` | Esc, the stop button, a new voice | cut the reply under way |
| `Hold(bool)` | the ears: a start of speech, the push-to-talk key | hold the reply where it is heard, or let it go on (3) |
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
  reply that is only a marker shows it at once, and so does text without
  a voice; an expression that starts where its reply ends is kept until
  the next turn, which rests the face first (a rest at the same position
  would stop it in the frame it starts, never drawn). Blinking, breath
  and the idle motion keep running underneath (the puppet's own order:
  idle, expressions, lip-sync, physics).
- **Pauses** (`[pause 1.5]`, at most 5 s) are silence pushed before the
  next sentence (with closed-mouth frames), when a voice speaks; text
  without one shows at once.
- **Language**: the reply is spoken in the session's language (the card's
  default, or the settings'). A turn that says its language (speech
  recognition does) switches the session to it when `follow_language` is
  on (the default); the history carries over. Each sentence goes to the
  voice in the language its letters are in (`script_language`: more
  Hangul is Korean, more kana Japanese, neither the session's): a small
  LLM asked for Japanese still writes Korean sentences now and then, and
  the voice would garble them in Japanese. The subtitle and what the
  history keeps of a cut reply join two sentences with nothing when both
  are Japanese by their letters, else with a space.
- **No voice** (none in the project, or it failed to load): the reply
  shows as text and ends with the LLM stream; what waited for the voice
  becomes text at once.
- **The LLM failing midway** (some sentences parsed): those are spoken,
  and the history keeps them (with their markers), not the half-sentence
  still in the parser; the turn counts as cut short, with the error.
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

**The user starting to speak is tentative.** A cough starts like a word
(the listener's `SpeechStarted` comes 60 ms into the sound), so it does
not cut her: it holds her (`Event::Hold(true)`, `Playout::set_held`):
what plays fades out over 5 ms, the output plays silence and takes
nothing, the positions stand still, and the reply goes on being written
and spoken into the queue. A turn heard (`User`) then cuts the held reply
as above (the history keeps what was heard before the hold); when the
speech is dropped (too short, no words, unsure, noise, a failed
transcription) and nothing else is pending, the hold lets go
(`Hold(false)`) and she goes on where she stopped (fading in), a reply
still being thought of plays whole. A stop or a new turn lets go too.
While she is still thinking, a hold keeps her first sound back; if words
follow, the reply is cancelled and the two phrases become one turn (as
before). The push-to-talk key holds the same way: what is said cuts her,
a tap with nothing said lets her go on.

**A new voice** (`Live::set_voice`, the companion's Reload) stops the
reply under way first (a stop: the history keeps what was heard), on the
conductor's thread, so no sentence is left waiting for a voice that is
going; then the worker drops the old model and loads the new one (6.1).

## 4. Lip-sync

### 4.1 Analysis (`lipsync::Analyzer`)

The voice's samples are analysed when the TTS worker hands them over, not
when they are heard: the analysis runs ahead on the conductor's thread, and
its frames wait in the cues for their positions. Pieces of any size give
the frames the whole would (tested, in the analyzer and through the
conductor: a piece need not end on a frame, the next one carries on from
the samples pending), and a cut starts over at the cut.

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
  conversation idle (no reply under way, and the user neither speaking nor
  being transcribed: `TurnSender::hearing`), the TTS worker speaks the
  five vowels in the voice's language (`아아아아.` ... or `ああああ。` ...), one
  clip at a time, each abandoned when a turn comes (and spoken again
  later), and sends the templates to the conductor. They are kept in the
  user's cache (`vtuber-studio/lipsync/<voice>.txt` in `$XDG_CACHE_HOME`
  or `~/.cache`, `~/Library/Caches`, `%LOCALAPPDATA%`; `VTS_LIVE_CACHE`
  names another), named by an FNV-1a hash of the checkpoint, the clip's
  transcript, its codec frames and the checkpoint's speaker embedding (two
  voices with no clip differ only there), so it happens once per voice;
  each save writes a temporary file of its own, then renames it. On the
  CPU it takes about a minute of idle time; meanwhile a turn can wait for
  one prefill (up to about a second). A new voice or the runtime stopping
  ends a clip within a piece (0.32 s). `VoiceSettings::calibrate = false`
  skips it, and a voice not measured gets the default templates (not the
  last voice's).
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
A cut drops what was not heard and schedules the rest cue at the cut. Each
cue carries the turn it is for (`Cues::begin`, `Due::turns`): a cut's rest
is the cut reply's, though it comes due once the next turn began (the
report attributes it so). Cues heard more than 5 s ago are dropped (no UI
takes them in a terminal chat), but the last expression change of those
dropped stays: a window that stopped drawing for a while finds the face
the speech left, not a smile whose rest was lost.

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
is the first position of the latest render already playing (`at + delay
≤ now`; the renders of the last few tens of milliseconds are kept, so a
block only partly filled is heard before the next block, taken since,
plays) plus the time since it was due, within what that render took,
never moving back; while the queue is empty the output plays silence and
positions stand still, so a cue waits for its sample however late the
speech arrived. A render that takes no samples leaves the stamps alone:
the silence follows those samples, which are heard to their end. A cut
fades out over 5 ms at any rate; a held playout (3) fades out what plays,
then plays silence and takes nothing until it is let go.

- **Sound device** (`DeviceOutput`, cpal 0.18.2, the version rodio 0.23
  already pulls in): the default output, at the voice's 24 kHz when the
  device offers it (PipeWire and PulseAudio through ALSA do: no
  resampling), else at its default rate with Catmull-Rom resampling (one
  render per callback, so the stamp covers the block), mono to every
  channel, f32 or integer formats (a format the output does not write is
  not picked; if the voice's rate does not open, the device's default
  format is tried). The resampler renders exactly the source samples its
  interpolation takes (counted with the loop's own arithmetic: a closed
  form can round the other way and drop a sample or stuff a zero), and
  its overshoot is kept within full scale. The delay is cpal's `playback −
  callback` timestamp. The stream lives on a thread of its own (cpal
  streams cannot move between threads everywhere); an error other than an
  underrun, a route change (the stream follows it) or a refused real-time
  priority marks it failed: the companion opens a new one off the UI
  thread (app.md 5.1), `vts talk` opens it again or stops with an error.
- **File sink** (`FileSink`): a thread renders 10 ms every 10 ms (absolute
  deadlines, no drift) into a 16-bit WAV, silences included, as a listener
  would have heard it; or nowhere, a silent output that keeps the clock
  running (no sound device, tests). A file that cannot be written (a full
  disk) stops being written, not played: the conversation goes on and
  `finish` reports the error.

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
  idle (4.2). `set_voice` is carried out on the conductor's thread: the
  reply under way stops (3), then the worker drops the old model before the
  new one loads. Each load has a generation: one replaced before or while
  it loads is dropped unannounced, and a load of no voice says so again,
  so a voice replaced while it loaded never shows as ready.
- the **audio output** only renders from the playout; the **UI** sends
  messages, reads the snapshot (a lock held for a clone) and the cues: it
  never waits for a model or the network.

`Live` methods: `say`, `user_turn(text, language, ended_at: Instant)`,
`interrupt`, `set_language`, `set_llm`, `set_voice`, `set_notify`,
`snapshot`, `records`, `record_count`, `records_from(n)` (the new ones
only: callers polling every frame copy no more), `cues`, `heard`,
`turns`, `shutdown(wait)`. `TurnSender` (for speech recognition):
`user_turn`, `interrupt`, `hold(bool)`, `hearing(bool)`, `phase`.
Dropping it stops the threads (a voice still loading finishes on its own;
a vowel measurement stops within a piece).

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

### 6.3 The ears (speech recognition's input)

`Ears::start(live.turns(), EarSettings, source)` loads Whisper on a thread
of its own (`EarSettings::load`: the device first, then the model named, a
repository id or a directory, else `ModelId::default_for` that device,
whisper-small on the CPU, so auto that falls back to the CPU does not load
a GPU's large model there; the CPU by default, the GPU being the chat
model's and the voice's; `EarSettings::check` says what to download
without loading; a load that panics is a failure), so the
UI never waits for it, and runs a vts-stt `Listener` on the source: the
microphone (`Source::Microphone`) or a WAV file (`Source::File`, at the
pace of real time: how the end-to-end run asks its questions, 7).
`Ears::listen(source)` replaces the source; the model passes from one
listener to the next, and a source that cannot open (no microphone, a
bad file) hands it back (`Listener::try_start`). The bridge
(`ears::Bridge`, tested with synthetic events) carries the listener's
events to the conversation:

| listener event | the conversation |
|---|---|
| `SpeechStarted` | `TurnSender::hold(true)`: she pauses where she is heard (3) |
| `Utterance { text, language, ended_at }` | `TurnSender::user_turn(text, language, ended_at)`: the same pipeline as a typed turn, cutting the held reply (while she thinks: cancelled, and the phrases become one turn). The language (Korean or Japanese, detected per turn unless fixed) switches her reply's (2); the latencies count from the end of speech. If the user is still speaking, the next reply is held too. Muted since it was said (companion mode left): dropped |
| `Discarded` | why a turn was dropped (a cough, no words, unsure, a failed transcription); with nothing else pending (no speech under way, none being transcribed, the key up) `hold(false)`: she goes on. Only the segmenter's verdicts (too short, muted) end the speech under way: the transcriber's can come after the next speech began |
| `SpeechEnded`, `Error`, `Finished` | the ears' snapshot: transcribing, errors (a turn heard clears the last), the source done (`hold(false)`) |

How it listens (`ListenMode`); in every mode `Ears::press` (the
companion's F2 or 🎤, an empty line in `vts talk`) pauses her at once
(`hold(true)` from the caller's thread, whatever the recogniser is doing):

- **Push-to-talk** (the default): only what is said while the key is
  held is heard (and 200 ms after the release); the press opens the
  microphone even while she speaks, so the key is barge-in: what is said
  cuts her, a tap with nothing said lets her go on (ears not listening,
  loading or failed, let go at the release; a press the listener never
  saw is let go 400 ms after, with nothing pending). No echo, no stray
  turns.
- **Continuous, half-duplex**: always listening, but deaf while the
  phase is `Speaking` and for the 300 ms echo tail after it
  (`ListenerHandle::set_speaking`, checked every 10 ms), so her voice from
  the speakers is not taken for the user's. Speaking cannot stop her; the
  key can. A start of speech while she is still thinking holds the reply;
  words then cancel it (the user went on after a pause) and the two
  phrases become one turn, a cough lets it play.
- **Headphones, full-duplex**: always listening, also while she speaks:
  speaking pauses her, and what is said cuts in (barge-in by voice). Only
  with headphones or a microphone with echo cancellation: through
  speakers she hears herself and stops (stt.md, "Echo").

`Ears::snapshot` (loading, ready with the model and its device, or
failed; hearing; transcribing; the input level; the last turn heard; why
the last one was dropped) and `Ears::heard` (every turn with its
confidence, its transcription time and its delay after the end of speech)
are for the UI and the reports (`Ears::heard_from(n)`: the new ones
only); `Ears::set_notify` wakes the UI when more than the level changes.
`TurnSender::phase` tells the bridge when she speaks. Ears that failed to
load stay idle when asked to listen to a file (a script does not wait for
ever). Stopping the ears (`shutdown`, listening turned off) lets go of a
hold, tells the conversation the user is done (else its background work
would wait for ever), handles the commands that came while Whisper loaded
first (a stop opens no microphone), and stops the listener with the
microphone muted, waiting for its threads; a turn still being transcribed
is dropped.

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
| 8B LLM on the GPU, voice and Whisper on the CPU | 7.2 GB (LLM) | 0.6B f32 on the CPU: RTF 1.2 to 1.3 measured here, 2.1 to 2.3 with two builds running | measured end to end (below): first sound 1.3 to 1.5 s after a typed turn; each sentence is held back so it plays whole, with gaps between sentences. Spoken turns add 2.6 s (whisper-small on the CPU) |
| **small local LLM and the voice on the GPU, Whisper on the CPU** (recommended on an 8 GB card for talking) | 7.3 GB at the peak (2B LLM 4.2 to 4.6 GB + voice 2.6 GB) | 0.6B bf16: RTF 0.33, no gaps | measured end to end (setup C below): first sound 3.2 to 4.2 s after the end of speech, of which 2.6 s is the transcript. A 2 to 4B model in `Q4_K_M` under llama.cpp takes less memory than the transformers server measured here (the chat needs no vision); Whisper on the GPU as well ran out of memory |
| cloud LLM, the voice and Whisper on the GPU | 2.6 GB + 0.6 to 1.8 GB (small or turbo, f16) | as above | Whisper turbo on the GPU has the text 1 s after the end of speech (setup B); the key from an environment variable or typed for the session, never in the project |
| no GPU | — | 0.6B on the CPU | the LLM on another machine or a cloud provider; a 2B model under transformers on this CPU took 15 s to its first token (setup B), far too slow |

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
voice on the GPU (RTF 0.33 in the run below) removes both, beside a small
or cloud LLM.

**Spoken end to end** (`vts talk --hear`, 8; the integration run). Two
questions spoken by a designed male voice (not the character's: `vts voice
design`, then `vts voice say` with 0.6B Base), 2.4 s each, padded with
0.5 s of silence before and 1.5 s after as a microphone turn would be:
`요즘 밤하늘에서 제일 좋아하는 별이 뭐야?` and
`今日はどんな一日だったか教えてくれる？`. Each is read at the pace of real
time through the ears (half-duplex) into the silver project's
conversation; the reply goes to a WAV file with the lip-sync and
expression timeline logged every 10 ms and a report per turn. The
user's llama.cpp server was not running, so the LLM was our own small
server (Qwen3-VL-2B-Instruct in bf16 under transformers, the project's
`vl_server.py`); the GPU also held the user's game for part of the run.
Seconds after the end of speech:

| setup | turn | heard (CER) | transcript | first token | first audio | first sound | voice RTF | gaps | mouth ~ audio r (lag) |
|---|---|---|---|---|---|---|---|---|---|
| A: 2B LLM on the GPU; voice 0.6B f32 and whisper-small f32 on the CPU | ko | exact (0) | 2.56 | 2.74 | 3.62 | 4.04 | 1.28 | 4.6 s | 0.88 (0 ms) |
| | ja | exact (0) | 2.62 | 2.87 | 3.79 | 4.20 | 1.30 | 4.2 s | 0.90 (−10 ms) |
| B: 2B LLM on the CPU; voice bf16 and whisper-large-v3-turbo f16 on the GPU | ko | exact (0) | 1.13 | 17.17 | 25.02 | 25.03 | 0.32 | 59 s | 0.92 (−10 ms) |
| | ja | exact (0) | 0.95 | 15.45 | 19.13 | 19.13 | 0.34 | 57 s | 0.93 (−10 ms) |
| C: 2B LLM and voice bf16 on the GPU; whisper-small f32 on the CPU | ko | exact (0) | 2.55 | 3.84 | 4.24 | 4.24 | 0.34 | 0 | 0.86 (−10 ms) |
| | ja | exact (0) | 2.58 | 2.85 | 3.20 | 3.21 | 0.33 | 0 | 0.85 (−20 ms) |

- **The transcript** is the 600 ms end-of-turn silence plus Whisper:
  small on the CPU 1.95 to 2.0 s, turbo on the GPU 0.35 to 0.53 s. In the
  first runs the voice measured its vowels (4.2) while the user spoke and
  took the processor from Whisper: 2.6 to 2.8 s of transcription, the
  transcript at 3.2 to 3.4 s and the first sound at 5.2 to 5.4 s in setup
  A. The ears now tell the conversation while the user speaks or is
  transcribed (`TurnSender::hearing`), and that background work waits.
- **The LLM** decides the rest: on the GPU its first token came 0.2 to
  1.3 s after the transcript; under transformers on the CPU, 14 to 16 s,
  and it then wrote slower than she speaks (57 to 59 s of gaps). A 2B
  model asked for Japanese wrote many sentences in Korean anyway; each
  sentence is now spoken in the language its letters are in
  (`script_language`: Hangul Korean, kana Japanese, else the session's),
  not garbled in the session's. The 8B model keeps to the language.
- **The mouth moves with the audio**: the lip-sync's opening against the
  audio's level (20 ms RMS in dBFS) over each reply has a Pearson r of
  0.85 to 0.93, best at a lag of 0 to 20 ms, and the mouth is open in 96
  to 100 % of the voiced 10 ms frames (the puppet's own `ParamMouthOpenY`,
  after its 20 ms follow: r 0.82 to 0.92). Expressions came where their
  sentences started, e.g. smile, laugh at the second sentence, rest at the
  end (C, Korean), and smile, neutral, rest (C, Japanese).
- Files: `workspace/out/integrate4/{a,b,c}.{wav,tsv,json,log}` (the reply
  as heard, the timeline, the report, the console), the questions
  `q_ko.wav`, `q_ja.wav` with their text in `.txt`.

The spoken figures were measured while `vts talk`'s scripted loop polled a
closed channel and so took one core for the whole run (found in review and
fixed: it now waits 10 ms between polls); with the voice and Whisper on
the CPU of a loaded machine that core counts, so the CPU figures are on
the slow side. (`tests/e2e.rs` polls every 10 ms.)

## 8. Tools and tests

- `vts talk --project DIR [--listen off|ptt|continuous|headphones]
  [--hear WAV ...] [--say TEXT ...] [--barge-after S] [-o OUT.wav |
  --volume X] [--voice-device D] [--base 0.6b|1.7b] [--no-voice]
  [--lang ko|ja] [--stt-model M] [--stt-device D] [--timeline TSV]
  [--report JSON]` (`crates/vts-cli/src/talk/`): the conversation in the
  terminal, typed or spoken (push-to-talk with an empty line, or always
  listening), her voice to the speakers or a WAV file; the LLM from the
  same flags and `VTS_LLM_*` variables as `vts persona`. Scripted runs
  (`--hear` files, then `--say` lines; an empty `--say` or a missing file
  is refused up front) end after the last reply, and exit non-zero when a
  turn failed (the LLM, the voice), a file gave no turn or a turn went
  unanswered (the timeline and the report are written first); files are
  heard half-duplex, or full-duplex with `--barge-after` (a file has no
  echo, and the barge-in file is heard while she speaks); a sound device
  that breaks is opened again. `--timeline` logs every 10 ms the position
  heard, the phase, the turn, the lip-sync frame's opening, the puppet's
  mouth (the project's model driven as the companion drives it), the
  vowel, the expression and the cues; `--report` writes per turn what was
  heard and its CER (against `FILE.txt` beside `FILE.wav`; each turn
  matched to its source by its text), the reply, the latencies from the
  end of speech, the mouth against the audio (7), and the cues of that
  turn (by the turn each cue is for).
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
- Tests: the playout (positions, the clock with a delay, a partial block
  heard before the next, silence, the cut and its fade at two rates, a
  hold and its fades, a hold with nothing playing), the resampler (a
  tone, every source sample taken once, blocks whose closed-form count
  rounds the other way), the output's format choice and full-scale clamp,
  the file sink (real time, a WAV, a full disk), the lip-sync on synthetic vowels
  (formants found, each vowel's pose, silence, loudness, opening faster
  than closing, pieces as the whole), the cues and their cut, their turns,
  the last face kept when old cues are dropped, the cache text and saves
  at once, the voice's cache key (the embedding counts); the conductor
  step by step with a manual clock (the first sentence
  spoken while the LLM writes, audio out of order kept in order, cues at
  the sentences, latencies, the subtitle as heard, history; barge-in
  cutting audio, cues, LLM and voice with the history up to the cut; a
  sentence cut halfway; a stop before anything is heard; a failed request;
  the LLM failing midway; no voice (its expression shown and kept, its
  pauses not waited for); a voice that fails to load; a pause; the user's
  language; sentences joined by their letters; pieces off the frame grid;
  a reply that is only a marker; a hold and the turn that cuts it; a cut's
  rest tagged with its turn; a slow voice held back); the threads with a
  fake LLM, a fake voice and a silent real-time output (order and
  latencies, barge-in stopping the audio, the LLM and the voice, a stop
  from another thread, no LLM, a voice replaced mid-reply, a voice
  replaced while it loads, a vowel measurement stopped by the shutdown and
  by a new voice, a voice not measured getting the default templates); the
  sample project opened; the ears' bridge with synthetic listener events
  (a turn heard becomes a user turn timed from the end of speech,
  half-duplex deaf only while she speaks, speaking pausing her with
  headphones and a turn heard cutting her, a cough while she thinks or
  over her letting her answer whole, a Japanese turn switching her
  language, coughs, unsure and failed transcriptions answering their
  turns, a late verdict not ending the speech under way, a turn heard
  after muting dropped, a missing model failing to load, a load that
  panics failing, auto on the CPU taking whisper-small); with
  `VTS_TEST_EARS=1`, whisper-small hearing a real clip through `Ears` and
  the reply following, and ears stopped mid-turn letting the conversation
  go idle; with the sample audio present,
  the lip-sync on real sentences (and plots); with `VTS_TEST_VOICE=1`, the real voice
  holding the five vowels in Korean and Japanese (4.2); with
  `VTS_TEST_LIVE=1`, the end-to-end run (7); with `VTS_TEST_AUDIO=1`, 0.3 s
  of a quiet tone on the default sound device (on the laptop: PipeWire
  through ALSA, opened at 24 kHz stereo f32; first heard 46 ms after the
  push, the whole tone heard 351 ms after it). That check found the clock
  stuck short of the end: silent blocks stamped with the device's delay
  put the last samples back in time, so a reply would never have ended on
  a sound device; a silent block now leaves the last stamp alone.

## 9. Deferred

- Echo cancellation: in half-duplex the recogniser is deaf while she
  speaks, and only headphones allow barge-in by voice; nothing subtracts
  her audio from the microphone yet (stt.md, "Echo").
- An end-of-turn judgement from the text: a pause mid-sentence ends the
  turn (600 ms), and words after it while she thinks cancel the reply and
  join the phrases, which costs the LLM's work so far (a cough only holds
  it, 3).
- A web build: the browser needs a fetch LLM transport (persona.md 6), an
  AudioWorklet output and the voice in wasm or on a server.
- Streaming TTS across sentences (one prompt per reply instead of per
  sentence) and a voice that runs ahead in parallel with the LLM's
  prefill; the recommended setup (an 8B LLM under llama.cpp) measured with
  spoken turns, and a small LLM under llama.cpp beside the GPU voice.
- Underruns are measured (gaps) but not hidden beyond holding a sentence's
  start: no time-stretching, and a slow voice still stops between
  sentences while the next one's prefill runs.
- Long-term memory and summaries (persona.md 6); the history keeps an
  interrupted reply's text but not that it was interrupted.
- Calibration per speaking rate and a check of the measured templates
  against more voices (a man's voice, a child's); the default templates
  are one voice's. The measurement runs while the conversation is idle
  and the user silent, so short scripted runs never finish it (each
  starts over).
- A cancelled LLM thread waiting for a slow first token lingers until it
  comes or the stream's idle timeout (60 s in the companion), and the
  client retries 429 and 5xx answers without looking at the cancel
  (vts-persona's `Client::send`). Against a server with one slot
  (llama.cpp `-np 1`) the next turn queues behind the cancelled request's
  prefill: barge-in waits for it. An abortable transport (the conductor
  closing the connection) would end both.
- The GPU's auto choice is check-then-load in each loader: the voice (TTS
  thread) and Whisper (ears thread) read the free memory on their own and
  can both pass on an 8 GB card, then both load (out of memory). Each
  check also makes a CUDA context (about 0.2 to 0.35 GB) just to ask;
  Metal reports no free memory, so auto takes it unchecked; the codec's
  encoder that `Speaker::prepare` loads (about 0.2 GB) is not counted. A
  shared GPU budget, or loads one after another, would close it
  (vts-voice and vts-stt own the checks).
- Half-duplex is deaf for the whole `Speaking` phase, including the gaps
  of a slow LLM or voice (57 to 59 s of them in setup B): only the key
  stops her then. The gate also lags her sound by the 5 ms tick and the
  ears' 10 ms poll (the VAD's 60 ms onset covers it), and a file with a
  pause longer than the end-of-turn silence inside it is two turns, the
  second of which half-duplex can drop while she answers the first.
- The vowel measurement can start in the leading silence of a spoken
  turn (idle until the VAD's onset) and take up to one prefill from
  Whisper before it gives way. `NOISY_CROSSINGS` (0.22) is a share of the
  samples tuned at 24 kHz.
- The internal channels and the playout and cue queues are unbounded:
  bounded in practice by `max_reply_tokens` (300), but continuous noise
  under a slow CPU transcriber queues Whisper jobs without back-pressure
  (vts-stt).
- In vts-stt (its owner's): a panic while transcribing leaves the
  utterance unanswered (`transcribing` stays up, and with it the hold and
  the hearing flag, until a stop or a new turn); a push-to-talk release
  inside the 300 ms echo tail (only right after switching from
  half-duplex while she spoke) is dropped as muted.
