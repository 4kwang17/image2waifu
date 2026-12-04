# The app: projects, the creation wizard and the web player

Status: v1. `vts-project` implements character projects (section 2);
`vts-studio` implements the creation wizard on the desktop (section 3) next
to the viewer and the desktop companion (`docs/design/rig.md` section 5), and
runs as the player in the browser (section 4). Every step of the wizard
runs: the persona step drafts and edits the card with vts-persona, the voice
step designs and plays the voice with vts-voice. `vts project` drives the
same stages from the command line (2.6). The same projects are made and
talked to in the browser by `vts-web` (`docs/design/web.md`), which embeds
the player (4.4).

## 1. Overview

```
picture ──► layers ──► rig ──► (viewer, companion, web player)
   └──────► persona ──► voice
```

Every stage shows its result and waits for the user's check before the
stages built from it run. The user approves a result, adjusts the stage's
settings and redoes it, or leaves feedback for its next run. A redo runs
only that stage; the project then marks every stage built from it stale,
and the user redoes those or keeps them as they are.

- `vts-project`: the character project folder and its `project.json`. The
  status logic is pure (no files, no clock; it builds for `wasm32`); the
  folder I/O is a native-only layer above it.
- `vts-studio`: one eframe app. Natively: the wizard, the viewer and
  companion mode, where the character talks (section 5). In the browser: the player only (a model by URL, file
  picker or drop; idle motion, follow-mouse gaze, expressions, the
  lip-sync test). The wizard is behind `cfg(not(target_arch = "wasm32"))`.

## 2. Character projects (`vts-project`)

### 2.1 Folder

```
<project>/
  project.json            results, approvals, history, settings (2.2)
  picture.png             the source picture (.png, .jpg, .jpeg or .webp)
  layers/                 the layer set: <role>.png, preview.png, mapping.json
  model.vts.json          the rigged model
  model.rig.json          the rig report
  persona.json            the character card (vts-persona's format)
  voice-description.txt   the persona's voice description
  voice.json              the voice profile (vts-voice's format)
  voice.wav               its reference clip (24 kHz): the voice itself
  seethrough/             what the layer split command wrote (3.3)
```

`ProjectDir::create` makes a project in an empty or new folder; `open`
reads `project.json`; `sync` then compares every stage's files with what
the project recorded (2.4). A `Layout` holds only the paths, so a
background job can read a stage's files. A new result is made anywhere as
a `Staged`: the stage's files in memory (the layers encoded as PNG byte
for byte as `LayerSet::save_dir` writes them) and their fingerprints,
nothing written. `ProjectDir::commit` then checks that the stage may run
(2.3) and that its inputs are still the ones the result was made from
(`Staged::made_from`, noted when its job started), and only then writes
the files and records them. A result the project refuses never touches
the folder, so files on disk are always what `project.json` records; the
`set_*` methods stage and commit at once. Every change to `project.json`
is made on a copy and kept only once it is saved.

Every write goes through a new temporary file beside its target (a unique
name, created only where nothing has that name, so a link planted there
is never followed), flushed to the disk, renamed over the target (which
replaces a link rather than following it), and the folder flushed too.
A project folder may come from someone else, so it is not trusted: `open`
refuses one with a symbolic link in place of any of its files or folders
(or inside `layers/` and `seethrough/`), and a `project.json` over 16 MB.
Before each save `project.json` is checked to be what this program last
read or wrote: another program's save (`vts project` while the wizard has
the project open) is refused rather than overwritten (`DirError::Changed`;
the wizard then reads the project again).

Imports are `import_layers`: See-through output (the
folder itself, or the newest folder directly inside it that holds
`face.png` and `eyewhite.png`, as See-through writes
`<save_dir>/<picture name>/`), mapped as `vts layers from-seethrough` does,
or else a layer set taken as it is. The folder is kept in the settings
(`Layout::source_text`) relative to the project when it is inside it
(`seethrough/mika`), so the project can move or be copied, else as an
absolute path; "import again" resolves it against the project folder and
refuses a relative one that climbs out of it (`ProjectDir::layer_source`).
History notes name a picture or folder from outside the project by its
name only, not its path on this machine.

### 2.2 `project.json`

```jsonc
{
  "format": "vts-project", "version": 1, "name": "Mika",
  "picture": "picture.png",
  "settings": {
    "layers": { "width": 1100, "source": "seethrough/mika" },
    "rig": { "name": "Mika", "texture_scale": 1.0, "check_folds": true }
  },
  "stages": {
    "layers": {
      "output": { "fingerprints": { "files": "<sha256>" }, "at": 1796114967, "note": "imported from ..." },
      "built_from": { "picture.files": "<sha256>" },
      "approved": { "output": { "files": "<sha256>" }, "built_from": { "picture.files": "<sha256>" }, "at": 1796114970 },
      "history": [ { "at": 1796114967, "kind": "ran", "note": "..." }, { "at": 1796114970, "kind": "approved" } ]
    }
  }
}
```

Unknown fields are refused; a file of another format or version (any
`version` that is not the number 1) says so rather than naming its first
unknown field (as `vts-model` does). The picture's name must be
`picture.<ext>`, so a project file cannot point outside its folder, and a
picture result needs one. An approval keeps the inputs it was given for
(`built_from`); one written before it did is read as given for the
stage's `built_from` at the time. Times are Unix seconds (`format_time` shows them in
UTC: the pure crate has no time zone database).

### 2.3 Stages, inputs and statuses

| stage | outputs | reads |
|---|---|---|
| picture | `files` | — |
| layers | `files` (the `<role>.png` files) | `picture.files` |
| rig | `files` (`model.vts.json`) | `layers.files` |
| persona | `files` (`persona.json`), `voice_description` | `picture.files` |
| voice | `files` (`voice.json` and `voice.wav`) | `persona.voice_description` |

A fingerprint is the SHA-256 of a stage's files (the layers: of each role
file's name and bytes, length-prefixed, in name order; not of the preview
or mapping, which follow from them). The voice reads only the persona's
voice description, so a card redrafted with the same description keeps
its voice.

The **status** is derived, never stored, so it cannot disagree with the
fingerprints:

- *pending*: no result;
- *stale*: a result, but an input's current fingerprint is not the one it
  was built from (`built_from`), or an input stage is pending or stale
  itself, so a change reaches every stage downstream;
- *approved*: the approval's fingerprints are the result's, and it was
  given for the inputs the result is built from (so identical files from
  other inputs, a re-import of an old folder after a new picture, wait for
  a check, as do files put back while an input waits for its own);
- *ready*: a result waiting for the user's check.

Rules: a stage runs (`record_output`) only when every stage it reads is
approved, so nothing is built on a result nobody checked; a redo that
produces identical files keeps its approval and everything after it (the
rigger and the layer writer are byte-stable); approving a stale result
"keeps" it, taking it as built from the current inputs (history kind
`kept`, with the reasons). `next_stage` is the first stage not approved:
where the wizard opens.

### 2.4 Feedback, history and files changed by hand

Each stage keeps a history: `ran`, `approved`, `kept`, `feedback`,
`cleared` and `changed_on_disk`, each with a time and a note. Feedback is
free text; `pending_feedback` gives what was said since the stage last ran,
for its next run (the persona's LLM, the voice design).

`sync` notices files changed outside the app: a layer retouched in an image
editor is a new result waiting for a check (it keeps `built_from`, so the
rig becomes stale); a file found where there was no result (a
`persona.json` written by the vts-persona CLI) is taken as built from the
current inputs; files that are gone make the stage pending; a picture
renamed to another type with the same bytes is found under its new name.
`fix_voice_description` keeps `voice-description.txt` the card's own: a
card whose voice was edited by hand (vts-project does not read cards; the
wizard and `vts project` pass `Card::voice.instruction()` after `sync`)
rewrites the description and records the change, so the voice becomes
stale as it should.

### 2.5 The persona and voice boundaries

What the two stages read and write, so vts-persona and vts-voice plug in
without the project knowing their formats:

- `ProjectDir::persona_input()` → `PersonaInput { picture, name, feedback }`
  (an error until the picture is approved); `set_persona(PersonaOutput {
  card, voice_description })` writes `persona.json` (the card's bytes) and
  `voice-description.txt` (vts-persona's `Card::voice.instruction()`).
- `ProjectDir::voice_input()` → `VoiceInput { voice_description, card,
  feedback }` (an error until the persona is approved);
  `set_voice(VoiceOutput { profile, clip })` writes `voice.json` and the
  clip as `voice.wav` (`VOICE_CLIP`, the name the profile gives it), and
  fingerprints both: a clip re-recorded by hand is a new voice to check.

### 2.6 Tests

The pure logic (every rule above, approvals tied to their inputs and old
ones upgraded, JSON round trips and refusals, time formatting) and the
folder (create and open, pictures by type and renamed, layers and model
written and reloaded, the layers byte for byte as a layer set saves them,
`sync` with edited, found and deleted files, both boundaries, settings,
imports of a layer set and of See-through output one folder down; with the
real See-through output for the sample character present, its mapping),
the voice clip written, fingerprinted and removed with its profile, a
refused result leaving the folder as it was, a planted temporary-file
link not followed, links refused, another program's save not
overwritten, layer sources kept relative and resolved, the description
following a hand-edited card, and an oversized `project.json` refused.

`vts project` (crates/vts-cli/src/project.rs) drives a project from the
command line and prints every stage's status after each command: `new DIR
NAME`, `status`, `picture DIR IMAGE`, `layers DIR SOURCE [--width]`, `rig`,
`persona DIR [--card FILE | endpoint flags] [--lang]` (a draft takes the
feedback left since the last one as part of the vibe), `voice DIR [--seed
N] [--text SAMPLE] [--base 0.6b|1.7b]` (the feedback left on the last
voice is added to the description, as in the wizard; the voice is
designed into a folder of its own inside the project and written in only
once both files are made, so a failure on the way leaves the approved
voice), `approve DIR STAGE` and `feedback DIR STAGE TEXT`. A picture is
decoded before it is taken; `--width` is at least 1. The `project`
example in vts-project does all but the persona and the voice, for
development runs.

## 3. The creation wizard (`vts-studio`, native)

### 3.1 Layout and flow

A step bar (Picture › Layers › Rig › Persona › Voice › Finish, each with a
dot in its status colour: grey pending, blue ready, green approved, orange
stale), the step's result in the middle, its controls on the right (the
status chip, when and how the result was made, why it is stale, the
stage's adjustments, Approve or "Keep as it is", feedback and history;
the panel keeps its width, a row wider than it scrolls sideways), and a
status bar (the running job with its elapsed time, Stop and its last
progress line; else the last message, cleared by the next thing the user
does; the project's folder; long lines cut, whole on hover). Approving moves on
to the next stage not approved. The start screen creates a project (a
name, which may be Korean or Japanese, and a parent folder; the project
goes in a folder named after it) or opens one (dialog, recent projects,
or a project folder dropped on the window). "Create a character…" in the
viewer's side panel opens the wizard; "Viewer" goes back with the project
still open.

Long work runs on a job thread (`wizard::jobs`): decoding the picture,
importing and mapping layers, the layer split command, rigging, loading a
step's result; one job at a time. The UI polls it each frame; a job that
panics comes back as an error; errors show in the status bar and never
end the app. Panels do not act directly: they push `Intent`s that the
wizard carries out after drawing.

A job never writes into the project: it makes a `Staged` result (2.1),
which the UI thread commits when the job is done, against the inputs the
job started from. While a job runs, nothing else changes the project
(saving the card, approving, saving feedback wait for it: feedback saved
during a run would count as answered by a run that never saw it). Stop
asks a job to stop; a request to the LLM server (a draft, a rewrite,
listing models), which cannot be interrupted, is given up at once and its
answer ignored. Closing the project stops its job the same way: nothing
it makes is written, and no project opens until a job holding a model or
a command has ended. When the app exits, the running job is stopped and
waited for a few seconds, a layer split command with its process group.
A job that ends while the viewer shows is applied when the wizard shows
again (nothing was written before; one still unapplied when the app
closes is lost, never half-written). A step whose files changed on disk since `project.json` recorded them
(retouched while the wizard is open) is loaded once and the change taken
in as on opening (`sync`, "Changed outside the app: …"); a view that
fails to load is not retried until its files change, without keeping the
other views of its step from loading.

### 3.2 Steps

- **Picture**: choose (dialog, or drop a PNG, JPEG or WebP) — the picture is
  decoded first, so a file that is not one is refused — and see it with its
  size and file size; a warning under 512 px; which later stages a new
  picture would make stale.
- **Layers**: import See-through output or a layer folder (dialog or drop;
  the canvas width for See-through mapping), import again from the last
  source, or run the layer split command (3.3). The composite of the
  visible layers is drawn over a checkerboard by stacking the layers'
  textures (premultiplied, at most 1024 px, scaled after premultiplying so
  transparent pixels do not darken the edges); each layer has a thumbnail
  cropped to its painted pixels on a light tile and a visibility box (a
  view setting only). The mapping's notes (`mapping.json`: dropped,
  cleaned, skipped, merged tags) and missing required roles are listed.
  "Import again" reads the folder the settings keep, resolved against the
  project (2.1), and says so when it is gone.
- **Rig**: the rigger's options (`vts_rig::Options`: model name, texture
  scale 0.25–1, the fold check) as drafts applied by "Rig the layers" /
  "Redo the rig", which reruns the rig only, on a job, and keeps the
  settings it used in the project. The model is loaded into the viewer's
  `Studio` and drawn by the same paint callback: it cycles the check poses
  of `vts render --sheet` (1.6 s each, eased in and out over 0.35 s, the
  poses the model lacks parameters for left out; idle off), or holds one,
  or runs idle motion. The report (`model.rig.json`): warnings and folds
  first, then what was left out and the measurements.
- **Persona**: the LLM server (3.4), then *Draft*: the name, a vibe in the
  user's words and the usual language (Korean or Japanese) as hints; the
  picture and the feedback left since the last draft go with them
  (`vts_persona::draft`, on a job). The card appears in the editor
  (`wizard::card`) beside the picture: every field laid out by the card's
  own schema (`card_schema`): one-line and multi-line text, choices
  (반말 / 존댓말, です・ます / タメ口, the default expression), lists with
  their counts and add/remove, the usual language; the rules the card
  breaks show under their fields and as a count per section, and "Save
  edits" is enabled only for a card that follows them (the save is a new
  result, "edited in the wizard"). *Rewrite one part*: a section or field
  (each field's ✎ picks it) and what should change; `vts_persona::refine`
  rewrites only that part on a job (the picture goes along for the
  appearance). A draft that still breaks rules after the repairs is not
  written: it opens in the editor as an unsaved draft to finish by hand.
  Drafting waits until edits to the saved card are saved or discarded; a
  new card that arrives while the editor holds edits (made during the
  job) is saved, and the edits stay in the editor until saved (replacing
  it) or discarded (showing it). The rewrite request is cleared once its
  rewrite is saved.
- **Voice**: the persona's voice description (read-only, with a link to
  the persona), the sample sentence (by default the card's first example
  line in its language), the language, a seed ("another" steps it) and the
  Base model the voice will be spoken by (0.6B or 1.7B). *Design* runs on a
  job: Qwen3-TTS 1.7B VoiceDesign speaks the sample (the progress line
  counts the seconds of audio; Stop ends generation), the designer is
  dropped, and the Base model prepares the voice (speaker embedding and
  the clip's codec frames); `voice.json` and `voice.wav` are written. The
  middle shows the clip as a waveform with Play / Stop and a playhead, its
  transcript, seed and the models it is ready for, and *Say something in
  this voice*: a line (by default the card's first example in the other
  language) said by the Base model in the stored voice, streamed in 0.32 s
  pieces for the progress line and played when done; each take is listed
  with its own player. Saying never changes the voice: a model it was not
  prepared for prepares it in memory only. Feedback on the voice is added
  to the description for the next design (in English, for the model).
  The Base model stays loaded between takes (`work::VoiceCache`, one model
  at a time; designing drops it first, so the 1.7B designer and a Base
  model never share memory). Checkpoints missing from the Hugging Face
  cache are named with the `hf download` command that fetches them.
  *Runs on* chooses the device: auto (named after the GPU it finds, in a
  build with `--features cuda`), the CPU or the GPU; the choice is kept in
  the user's settings (`voice_device` in `wizard.json`), a changed choice
  reloads the Base model there, and each job's progress line says where it
  runs (`docs/design/voice.md`, GPU).
- **Finish**: every stage's status and time, "Save project" (it is also
  saved after every change), and the model opened in the viewer or in
  companion mode; the puppet in idle motion beside it.

### 3.3 The layer split command (temporary bridge)

The layer split runs in Python (See-through) until it is ported to
candle. Until then the wizard can run a command the user sets up:

- The command line is kept in the user's own settings
  (`image2waifu/wizard.json` in the platform's configuration folder, or
  the file `VTS_STUDIO_CONFIG` names), never in the project, so a project
  folder from someone else cannot bring a command along. Nothing runs
  until the user has set one and presses Run.
- It runs through the system shell (`sh -c`; `cmd /D /S /C` on Windows,
  the line passed as it is) in the project folder, with `{picture}`
  replaced by the picture's path and `{out}` by `<project>/seethrough`
  (both absolute), in one pass over the line, so a folder named `{out}` or
  holding `'` or `$(…)` stays a name. With `sh` each path is single-quoted
  (no quotes around the placeholders); `cmd` expands `%VAR%` even inside
  quotes and has no quoting a path can be trusted to, so there they become
  `"%VTS_PICTURE%"` and `"%VTS_OUT%"`. `VTS_PICTURE` and `VTS_OUT` hold the
  paths in both. Its output shows in the status bar line by line, a line
  ending at `\n` or at a progress bar's `\r` redraw (cut at 4 kB; bytes
  that are not UTF-8 replaced; read to the end whatever it holds). Stop
  ends its whole process group: SIGTERM, 2 s for it to end, then SIGKILL
  (`taskkill /T /F` on Windows); processes it leaves running after it
  exits are stopped 2 s later, and the app's exit stops it too.
- When it exits with status 0, the See-through output in `{out}` (or one
  folder inside it) is imported as in 2.1, if this run wrote it (an older
  run's output left there is not taken for a new one); "Import again"
  later re-maps it without running the command.

With See-through checked out in `~/see-through` and its environment in
`.venv`, on an 8 GB GPU:

```
cd ~/see-through && .venv/bin/python inference/scripts/inference_psd_quantized.py --srcp {picture} --save_dir {out}
```

### 3.4 The LLM server, keys and audio

The persona step's server (address, model, the environment variable that
holds the API key) is kept in the user's settings (`wizard.json`, 3.3),
never in the project. Presets fill the address and key variable of
Ollama, LM Studio, llama.cpp, vLLM, OpenRouter, OpenAI and Gemini; "List
models" asks the server (`GET /models`) and picks the first model if none
is set. A key typed into the step is kept in memory for the session only
(it prints as `***` and is never written); without one, the named
variable's key is used. A typed key goes only to the server (host and
port) it was first used or saved with; another address needs "Save
settings" first. No key is sent over plain http beyond this machine and
the local network (loopback, private and link-local addresses, `.local`
names). "Key variable" must name a variable (letters, digits, `_`, at
most 64): a key pasted there is refused rather than saved. Requests use
vts-persona's `UreqTransport` with a 20-minute request and 5-minute
stream timeout (a local model reading a picture on a CPU is slow).

`wizard.json` is written through a temporary file and, on Unix, readable
by its owner only (it holds a command the wizard runs). A file that does
not parse (a hand edit gone wrong) is left alone: the session runs on
defaults, saves nothing, and says so in the status bar.

Clips play through rodio on cpal (ALSA, which PipeWire and PulseAudio
serve on Linux; CoreAudio; WASAPI). The output opens on the first play,
so the wizard starts on machines without sound; a missing device is a
message, not a crash. Checked on the development laptop: the test tone ran
as a "PipeWire ALSA" stream on the default sink (`wpctl status`). The
test suite plays nothing unless `VTS_TEST_AUDIO=1`.

### 3.5 Command line and screenshots

`vts-studio --wizard` starts on the start screen; `--project DIR [--step
picture|layers|rig|persona|voice|finish]` opens a project at a step
(default: its first stage not approved). With `--screenshot`, frames
while the wizard has a job running (loading the step's result) do not
count, so the capture shows the result rather than a spinner; after 600 s
of that, they stop counting as progress for the watchdog, so a load that
never ends fails the run.

### 3.6 Tests

Jobs (progress, a panic as an error, stop), the command (quoting, a
folder name that cannot inject a command, absolute paths, the
environment, the working folder, progress lines while a bar redraws, any
bytes, failure, stop of a group that ignores SIGTERM, leftovers stopped),
settings (a broken file left alone, owner-only),
images (premultiplied scaling, content crops), the check pose cycle, the
report and mapping readers, the flags; and the wizard driven headlessly
through the whole app (`egui_kittest` on wgpu): the start screen creating
a project, a picture and a layer set dropped and recorded, the approval
moving on, a hidden layer, feedback saved, a new picture making the layers
stale; with the real layer set present, rigging on a job, the puppet drawn,
the approval and the hand-over to the viewer; with See-through's real
output present, the layer split command (a stand-in that copies it) run
from the layers step and mapped. The persona step against a mock
OpenAI-compatible server on a local port: the models listed and the
settings saved without the key, a draft from the picture and the vibe,
a broken edit refused and a good one saved, one field rewritten with the
rest kept, the approval, and the voice step's sentences filled from the
card; a draft still breaking rules after the repairs opened unsaved. Jobs and
the project: saving the card and feedback wait for a running voice job,
whose voice is then recorded with the files on disk matching; a layer
retouched while the wizard is open taken in once; a closed project's job
writing nothing and holding the next open; Stop giving up a draft at once
and ignoring its answer; a picture that cannot load not keeping the card
away; "Import again" from a folder inside the project; a new card keeping
unsaved edits; the app's exit stopping the layer split command; keys
bound to their server and never sent in the clear. With
a designed voice and the 0.6B Base checkpoint present, the voice step
loads the clip and says a Japanese line in the voice; with
`VTS_TEST_VOICE_DESIGN=1` it also designs a voice with the 1.7B model
(about 20 s for a 2.7 s sample on the laptop, 5.5 GB peak for the test
process). Real-sized test data goes under
`workspace/out/app/`, not the small `/tmp`.

## 4. The web build (the player)

### 4.1 Packaging

The eframe-template way, with trunk: `crates/vts-studio/index.html` (a
full-window `<canvas id="vts-studio">`, a status line that shows start
errors and panics, the theme's background so nothing flashes) and
`Trunk.toml`, which pins the tools so a build never downloads others:
wasm-bindgen must be the version of the `wasm-bindgen` crate in
`Cargo.lock` (0.2.130), and wasm-opt is binaryen's `version_133`, run at
`-O2`. The tools install per user without root:

```
cargo install --locked trunk wasm-opt
cargo install --locked wasm-bindgen-cli --version 0.2.130
cd crates/vts-studio && trunk build --release --offline   # → crates/vts-studio/dist/ (gitignored)
```

`dist/` is static files with relative URLs: serve it from anywhere (WebGPU
needs a secure context: HTTPS or localhost) and open
`index.html?model=models/mika.vts.json`. Models are never part of the
build; put them next to it on the server.

Sizes (Rust 1.99, release profile of the workspace): the cargo output is
11.8 MB; after wasm-bindgen 10.0 MB; after wasm-opt `-O2` 7.27 MB (2.80 MB
gzipped), plus 156 kB of JS glue. `-Oz` would give 7.04 MB (2.77 MB
gzipped): not worth the speed.

### 4.2 What the browser needs

- **Device**: the device descriptor is `vts_render::required_limits` on
  the web too: egui-wgpu's default asks WebGL2 for 8192 px textures, which a
  device with a smaller limit refuses. egui-wgpu tries WebGPU first and
  falls back to WebGL2.
- **sRGB**: Chrome gave an `Rgba8Unorm` framebuffer on both WebGL2 and
  WebGPU, so the blit passes texels through as natively (rig.md 5).
- **Canvas size and DPI**: eframe sizes the canvas's pixels from its CSS
  box and `devicePixelContentBoxSize`; at a device scale factor of 2 the
  canvas is 2560 × 1600 for a 1280 × 800 page and the text is sharp.
- **Models**: `?model=<url>` is fetched at start (relative to the page, or
  any URL whose server allows it: a model may live elsewhere); a failed
  fetch shows "the server answered 404 …" in the side panel. "Open…"
  shows the browser's file picker (an `<input type=file>` clicked from the
  button's frame, within the browser's user-activation window; its
  `cancel` event frees the handler a cancelled pick would leave); dropped
  files are read with `bytes_async`. All three load with
  `Model::from_slice`, and the page's title follows the model. A model
  over 256 MB is refused before it is read into the player's memory (by
  `Content-Length`, the file's size, or the fetched body's size before it
  is copied), where it would end the wasm instance, and a fetch gives up
  after 120 s. Loads are numbered as they start (a fetch when asked, a
  pick when its file is chosen, a drop when dropped) and only the last one
  started is opened: a slow `?model=` fetch does not replace a model the
  user opened since, nor clear its "Loading…".
- **GPU errors**: error scopes answer only from the event loop on the web,
  so the device's uncaptured-error handler, whose default panics and ends
  the player, is replaced by one that logs the error and shows it in the
  side panel.
- **Panics**: `WebRunner::new` installs eframe's panic hook, which logs the
  message and the stack with `console.error` (what `console_error_panic_hook`
  would do, so that crate is not added: it would log each panic twice); a
  hook after it also puts the message in the page's status line, since the
  canvas stops drawing. A page without the canvas says so there too;
  JavaScript errors show by their message.
- **Korean and Japanese text**: eframe's web runner rasterizes glyphs its
  fonts lack with the browser's canvas, so names and descriptions in either
  language draw without bundling CJK fonts.
- The wizard is native only: the web build is the player.

### 4.3 Checked in a browser

Chrome 158, driven over the DevTools protocol from a scratch script:

- Headless (`--headless=new`): WebGPU has no adapter, and Chrome falls back
  to WebGL2 on SwiftShader (`Rgba8Unorm`). Checked there: a model by
  `?model=`, by the file picker and by a drop; a missing URL's error; the
  "surprised" expression, the talk test and follow-mouse with the pointer
  at the upper left (gaze −0.92, +0.53); a device scale factor of 2. The
  console has no errors; the warnings are Chrome's (software WebGL, the
  `integrity` attribute on trunk's preload links).
- WebGPU: headless Chrome here neither composites nor reads back WebGPU
  canvases (a minimal WebGPU page's canvas is blank in its screenshot too),
  so it was checked in a window: `--enable-unsafe-webgpu
  --enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan
  --use-angle=vulkan` on the NVIDIA RTX 5070: `BrowserWebGpu`, an
  `Rgba8Unorm` framebuffer, the model drawn as on WebGL2.

### 4.4 Embed mode

`index.html?embed=1` shows only the puppet, fitted to the page, with the
gaze following the pointer: no panels, no file picker, no drops. It is for
a page of the same origin that puts the player in an `<iframe>` and drives
it, as the web app's rig and talk pages do (web.md 7). `bg=RRGGBB` sets the
colour behind the puppet and `model=<url>` the model, as without embed.

The page talks to the player with `postMessage`; the player reads a
message only from its parent window and its own origin, and ignores
anything else. Messages are plain objects with a string field `vts`:

| In | Does |
|---|---|
| `{vts: "mouth", open, form?, width?}` | holds the mouth: `open` 0..1, `form` and `width` −1..1 (default 0), clamped. `open: null`, or 0.5 s without a mouth message, lets it close and hands it back to the expressions |
| `{vts: "expression", id}` | plays an expression; `id: null` stops it |
| `{vts: "check", on}` | cycles the rig's check poses, or goes back to idle motion |
| `{vts: "idle", on}` | idle motion on or off |
| `{vts: "model", url}` | loads another model |

| Out | When |
|---|---|
| `{vts: "ready", name, expressions: [ids]}` | after each model has loaded |
| `{vts: "error", message}` | a model that did not load, an expression the model lacks, a GPU error |

The shown mouth follows the page's values with a 20 ms ease, as
`vts_live::PuppetDriver` does, and its form is laid over the expression's
so a smile keeps smiling while it talks. The message parser, the mouth
hold and the check cycle are in `embed.rs` and `poses.rs` (the check poses
are shared with the wizard's rig step); they are pure and tested natively.
`web.rs` only carries the messages.

## 5. Talking in companion mode (`vts-studio`, native)

`vts-studio --companion --project DIR` opens a character project to talk
to: its model in the transparent companion window (`docs/design/rig.md`
section 5) with the conversation's bar under it, and the conversation
itself in vts-live (`docs/design/live.md`): the reply streams from the
LLM, each sentence is spoken as soon as it is written, and the puppet's
mouth and face follow what is heard. The project is read, never written
(`vts_live::Character`: the card, the voice, the model); stages not
approved are logged, and a project without a voice talks in text.

### 5.1 The window

- **The bar** (62 points under the puppet; the companion window grows by
  it and is at least 320 points wide): ⚙ (the settings), ■ (stop, while
  she thinks or speaks), 🎤 (push-to-talk, while she listens: hold it, or
  hold F2 with the window focused, speak, let go) and the text box ("Talk
  to Luna (Enter)"); Enter sends and keeps the keyboard in the box. Under
  them the status line: a dot and listening / thinking / speaking, the
  voice when it is loading or missing, the ears (loading, "hold F2 or 🎤
  to talk", mic on, mic paused while she speaks, hearing you,
  transcribing), the last reply's time to its first
  sound, and the last problem (the LLM's error, no sound device, no
  microphone, a model not downloaded; whole on hover), or else why the
  last thing heard was not sent ("Not sent: too short to be speech").
  Problems found as the conversation opens keep the first (no sound, no
  LLM server, then what to download for speech recognition); choosing to
  listen in the settings says at once what is missing (with the error for
  an `stt_model` that is not there).
- **Talking by voice** (`vts_live::Ears`, live.md 6.3): Whisper runs on
  the CPU on the default microphone, which opens with the conversation
  when the settings say she listens and whisper-small (or the model named)
  is downloaded; otherwise the status line says what to download. A press
  of 🎤 or F2 pauses her at once; the turn heard goes through the same
  pipeline as a typed one and cuts her reply (the history keeps what was
  heard), in the language heard (her reply follows it), and the bubble
  shows it as "you: …"; a press with nothing said lets her go on
  (live.md 3).
- **The subtitle bubble** over the top of the puppet: the reply as far as
  it has been heard (all of it as text without a voice), `…` while she
  thinks; it stays 12 s after the reply ends (also a reply that started
  and ended between two frames: a finished turn counts). It takes no
  clicks, so the puppet stays draggable under it.
- **Esc** closes an open menu or list first (the right-click menu, the
  model list), then stops her while she thinks or speaks (the audio at
  once, the LLM stream and the voice; the history keeps what was heard,
  live.md 3), and closes the settings when they are open; otherwise it
  leaves companion mode as before. Leaving companion mode, however it is
  left (Esc, the menu, a screenshot's toggle), stops her, lets go of the
  push-to-talk key, mutes the microphone (nothing said in the editor is
  heard or sent, not even a turn still being transcribed) and hands the
  mouth and face back to the viewer (`LipSync::Live` is the viewer's mode
  while the conversation drives the mouth: its own lip-sync steps aside);
  coming back listens again.
- **The settings popover** (⚙, over the puppet): the LLM server as the
  wizard keeps it (address, model with "List models", key variable, or a
  key typed for the session: the rules of 3.4: never written, only to the
  server it was given for, none in the clear beyond the local network);
  "Use" talks through it from the next turn, "Save" keeps the server,
  the voice device and how she listens in the user's settings
  (`wizard.json`, 3.3: `listen`, `stt_model`), never the key and never in
  the project. The voice: where it runs (auto, the CPU, the GPU in a GPU
  build) and the Base model (0.6B or 1.7B), "Reload" loads it there (the
  old model dropped first; the reply under way stops). Listening: off,
  push-to-talk (the default), always (deaf while she speaks) or always
  with headphones (speaking interrupts her), applied at once. The
  language she speaks (한국어 / 日本語, showing the one she speaks now,
  which a spoken turn may have switched) from the next reply. A key typed
  for the session belongs to the server it is first used with ("Use" or
  "List models") or saved for; cleared, it belongs to none.

Each frame the conversation's snapshot is read (a clone under a lock), the
due cues applied to the puppet (`vts_live::PuppetDriver`) before its
update, and the conversation asks for a frame whenever its snapshot
changes. The voice plays on the default sound device (cpal, at 24 kHz when
it offers it, live.md 5); a device that fails is opened again on a thread
of its own (opening can take seconds: no frame waits for it), with a
silent output keeping the clock meanwhile; one that does not open again
leaves the silent output, tried once. Without one the replies are timed
by a silent output and shown as text with a note.

### 5.2 Command line and screenshots

`--companion --project DIR` with `--say TEXT` (repeatable: each turn after
the last reply), `--hear WAV` (repeatable: a spoken turn read from a file
through the ears, before the `--say` turns; the microphone stays closed),
`--audio-out WAV` (the voice to a file instead of the speakers),
`--voice-device auto|cpu|gpu` (this session's voice device; default the
settings') and `--listen off|ptt|continuous|headphones` (this session's
listening; default the settings'). With `--screenshot`, frames do not
count while scripted turns wait, a file is being heard, the voice loads or
she thinks, so the capture shows her speaking, the bubble and the status.

```sh
VTS_STUDIO_CONFIG=wizard.json vts-studio --companion --project workspace/out/integrate/projects/silver \
    --say "안녕!" --audio-out talk.wav --screenshot talk.png --frames 300
```

Checked on the laptop with the user's llama.cpp server (Qwen3-VL-8B on the
GPU) and the voice on the CPU: the bubble showed the first sentence
(`안녕하세요~`), the status "speaking · first sound 2.1 s", the mouth open
on the vowel, her face smiling; the WAV held the reply.

### 5.3 Tests

`egui_kittest` on wgpu with a fake LLM and a fake voice (synthetic vowels):
a typed turn answered aloud (the status, the bubble with the first sentence
and then the whole reply, the mouth opening past 0.3 while she speaks, the
record kept, the text box emptied); Esc stopping her (the record cut) and
staying in companion mode, a second Esc leaving it; F2 held pausing her
(push-to-talk is barge-in) with 🎤 shown, and let go with nothing said
(the ears' model is missing) her reply going on whole, those ears saying
so on the status line; leaving companion mode with F2 held letting go of
it and muting the microphone, coming back unmuting it; Esc closing the
model list before the settings; the settings showing the language a
spoken turn switched to, and switching back; the settings popover (with
its Listening section) saving the server, the device and the listening
mode but never the key, a typed key refused for another server and over
plain http beyond the local network, Esc closing it; the window sized for
the bar; the flags. Without a window (`Talk::with_live`): a broken sound
device opened again without a frame waiting, tried once; a reply between
two frames ending the bubble; a typed key bound by "List models", not by
a failed save, freed when cleared, and a list request that died freeing
its button; the status line keeping the first problem and showing the
notes; an empty scripted turn dropped and a file not "heard" by failed
ears. Each GPU test holds the GPU lock for its harness's whole life (its
renders and teardown too: a Vulkan loader crash was seen on a test thread
when one test's device went while another's was made). Renders go to
`workspace/out/live/kittest-talk-*.png`.

## 6. Deferred

- Talking to the character in the editor's viewer (companion mode talks,
  section 5; the web app talks in the browser, web.md 6); opening the conversation from the
  wizard's Finish step; a push-to-talk key that works while another window
  has the focus (a global hotkey: F2 works only in the companion window);
  choosing the microphone and the Whisper model in the settings (the
  default input and `stt_model` in `wizard.json` for now); a level meter.
- Playing a take while it is generated (the pieces already arrive every
  0.32 s); designing several candidate voices side by side.
- Downloading missing checkpoints from the wizard.
- The layer split on candle, replacing the command of 3.3; then the
  picture → layers step runs in the app, with progress.
- Layer editing in the wizard (repaint a layer, move a role), beyond
  re-importing a retouched folder; the rig's per-part adjustments once the
  rigger exposes them in `vts_rig::Options`.
- A wizard that runs wholly in the browser, without the local server of
  web.md (the pure `vts-project` logic already builds for wasm; the models
  would have to run there too).
- Local time in the history (the pure crate shows UTC).
- Locking a project folder between programs: a save refuses to overwrite
  another program's (2.1), but the wizard and `vts project` can still both
  run a stage at once, and the second save is the one refused.
- Schema versions beyond 1: unknown fields are refused, so a field added
  later makes older builds refuse the file; a migration path comes with
  the first version 2.
- Sizes of a shared project's other files: fingerprints and loaders read
  whole files (pictures, layers, model, voice) with the libraries' own
  limits; streaming the fingerprints would bound memory.
- Keeping view loads apart from the user's jobs: a slow load (a large
  model) holds Approve and Run until it ends.
- Opening a project off the UI thread: `sync` hashes every stage's files
  (16 ms for the 15 MB sample project with a warm cache).
- A layer split command outliving a crashed app: it runs in its own
  process group, and without `prctl(PR_SET_PDEATHSIG)` (unsafe code here)
  only a clean exit stops it.
- An absolute layer source in a copied project still names the original
  project's folder; only sources inside the project move with it.
- The Windows command path (`cmd /D /S /C` with `%VTS_PICTURE%`) is
  type-checked, not yet run on Windows.
