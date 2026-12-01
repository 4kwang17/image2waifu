# The app: projects, the creation wizard and the web player

Status: v1. `vts-project` implements character projects (section 2);
`vts-studio` implements the creation wizard on the desktop (section 3) next
to the viewer and the desktop companion (`docs/design/rig.md` section 5), and
runs as the player in the browser (section 4). Every step of the wizard
runs: the persona step drafts and edits the card with vts-persona, the voice
step designs and plays the voice with vts-voice. `vts project` drives the
same stages from the command line (2.6).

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
  companion mode. In the browser: the player only (a model by URL, file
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
the project recorded (2.4). A `Layout` holds only the paths and writes a
stage's files, so a background job can write them; the UI thread then
records the fingerprints the job returns (`ProjectDir::record`). Every
`project.json`, model, card and profile write goes through a temporary
file and a rename. Imports are `import_layers`: See-through output (the
folder itself, or the newest folder directly inside it that holds
`face.png` and `eyewhite.png`, as See-through writes
`<save_dir>/<picture name>/`), mapped as `vts layers from-seethrough` does,
or else a layer set taken as it is.

### 2.2 `project.json`

```jsonc
{
  "format": "vts-project", "version": 1, "name": "Mika",
  "picture": "picture.png",
  "settings": {
    "layers": { "width": 1100, "source": "/path/of/the/last/import" },
    "rig": { "name": "Mika", "texture_scale": 1.0, "check_folds": true }
  },
  "stages": {
    "layers": {
      "output": { "fingerprints": { "files": "<sha256>" }, "at": 1796114967, "note": "imported from ..." },
      "built_from": { "picture.files": "<sha256>" },
      "approved": { "output": { "files": "<sha256>" }, "at": 1796114970 },
      "history": [ { "at": 1796114967, "kind": "ran", "note": "..." }, { "at": 1796114970, "kind": "approved" } ]
    }
  }
}
```

Unknown fields are refused; a file of another format or version says so
rather than naming its first unknown field (as `vts-model` does). The
picture's name must be `picture.<ext>`, so a project file cannot point
outside its folder. Times are Unix seconds (`format_time` shows them in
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
- *approved*: the approval's fingerprints are the result's;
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
current inputs; files that are gone make the stage pending.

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

The pure logic (every rule above, JSON round trips and refusals, time
formatting) and the folder (create and open, pictures by type, layers and
model written and reloaded, `sync` with edited, found and deleted files,
both boundaries, settings, imports of a layer set and of See-through output
one folder down; with the real See-through output for the sample
character present, its mapping), and the voice clip written, fingerprinted
and removed with its profile.

`vts project` (crates/vts-cli/src/project.rs) drives a project from the
command line and prints every stage's status after each command: `new DIR
NAME`, `status`, `picture DIR IMAGE`, `layers DIR SOURCE [--width]`, `rig`,
`persona DIR [--card FILE | endpoint flags] [--lang]` (a draft takes the
feedback left since the last one as part of the vibe), `voice DIR [--seed
N] [--text SAMPLE] [--base 0.6b|1.7b]`, `approve DIR STAGE` and `feedback
DIR STAGE TEXT`. The `project` example in vts-project does the first
seven for development runs.

## 3. The creation wizard (`vts-studio`, native)

### 3.1 Layout and flow

A step bar (Picture › Layers › Rig › Persona › Voice › Finish, each with a
dot in its status colour: grey pending, blue ready, green approved, orange
stale), the step's result in the middle, its controls on the right (the
status chip, when and how the result was made, why it is stale, the
stage's adjustments, Approve or "Keep as it is", feedback and history),
and a status bar (the running job with its elapsed time, last progress line
and Stop; else the last message; the project's folder). Approving moves on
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
  (`vtuber-studio/wizard.json` in the platform's configuration folder, or
  the file `VTS_STUDIO_CONFIG` names), never in the project, so a project
  folder from someone else cannot bring a command along. Nothing runs
  until the user has set one and presses Run.
- It runs through the system shell (`sh -c`, `cmd /C` on Windows) in the
  project folder, with `{picture}` replaced by the picture's path and
  `{out}` by `<project>/seethrough`, each already quoted for the shell (no
  quotes around them); `VTS_PICTURE` and `VTS_OUT` hold the same paths. Its
  output lines show in the status bar (the last redraw of a progress bar
  line only). Stop ends its whole process group (Unix; `taskkill /T` on
  Windows).
- When it exits with status 0, the See-through output in `{out}` (or one
  folder inside it) is imported as in 2.1; "Import again" later re-maps it
  without running the command.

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
variable's key is used. Requests use vts-persona's `UreqTransport` with a
20-minute request and 5-minute stream timeout (a local model reading a
picture on a CPU is slow).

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

Jobs (progress, a panic as an error, stop), the command (quoting, the
environment, the working folder, progress lines, failure, stop), settings,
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
card; a draft still breaking rules after the repairs opened unsaved. With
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
- **Models**: `?model=<url>` is fetched at start (relative to the page); a
  failed fetch shows "the server answered 404 …" in the side panel. "Open…"
  shows the browser's file picker (an `<input type=file>` clicked from the
  button's frame, within the browser's user-activation window); dropped
  files are read with `bytes_async`. All three load with
  `Model::from_slice`, and the page's title follows the model.
- **Panics**: `WebRunner::new` installs eframe's panic hook, which logs the
  message and the stack with `console.error` (what `console_error_panic_hook`
  would do, so that crate is not added: it would log each panic twice); a
  hook after it also puts the message in the page's status line, since the
  canvas stops drawing.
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

## 5. Deferred

- Talking to the character: the chat runtime (vts-persona's `chat`) with
  the voice streamed as it is generated and lip-sync driving the puppet,
  in the viewer and companion mode.
- Playing a take while it is generated (the pieces already arrive every
  0.32 s); designing several candidate voices side by side.
- Downloading missing checkpoints from the wizard.
- The layer split on candle, replacing the command of 3.3; then the
  picture → layers step runs in the app, with progress.
- Layer editing in the wizard (repaint a layer, move a role), beyond
  re-importing a retouched folder; the rig's per-part adjustments once the
  rigger exposes them in `vts_rig::Options`.
- The web player loading a project's model from a project folder, and a
  web build of the wizard (the pure `vts-project` logic already builds for
  wasm; files would come from the browser's file system access).
- Local time in the history (the pure crate shows UTC).
