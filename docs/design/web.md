# The web app: creating and talking to a character in the browser

Status: v1. `vts-web` is a server that runs on the user's own machine and
shows the whole pipeline as pages in their browser: picture → layers → rig
→ persona → voice, each result checked before the next is made, then
talking to the character with text or the microphone. `vts serve` starts
it. It uses the same crates as the desktop wizard (`docs/design/app.md`)
and the same character folders, so a character made in one opens in the
other.

## 1. Why a local server

The models need the user's GPU, the files are the user's, and nothing in
the project is paid for or hosted. So the "web interface" is one program
that listens on `127.0.0.1` and opens the browser: no account, no upload,
no build step for the user beyond the one binary and the player's files.
What it adds over the desktop wizard is for a first-time user:

- one command, and the page says what to do next;
- **Setup** looks at the machine and says in plain words what each step
  still needs (the layer splitter, a language model server, the voice and
  speech recognition models, the GPU build) and how to get it;
- the language model is either one from Hugging Face that the app
  downloads and runs itself, or a server: one that answers on a usual
  local port (Ollama, LM Studio, llama.cpp, vLLM) is found and chosen
  without being asked;
- talking works in the browser, which the web player alone does not do.

```
vts serve [--port 3939] [--dir DIR] [--player DIR] [--no-open]
```

`--dir` is where characters are kept (default `~/image2waifu`, or the
folder chosen in Setup). `--player` (or `VTS_PLAYER_DIR`) is the built web
player, `crates/vts-studio/dist` (app.md 4.1); it is also looked for in
`player/` next to the binary and in a source checkout. Without it the rig
and talk pages say how to build it, and everything else works. Ports 80,
443, 8080 and 8081 are refused: other servers usually own them.

## 2. Pages

| Page | Shows |
|---|---|
| `/` | the characters, each with its five steps and which are approved; "New character" (a name and a picture) |
| `/c/<id>/<step>` | one step: its result, **Approve**, redo, and what it waits for |
| `/c/<id>/talk` | the character in the player, the conversation, a text box, hold-to-speak |
| `/setup` | what the machine has for each step, and the settings |

`/c/<id>` goes to the first step that is not approved, or to the talk page.
A character's id is a short fingerprint of its folder's path, so links
survive a restart and nothing has to be stored.

The steps are `vts-project`'s stages and statuses (app.md 2.3): a step
whose inputs are not approved yet says which one it waits for; a step
whose input changed since is marked stale and can be kept or redone.
Approving the layers starts the rig by itself.

Pages are HTML written by the server (`pages.rs`, `card_form.rs`), with
six small scripts: `app.js` (follow a running job), `rig.js` (try the
rig), `talk.js` and `mic.js` (the conversation), `setup.js` (complete the
model's name), `voice.js` (read a recording for the voice). While a model the app runs is starting, `app.js` follows
it. Everything works with
scripts off except following a job without reloading, trying the rig and
talking.

### 2.1 Look

The page is an animation studio's desk. A character is a **cut bag**: a
printed form with one row per step. An approved step gets a red **OK
stamp**, pressed when it is approved; that stamp is the one loud element.
The work lies on a **light table** with a peg bar. A problem or a stale
result is a yellow **correction slip**. Layers are shown as cels, and the
conversation as a script (speaker, line), not as chat bubbles. One system
gothic type stack that puts Korean and Japanese first; monospace only for
commands to type. No web fonts and no images of its own: the app works
offline.

## 3. The server

`http.rs` is a small HTTP/1.1 server on `std::net`: a thread per
connection (64 at most), heads up to 32 kB, bodies up to 64 MB with a
`Content-Length`, forms as `application/x-www-form-urlencoded` or
`multipart/form-data`, answers with a known length or as a stream (the
conversation). It adds no dependency and is not meant for the internet.

### 3.1 Who may ask (`guard.rs`)

The server holds the user's files and can start programs, so every request
is checked before it is routed:

- it listens on the loopback address only;
- `Host` must be `127.0.0.1:<port>` or `localhost:<port>` (a DNS name
  pointed at the machine cannot reach it);
- a request the browser marks as coming from another site is refused,
  except a plain link opened in its own tab (`Sec-Fetch-Mode: navigate`,
  `Sec-Fetch-Dest: document`, not a `POST`): so another site cannot frame
  the app, read its files or images, or send it a form;
- a `POST` must name the app's own origin in `Origin`, or, where the
  browser withholds the origin of a form, carry `Sec-Fetch-Site:
  same-origin`.

Every answer carries a Content-Security-Policy (`script-src 'self';
style-src 'self'`: no inline script or style anywhere in the pages),
`X-Content-Type-Options: nosniff`, `Cross-Origin-Resource-Policy:
same-origin`, `X-Frame-Options: SAMEORIGIN` and `Referrer-Policy:
same-origin`. The player's files get a wider policy (WebAssembly, and the
inline start-up script trunk writes). A file is served only by a fixed name
inside the character's folder (`picture`, `preview.png`, `voice.wav`, a
layer by its role name); a request never carries a path.

### 3.2 Settings (`settings.rs`)

`~/.config/image2waifu/web.json` (or `VTS_WEB_CONFIG`), written with mode
0600: the characters folder, characters opened from elsewhere, the
See-through folder, the language model server (address, model, the *name*
of the environment variable that holds a key), the voice model and device,
the speech recognition model. A first run takes the language model server
from the desktop wizard's `wizard.json` if one was chosen there.

A key is never written to `web.json`. A key pasted in Setup is saved in
`keys.env` beside it (mode 0600) as a `NAME=key` line, under the variable's
name given or `IMAGE2WAIFU_LLM_KEY`; the page never shows it again, and
"Forget the key" removes it. The key for the chosen server is the saved
one under that name, else what the environment variable of that name
holds.

### 3.3 Jobs (`jobs.rs`, `process.rs`)

A step that takes long (split, import, rig, draft, refine, voice design,
saying a line) runs as a job on its own thread. One job runs at a time:
they share the GPU. The page shows the job's label, its last progress line
and the time, asks `/job` every 0.8 s and reloads when it ends; **Stop**
asks the job to stop. The result (or what went wrong, with the cause)
shows once on the page it belongs to.

An external program (the layer split) runs without a shell, in its own
process group; its output becomes the progress line by line (a line ends
at `\n` or `\r`, so progress bars show), except library warnings. Stopping
sends `TERM` to the group, then `KILL` after 2 s. A failure quotes the
program's last 8 lines.

## 4. The steps (`stages.rs`)

Each job builds a result and commits it with the fingerprints of the
inputs it was made from, as the wizard does (app.md 2.3).

- **Picture**: the upload is decoded first (PNG, JPEG, WebP), then stored
  under a safe name.
- **Layers**: See-through, as the wizard's temporary bridge (app.md 3.3):
  `<python> inference/scripts/inference_psd_quantized.py --srcp <picture>
  --save_dir <character>/seethrough`, run in the See-through folder with
  its `.venv` if it has one. The folder is the one in Setup, or one named
  `see-through` in the home folder, where the app was started, or above
  the program. The conversation, the voice
  model and speech recognition are unloaded first: the split needs the
  GPU's memory. "I already have layers" imports a folder instead.
- **Rig**: `vts-rig` on the layer set; the page shows the model in the
  player with the check poses and each expression to try, and the rigger's
  warnings folded away.
- **Persona**: a vision model drafts the card from the picture (and an
  optional hint). The card is a form generated from the card's schema, one
  field per line of the card; a draft that still breaks the card's rules
  is kept beside the character with the broken fields marked until the
  user fixes and saves it. "Have the model rewrite a part" refines one
  part from a line of feedback.
- **Voice**: designs the voice from the card's voice description and plays
  the sample; "Say this line" tries it on any text (the last four takes
  are kept in memory); "Design another voice" takes feedback and a seed.
  "Use a recording as the voice" takes the user's own clip in place of a
  designed one: 2 to 20 seconds of one person speaking. `voice.js` decodes
  the file in the browser (whatever audio it plays), mixes it to one
  channel at 24 kHz and posts the samples, so the app reads no audio
  formats; with scripts off a WAV file is read. What the clip says is the
  text the user wrote, or what Whisper hears in it. The clip becomes the
  voice's reference (`voice.wav`) and is prepared for the Base model as a
  designed sample is.

## 5. Setup (`detect.rs`)

A look at the machine takes well under a second and is kept for 20 s:
the GPU (`nvidia-smi`) and whether this build uses it; See-through and its
Python; `GET /v1/models` on the usual local ports (Ollama 11434, LM Studio
1234, llama.cpp 8080 and 8081, vLLM 8000) and on the chosen server; which
voice and Whisper checkpoints are in the Hugging Face cache. When no
server is chosen and one answers, it is taken, with a model whose name
says it reads pictures; the home page says so once. The persona and talk
pages look again on each load while the model is not ready, so starting
the server and reloading is enough.

The model field completes from the server's models (a `<datalist>`, and
the names listed under the field to press). `setup.js` asks
`POST /setup/models` again when the address or the key being typed
changes, and fills in a model that reads pictures when the field is empty.
The typed key goes to the typed address; the saved key only to the server
it was saved for.

### 5.1 A model run on this computer (`local.rs`)

Setup's language model has two ways to run: **on this computer** or **on a
server**. A new user, with no server chosen or found, is offered the first
with the model to start with and the `llama-server` that was found
already written in. The model is chosen by the graphics card's memory, so
that the voice still fits beside it: Qwen3-VL 8B from 11 GB, 4B from 7 GB,
2B below that or on the processor.

The model is a Hugging Face repository of GGUF files (`owner/name`, or
`owner/name:quant`), or the path of a `.gguf` file (the `mmproj…gguf`
beside it is what reads pictures). The field completes from a short list
of models that read pictures and from Hugging Face's search
(`POST /setup/hf-models`, which asks `huggingface.co/api/models` for GGUF
models matching what is typed; nothing else is sent).

The app runs llama.cpp's `llama-server` itself: `-hf <repo>` (the server
downloads the model on its first start) or `-m <file>`, `--alias`,
`-ngl 99 -c 8192 --jinja`, on a free port of the loopback address. It is
started directly, never through a shell, in the app's own process group,
so stopping the app from its terminal stops the model. `llama-server` is
the one named in Setup, one on the `PATH`, or one under `llama.cpp` or
`tools/llama.cpp` in the home folder or beside a source checkout; a
release's libraries (its folder, and a `cudart…` folder beside it) are put
on the library path.

Its state is stopped, starting (with the server's last line, as download
progress), ready (it answers `/health`) or failed (with its last lines).
Saving starts it; the persona and talk pages start it when it is stopped
and no job runs, and follow it (`GET /local`, each second) until it is
ready; a draft or a rewrite waits for it inside its job. The layer split
and the voice design stop it first: they need the graphics card's memory.
Choosing a server stops it. Starting it unloads the app's own voice model
unless a conversation is using it. A start that fails for lack of
graphics memory says so in plain words before the server's last lines.

## 6. Talking (`talk.rs`, `talk.js`)

The conversation is `vts-live` (`docs/design/live.md`) with the browser as
the speaker and the face. One conversation runs at a time.

```
browser                                   server
  POST talk/say  (text)            ─────► Live: LLM stream → sentences → voice
  POST talk/hear (PCM16 recording) ─────► Whisper (CPU) → the same turn
  GET  talk/events  ◄───── SSE ────────── audio blocks, mouth, expressions, state
  postMessage → player iframe: mouth, expression
```

- **Out** (`GET /c/<id>/talk/events`, server-sent events): `hello` (sample
  rate, notes), `audio` (20 ms of PCM16 at 24 kHz in base64, the mouth
  shape for that block as `[open, form, width]`, and the expression to
  show, as the ids to try in order), `state` (listening / thinking /
  speaking, the turn's text, what has been heard of the reply so far,
  whether it was cut), `bye`. The server paces the blocks against its own
  clock, 0.12 s ahead of the page.
- **Playing**: the page plays each block with WebAudio, end to end with
  the one before (a 0.1 s lead after a silence), and sends the block's
  mouth and expression to the player at the moment the block sounds: the
  mouth follows what is heard, not what was sent.
- **In**: the text box, or hold-to-speak (the button, or the space bar
  when no field has the focus): an `AudioWorklet` records while held, the
  recording goes up as PCM16 (0.2 s to 30 s), Whisper hears it in the
  conversation's language and the text becomes the turn. Pressing also
  stops the reply (barge-in). The microphone is asked for on the first
  press; the recording is not kept.
- **Ending**: "End the conversation", leaving the page (`sendBeacon`), or
  the stream closing ends it and frees the voice model. A newer page for
  the same character takes the conversation over.

Without a language model the page says so and Start is disabled; without
the voice model replies show as text; without a Whisper model the page
offers text only and says which model to download.

## 7. The player in the pages

The rig and talk pages show the web player (app.md 4) in an `<iframe>` of
the same origin, in embed mode (app.md 4.4): only the puppet, on the light
table's colour, driven by `postMessage` (mouth, expression, check poses).
The model is the character's `model.vts.json`, served by the app.

## 8. Tests and what was checked

`cargo test -p vts-web`: the HTTP reader and writer (limits, forms,
multipart, streams), the guard (other sites, other hosts, withheld
origins), settings, jobs (one at a time, stop, a panic), external programs
(progress lines, stop, the failure's last lines), the library, the stages
on a sample layer set (import and rig for real; what counts as a
See-through checkout; nothing runs before its inputs are approved), the
card form's round trip, the
talk stream with two pages, and the routes as whole flows (create →
approve → …; a card kept to finish; Setup's validation).

In Chrome on Linux (RTX 5070 Laptop, 8 GB), with the GPU build: a
character made from an uploaded picture; the split by See-through, the
import, the rig with its check poses and expressions; the card form; a
voice line (3.2 s of speech in 1.0 s); approving each step and its stamp;
Setup finding and saving a server. The conversation was checked with a
stand-in server that streams a fixed reply (the real language model was
not running): Korean and Japanese replies spoken through the page with
the mouth and expressions moving, stopping a reply, a recording posted to
`talk/hear` and heard. Not checked yet: a persona draft and a conversation
with a real model through these pages (the same code paths as the wizard
and `vts talk`, which were), and the microphone in a person's hands.

## 9. Deferred

- Downloading missing checkpoints, and installing See-through and
  llama.cpp, from Setup (it shows the commands for now).
- The local model with the real `llama-server` was not run by the tests
  or the browser check (a stand-in program was): a first real start is
  still to be watched.
- Always-listening in the browser (hold-to-speak only); choosing the
  microphone; echo while the character speaks without headphones.
- Layer editing in the page; several voice candidates side by side.
- Other browsers than Chrome (nothing Chrome-only is used, but only Chrome
  was checked); phones on the same network (the server listens on the
  loopback address only, on purpose).
- Packaging: one download with the binary, the player's files and a
  start script, so that no Rust toolchain is needed.
- The pages are in English; Korean and Japanese text.
