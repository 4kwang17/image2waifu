# image2waifu

English | [한국어](./README.ko.md) | [日本語](./README.ja.md)

An open-source pipeline that turns **one 2D anime character picture** into a
**Korean / Japanese AI VTuber** that runs in the browser and as a desktop
companion on Windows, Ubuntu and macOS.

> Status: early prototype. Every stage runs on real pictures, in the
> creation wizard and from the command line: layer split (See-through,
> still run as an external Python command), auto-rig, persona (any
> OpenAI-compatible vision LLM) and voice (Qwen3-TTS ported to Rust). The
> rigged model plays in the desktop viewer, as a desktop companion and in
> the browser. On the desktop you can talk to the character, typed or
> spoken (Whisper ported to Rust, push-to-talk or always listening): she
> answers aloud as the reply streams, with lip-sync and expressions. The
> web app (`vts serve`) does all of it in the browser, talking included,
> and is the easiest way in. It is still built from source: nothing here
> is packaged for users yet.

## Pipeline

Every step shows its result and asks you to check and improve it before the
next one runs, so a bad automatic result is fixed where it happens instead of
being carried forward.

```
picture ──► 1. layer split ──► 2. auto-rig ──► 3. persona ──► 4. voice ──► VTuber
            diffusion model    geometry,      any LLM         TTS model    web + desktop
            (GPU, once)        no ML          (local/cloud)   (KO / JA)
            ✔ check layers     ✔ check motion ✔ edit card     ✔ pick voice
```

1. **Layer split:** split the picture into transparent, role-named layers
   (front/back hair, face, eyes, mouth, body, ...) with what each layer hides
   painted in, then crop a front-facing bust.
2. **Auto-rig:** measure the layers and build a rig: blink, gaze, lip-sync,
   head turn (about ±30°), breathing and hair physics.
3. **Persona:** a vision LLM drafts a character card from the picture: name,
   personality, and speech style for Korean (반말/존댓말, sentence endings) and
   Japanese (first-person pronoun, 語尾). Any OpenAI-compatible endpoint works:
   Ollama or LM Studio locally, or a cloud provider.
4. **Voice:** design a voice from a written description, then reuse it so the
   character sounds the same in Korean and Japanese.

Then **talk**: what you say (typed, or spoken and heard by Whisper)
goes to the LLM as the character; each sentence of the reply is spoken as
soon as it is written, the mouth follows what is heard and the face takes
the expression the reply asks for. Speaking or a key pauses her, and what
you say cuts in (a cough does not: she goes on).

A 3D VRM avatar is planned as a second avatar backend later; persona and voice
are kept separate from the avatar so either can drive them.

## Built in Rust

Everything is written in Rust: one renderer (wgpu) for the browser (WebAssembly)
and the desktop apps, and the model inference with
[candle](https://github.com/huggingface/candle). These projects are references
whose ideas we study and port, not runtime dependencies:

| Reference | What we learn from it |
|---|---|
| [See-through](https://github.com/shitagaki-lab/see-through) | single-image layer decomposition for anime characters; its released weights are used for step 1 |
| [Iki](https://github.com/zeikar/iki) | an open, web-native 2D rig format and a geometry-only auto-rigger |
| [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) | KO / JA speech, voice design, voice cloning; its released weights are used for step 4 |
| [AIRI](https://github.com/moeru-ai/airi) | an LLM-driven VTuber app: chat, speech, desktop companion; its speech pipeline, interruption and lip-sync |
| [Whisper](https://github.com/openai/whisper) | speech recognition (Korean, Japanese); its released weights hear the user |

| Crate | Role |
|---|---|
| `vts-layers` | layer sets (role-named RGBA layers on one canvas); mapping decomposition output onto roles, checked against the source picture; bust crop |
| `vts-model` | the model format: one JSON file with parts, morphs, deformers, physics and expressions; load, save, validation |
| `vts-engine` | CPU evaluation of a model: parameters, deformers, physics, idle motion, expressions, lip-sync input; native and wasm |
| `vts-rig` | auto-rigger from a layer set: meshes, atlas, deformers, motions, physics, expressions, fold check and report |
| `vts-render` | wgpu renderer for native and the browser (WebGPU, WebGL2); offscreen PNG renders |
| `vts-project` | character projects: one folder per character with each stage's result, its review status and feedback history |
| `vts-persona` | character cards (Korean and Japanese speech, voice description), an OpenAI-compatible LLM client, draft and refine, the chat language core |
| `vts-voice` | Qwen3-TTS on candle: text tokenizer, talker, speaker encoder, 12 Hz codec; voice design and reuse, streaming |
| `vts-stt` | Whisper on candle (Korean, Japanese): log-mel front end, encoder, decoder; voice activity detection, the microphone, a listener that finds turns |
| `vts-live` | the conversation: the LLM's reply spoken sentence by sentence as it streams, barge-in, lip-sync and expressions on the playback clock, speech recognition as the input |
| `vts-studio` | the creation wizard, the viewer and the desktop companion that talks (eframe); the player in the browser (WebGPU, WebGL2) |
| `vts-web` | the web app: a server on your own machine whose pages create a character step by step and talk to it; finds what the machine still needs |
| `vts` (`crates/vts-cli`) | command-line tool: `serve` (the web app), `layers`, `rig`, `render`, `persona`, `voice`, `listen`, `talk`, `project` |

Design documents: [rig](./docs/design/rig.md) (format, engine, auto-rigger,
renderer, viewer), [app](./docs/design/app.md) (projects, the wizard, the
web player, talking in the companion), [persona](./docs/design/persona.md),
[voice](./docs/design/voice.md), [stt](./docs/design/stt.md) (speech
recognition), [live](./docs/design/live.md) (the conversation) and
[web](./docs/design/web.md) (the web app).

## Try it

The easy way is the web app: one command, then everything happens in your
browser.

```sh
cargo build --release -p vts-cli                    # on an NVIDIA GPU add: --features vts-cli/cuda
(cd crates/vts-studio && trunk build --release --offline)    # once: the player the pages show
vts serve                                           # opens http://127.0.0.1:3939/
```

Give it a name and a picture, and it walks you through picture → layers →
rig → persona → voice. Each result is shown for you to approve or redo,
and then you talk to the character, typed or with the microphone. The
**Setup** page says what your machine still needs for each step (the layer
splitter, a language model, the voice models) and how to get it; a local
Ollama, LM Studio or llama.cpp server is found by itself. Everything runs
on your machine, and the server answers only to it. Details in
[web.md](./docs/design/web.md); the tools trunk needs are in
[app.md 4](./docs/design/app.md).

The desktop apps and the command line do the same, with more control:

```sh
cargo build --release -p vts-cli -p vts-studio      # vts-studio needs Rust 1.95 (eframe 0.37)
```

- **The wizard**: `vts-studio --wizard` creates a character project and walks
  through picture → layers → rig → persona → voice, each result shown for
  you to approve, adjust and redo, or leave feedback on.
  `vts-studio --project DIR [--step persona]` opens one.
- **The viewer and companion**: `vts-studio model.vts.json [--companion]`.
- **Talking to the character**: `vts-studio --companion --project DIR`
  opens the character in the transparent companion window with a text box
  under it. Type and press Enter, or hold F2 (or the 🎤 button), speak and
  let go (the press pauses her, what you say cuts in); Esc or a new turn
  stops her. ⚙ sets the LLM server (kept in your settings, never the key),
  where the voice runs and how she listens (push-to-talk, always listening
  and deaf while she speaks, or always listening with headphones so that
  speaking interrupts her). Details in
  [app.md 5](./docs/design/app.md) and [live.md](./docs/design/live.md).
- **In the browser**: `cd crates/vts-studio && trunk build --release
  --offline`, serve `dist/` and open `index.html?model=<url>` (tools and
  details in [app.md 4](./docs/design/app.md)).
- **The command line**:

```sh
vts layers from-seethrough SEE_THROUGH_OUTPUT layers/     # map See-through's output
vts rig layers/ -o mika.vts.json                          # auto-rig, with a report
vts render mika.vts.json --sheet -o sheet.png             # check poses; --motion demo -o dir/ for a GIF
export VTS_LLM_BASE_URL=http://127.0.0.1:8080/v1 VTS_LLM_MODEL=qwen3-vl-8b    # llama-server; or --base-url, --model
vts persona draft picture.png -o mika.persona.json        # a vision LLM drafts the card
vts persona refine mika.persona.json --field voice.pitch --feedback "lower"
vts persona chat mika.persona.json --lang ja
vts voice design --card mika.persona.json -o voices/mika.voice.json
vts voice say --voice voices/mika.voice.json --lang ja --text "こんにちは！" -o hello.wav
vts project new mika/ Mika                                # or all of it in a project folder
vts listen question.wav                                   # speech recognition; no file: the microphone
vts talk --project mika/ --listen ptt                     # talk in the terminal: type, or Enter to speak
```

Persona drafting needs an OpenAI-compatible server with a vision model:
llama.cpp's `llama-server`, Ollama or LM Studio locally, or a cloud provider
with its key in an environment variable. The recommended local drafter is
Qwen3-VL-8B-Instruct (`Q4_K_M` with its `Q8_0` mmproj, about 7 GB of GPU
memory; setup in [persona.md 5.2](./docs/design/persona.md)); 2B models work
but need more fixing. Voices need the Qwen3-TTS checkpoints in the
Hugging Face cache (`hf download Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`, and
`Qwen/Qwen3-TTS-12Hz-0.6B-Base` or `-1.7B-Base`); speech recognition needs
Whisper (`hf download openai/whisper-small`; on a GPU
`openai/whisper-large-v3-turbo` is better for Korean).

**Which machine runs what when talking** (8 GB GPU; measured in
[live.md 7](./docs/design/live.md)): the LLM wants the GPU (or a cloud
provider). Beside a small local LLM (2 to 4B), the voice fits on the GPU
too and keeps up easily: the first sound comes about 3 to 4 s after you
stop speaking, 2.6 s of it waiting for the text (0.6 s of silence that
ends the turn, then Whisper on the CPU). Beside an 8B LLM (7 GB) the
voice and Whisper run on the CPU, where the voice is about real time and
pauses between sentences. With a cloud LLM, put the voice and Whisper on
the GPU (the text about 1 s after you stop speaking).

## Requirements

- **Building:** Rust 1.88 or later; 1.95 for `vts-studio` (eframe 0.37).
  On Linux, the ALSA headers (`libasound2-dev`) for playing voices.
- **Creating a character:** a GPU for the layer split (See-through; NVIDIA
  with 8 GB VRAM or more). Voices run on the CPU at about real time: the
  1.7B VoiceDesign model needs about 4.5 GB of memory, the 0.6B Base model
  2.5 GB. On an NVIDIA GPU (a build with `--features cuda`, below) they
  run four to five times faster than real time in under 5 GB of its
  memory.
- **Running the VTuber:** any modern browser with WebGL2, or the desktop app.
  No GPU needed to show it. Talking needs an LLM (a GPU or a cloud
  provider), the voice (the CPU at about real time, or 2.6 GB of GPU
  memory) and, to speak to her, a microphone and Whisper (small: 1.3 GB of
  memory, about 2 s per turn on a laptop CPU).

### Voices on an NVIDIA GPU

Optional: without it everything runs on the CPU. The `cuda` feature of
`vts-cli` and `vts-studio` builds the voice models' and Whisper's GPU
kernels, which needs the CUDA toolkit at build time:

- an NVIDIA driver new enough for the toolkit (R615 or newer for CUDA 13.4;
  `nvidia-smi` shows the newest CUDA version the driver supports). RTX 50
  cards (Blackwell) need CUDA 12.8 or newer.
- the CUDA toolkit only (NVIDIA's `cuda-toolkit-13-4` package; the driver
  is installed on its own), with `nvcc` on `PATH`:

```sh
export PATH=/usr/local/cuda-13.4/bin:$PATH
export CUDA_COMPUTE_CAP=120            # optional: build only for your GPU (120 = RTX 50)
cargo build --release -p vts-cli -p vts-studio --features vts-cli/cuda,vts-studio/cuda
```

A GPU build uses the GPU when the machine has one and the CPU otherwise;
`--device cpu` (or `VTS_DEVICE=cpu`) and the wizard's "Runs on" setting
choose. Whisper stays on the CPU unless asked (`--stt-device cuda`): the
GPU is the LLM's and the voice's first. Details and measurements:
[voice.md, GPU](./docs/design/voice.md#gpu), [stt.md](./docs/design/stt.md).

## Third-party licenses

This repository is Apache-2.0. Model weights are **not** included; they are
downloaded on first use and keep their own licenses:

| Weights | License |
|---|---|
| See-through layer decomposition | CreativeML OpenRAIL++-M (use-based restrictions apply) |
| Qwen3-TTS | Apache-2.0 |
| Whisper (small, large-v3-turbo) | MIT |
| kotoba-whisper-v2.0 (optional, Japanese) | Apache-2.0 |

Code ported from MIT or Apache-2.0 references keeps its notice in
[NOTICE](./NOTICE).

## Responsible use

- Only use pictures you have the rights to.
- Voices are designed from text by default. Clone a real person's voice only
  with that person's consent.
- Speech is recognised on your own computer; only the text goes to the LLM
  server you choose. The microphone is open only while listening is on,
  and in push-to-talk only what you say while holding the key is
  transcribed.

## License

[Apache-2.0](./LICENSE)
