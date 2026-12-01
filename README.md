# vtuber-studio

English | [한국어](./README.ko.md)

An open-source pipeline that turns **one 2D anime character picture** into a
**Korean / Japanese AI VTuber** that runs in the browser and as a desktop
companion on Windows, Ubuntu and macOS.

> Status: early prototype. Every stage runs on real pictures, in the
> creation wizard and from the command line: layer split (See-through,
> still run as an external Python command), auto-rig, persona (any
> OpenAI-compatible vision LLM) and voice (Qwen3-TTS ported to Rust). The
> rigged model plays in the desktop viewer, as a desktop companion and in
> the browser. Talking to the character (chat with voice and lip-sync) is
> next; nothing here is ready for users yet.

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
| [AIRI](https://github.com/moeru-ai/airi) | an LLM-driven VTuber app: chat, speech, desktop companion |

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
| `vts-studio` | the creation wizard, the viewer and the desktop companion (eframe); the player in the browser (WebGPU, WebGL2) |
| `vts` (`crates/vts-cli`) | command-line tool: `layers`, `rig`, `render`, `persona`, `voice`, `project` |

Design documents: [rig](./docs/design/rig.md) (format, engine, auto-rigger,
renderer, viewer), [app](./docs/design/app.md) (projects, the wizard, the
web player), [persona](./docs/design/persona.md) and
[voice](./docs/design/voice.md).

## Try it

```sh
cargo build --release -p vts-cli -p vts-studio      # vts-studio needs Rust 1.95 (eframe 0.37)
```

- **The wizard**: `vts-studio --wizard` creates a character project and walks
  through picture → layers → rig → persona → voice, each result shown for
  you to approve, adjust and redo, or leave feedback on.
  `vts-studio --project DIR [--step persona]` opens one.
- **The viewer and companion**: `vts-studio model.vts.json [--companion]`.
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
```

Persona drafting needs an OpenAI-compatible server with a vision model:
llama.cpp's `llama-server`, Ollama or LM Studio locally, or a cloud provider
with its key in an environment variable. The recommended local drafter is
Qwen3-VL-8B-Instruct (`Q4_K_M` with its `Q8_0` mmproj, about 7 GB of GPU
memory; setup in [persona.md 5.2](./docs/design/persona.md)); 2B models work
but need more fixing. Voices need the Qwen3-TTS checkpoints in the
Hugging Face cache (`hf download Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`, and
`Qwen/Qwen3-TTS-12Hz-0.6B-Base` or `-1.7B-Base`).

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
  No GPU needed.

### Voices on an NVIDIA GPU

Optional: without it everything runs on the CPU. The `cuda` feature of
`vts-cli` and `vts-studio` builds the voice models' GPU kernels, which needs
the CUDA toolkit at build time:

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
choose. Details and measurements: [voice.md, GPU](./docs/design/voice.md#gpu).

## Third-party licenses

This repository is Apache-2.0. Model weights are **not** included; they are
downloaded on first use and keep their own licenses:

| Weights | License |
|---|---|
| See-through layer decomposition | CreativeML OpenRAIL++-M (use-based restrictions apply) |
| Qwen3-TTS | Apache-2.0 |

Code ported from MIT or Apache-2.0 references keeps its notice in
[NOTICE](./NOTICE).

## Responsible use

- Only use pictures you have the rights to.
- Voices are designed from text by default. Clone a real person's voice only
  with that person's consent.

## License

[Apache-2.0](./LICENSE)
