# vtuber-studio

English | [한국어](./README.ko.md)

An open-source pipeline that turns **one 2D anime character picture** into a
**Korean / Japanese AI VTuber** that runs in the browser and as a desktop
companion on Windows, Ubuntu and macOS.

> Status: early prototype. The layer-split → auto-rig → render path runs end
> to end on real pictures; persona and voice are not built yet, and nothing
> here is ready for users.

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
| `vts-studio` | viewer and desktop companion (eframe); the web build is not packaged yet |
| `vts` (`crates/vts-cli`) | command-line tool |

The rig pipeline's design (format, engine, auto-rigger, renderer, viewer) is
in [docs/design/rig.md](./docs/design/rig.md). Inference crates are added when
that stage is built.

## Requirements

- **Building:** Rust 1.88 or later.
- **Creating a character:** a GPU for the layer split (planned: NVIDIA with
  8 GB VRAM or more through CUDA, Apple Silicon through Metal).
- **Running the VTuber:** any modern browser with WebGL2, or the desktop app.
  No GPU needed.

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
