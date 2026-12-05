# The 2D rig pipeline

Status: v1 design. `vts-model`, `vts-engine`, `vts-rig`, `vts-render` and
`vts-studio` implement the format, the engine, the auto-rigger, the renderer
and the viewer described here.

```
LayerSet ──► vts-rig ──► Model (.vts.json) ──► vts-engine ──► Frame ──► vts-render ──► pixels
(vts-layers)  measure,     one JSON file        params, deformers,      positions,   wgpu: native,
              mesh, rig                         physics, idle, expr.    opacity      WebGL2, WebGPU
```

Iki (MIT, <https://github.com/zeikar/iki>) is the reference for the rig model,
the engine algorithms and the auto-rigger. We port algorithms, not the format:
files that contain ported logic name their Iki source in a header comment, and
Iki's license is kept in `third_party/licenses/iki-LICENSE.txt`.

## 1. Model format

### 1.1 File layout

One UTF-8 JSON file, extension `.vts.json`. Atlas pages are embedded as base64
PNG, so a model is a single fetch in the browser and a single read on desktop,
and `serde_json` + a pure-Rust PNG decoder load it on every target, wasm
included. (A binary container would save the 33 % base64 overhead; it is not
worth a second format before models are large. A model built from the sample
layer set is a few MB.)

```jsonc
{
  "format": "vts-model",          // always this string
  "version": 1,                    // schema version, see 1.10
  "name": "Mika",
  "generator": "vts-rig 0.1.0",    // optional, informational
  "canvas": { "width": 1100, "height": 1189 },
  "parameters": [ { "id": "ParamAngleX", "name": "Head turn", "min": -30, "max": 30, "default": 0 } ],
  "textures":   [ { "width": 2048, "height": 2048, "png": "iVBORw0KGgo..." } ],
  "parts":      [ { "id": "eye_L", "parent": "eye_L_turn", "mesh": { ... }, "morphs": [ ... ], "clip": [] } ],
  "deformers":  [ { "rotation": { ... } }, { "warp": { ... } } ],     // optional
  "physics":    [ { "id": "hair_front", ... } ],                       // optional
  "expressions":[ { "id": "smile", ... } ]                             // optional
}
```

Unknown fields are rejected everywhere, so a typo fails loudly instead of
being half-read. A document that fails to parse is checked for its `format`
and `version` (only those two fields are read), so a newer version or a
foreign file (Iki's, a Live2D `model3.json`) is reported as such rather than
by its first unknown field (1.10). Optional fields may be left
out and take their defaults; the writer leaves out empty lists, absent options
and fields at their default (opacity 1, scale 1, follow mode, add blend, 0.4 s
fades).

### 1.2 Coordinates

- Model space is **canvas pixels**: origin at the canvas's top-left corner,
  `x` right, `y` down — the layer set's own pixel grid, so the rigger measures
  and writes in one frame.
- Angles are **degrees, positive clockwise on screen** (with `y` down the
  usual rotation matrix turns clockwise). This matches `ParamAngleZ`'s sign, so
  a head roll is `angle = k · AngleZ` with no negation.
- Texture coordinates are `0..=1` with the origin at the page's top-left texel
  corner (wgpu's convention; no flip anywhere).
- "Left"/"right" in ids are the character's own: `eye_L` is on the viewer's
  right.

### 1.3 Parameters

`{ id, name?, min, max, default }`, `min < max`, `default` inside. Values are
always clamped into range. Standard ids follow Live2D's names so trackers
drive any model without wiring (`vts_model::param`):

| id | range | default | + means |
|---|---|---|---|
| `ParamAngleX` / `Y` / `Z` | −30..30 | 0 | head turns to viewer's right / looks up / top tilts clockwise |
| `ParamBodyAngleX` / `Y` / `Z` | −10..10 | 0 | as the head, for the upper body (Y: rises; − bows) |
| `ParamBreath` | 0..1 | 0 | inhaled |
| `ParamEyeLOpen` / `ParamEyeROpen` | 0..1 | 1 | open |
| `ParamEyeBallX` / `Y` | −1..1 | 0 | eyes look to viewer's right / up |
| `ParamBrowLY` / `RY` | −1..1 | 0 | raised |
| `ParamBrowLAngle` / `RAngle` | −1..1 | 0 | outer end raised (mirrored per side) |
| `ParamMouthOpenY` | 0..1 | 0 | open (lip-sync) |
| `ParamMouthForm` | −1..1 | 0 | smile (− frown) |
| `ParamCheek` | 0..1 | 0 | blush |
| `ParamHairFront` / `Side` / `Back` | −1..1 | 0 | hair tips swing to viewer's right (physics outputs) |
| `ParamAmbientSway` | −1..1 | 0 | idle drift for hair physics |

Models may declare any other ids; hosts ignore what they do not know.

### 1.4 Textures

`{ width, height, png }`: straight-alpha RGBA PNG pages, base64 in JSON. The
validator checks the PNG signature, that the IHDR size equals
`width × height` and that each side is at most `MAX_TEXTURE_SIDE` (16 384);
it reads only the header, so the pixels are first decoded by the renderer.
Pages should not exceed 2048 × 2048, the size every WebGL2 device supports.
Corrupt pixel data and a page beyond the device's `max_texture_dimension_2d`
are the renderer's errors to report (section 4).

### 1.5 Parts and meshes

A part is one textured triangle mesh; `parts` is in **draw order, back to
front** (the layer roles' order).

```jsonc
{
  "id": "iris_L",
  "parent": "eye_L_turn",         // deformer it hangs from; omit for none
  "mesh": {
    "texture": 0,                  // page index
    "positions": [[612.0, 540.5], ...],   // rest positions, canvas px
    "uvs": [[0.512, 0.031], ...],          // one per vertex
    "indices": [0, 1, 2, 2, 1, 3, ...]      // u16 triangle list
  },
  "opacity": 1.0,                  // optional, 0..=1
  "morphs": [ ... ],               // optional, see 1.6
  "clip": ["eye_L"]                // optional mask parts, see 1.8
}
```

Positions are model space, not part-local: the rigger writes the crop's
pixels where they are, and a mesh needs no transform. Winding is free
(no culling).

### 1.6 Morphs (keyforms)

A morph moves points by offsets keyed on one or two parameters (Live2D's
keyforms, Iki's warps):

```jsonc
{
  "axes": [ { "param": "ParamAngleX", "stops": [-30, 0, 30] },
            { "param": "ParamAngleY", "stops": [-30, 0, 30] } ],
  "keys": [ { "offsets": [[-12.0, 3.1], ...] }, { }, ... ]   // 3 × 3 = 9 keys
}
```

- 1 or 2 axes (`MAX_AXES`), distinct parameters, each with ≥ 2 strictly
  ascending finite stops.
- One key per combination of stops, **the first axis varying fastest**: key
  `i + nᵢ·j` sits at `(axes[0].stops[i], axes[1].stops[j])`.
- `offsets`: one `[dx, dy]` per vertex (part) or control point (warp), in
  pixels, added to the rest position; an empty list means zero.
- `opacity` (parts only): the key's opacity factor, `0..=1`, default 1.

A part or warp carries any number of morphs; their offsets **add** and their
opacities **multiply** (with the part's base `opacity`). Independent motions
(blink, sway, mouth) are separate 1D morphs; motions that interact
(turn × nod) share one 2D morph.

### 1.7 Deformers

Deformers form a tree. Each has a unique `id` (one namespace for both kinds)
and an optional `parent`; **a parent comes before its children in the array**,
so array order is an evaluation order and cycles cannot be written.
Externally tagged: `{"warp": {...}}` or `{"rotation": {...}}`.

**Warp** — a lattice that bends what hangs from it:

```jsonc
{ "warp": {
    "id": "face_turn", "parent": "head",
    "rect": { "x": 280, "y": 300, "width": 520, "height": 480 },
    "cols": 6, "rows": 6,
    "morphs": [ ... ]               // offsets per control point, no opacity
} }
```

The rest lattice is implicit: `cols × rows` equal cells over `rect`, control
points stored row by row from the top, left to right,
`(cols+1)·(rows+1)` of them. Nothing about the rest grid can be malformed.

**Rotation** — rotates, scales and moves what hangs from it about a pivot:

```jsonc
{ "rotation": {
    "id": "head", "parent": "body_warp", "pivot": [550, 760],
    "morphs": [ { "axes": [{ "param": "ParamAngleZ", "stops": [-30, 30] }],
                  "keys": [{ "angle": -12.8 }, { "angle": 12.8 }] } ]
} }
```

A rotation key is `{ angle = 0, offset = [0, 0], scale = 1 }` (degrees
clockwise, pixels, uniform factor > 0). Across morphs angles and offsets add
and scales multiply.

Nesting is free: warp in warp, rotation in warp, warp in rotation. The
semantics (2.4) are per point, so every combination composes the same way.

### 1.8 Clipping masks

`clip: [ids]` draws the part only inside the union of the masks' coverage
(e.g. the iris inside the eye white, so it never spills at extreme gaze and is
cut away, not squashed, when the white folds shut). Coverage is where a mask's
texel alpha × the mask part's opacity ≥ 0.5, at the mask's current pose. A
mask also draws normally in its own slot. Masks do not nest: a part used as a
mask is not itself clipped.

The threshold is hard (raised in review): a feathered mask edge clips with
aliased edges, and a mask whose opacity is keyed makes what it clips pop in
or out at 0.5. The rigger therefore keys no mask's opacity (3.9), and soft
mask edges are planned for the renderer (section 4).

### 1.9 Physics and expressions

**Physics rig** — a 1D spring that drives one parameter from others:

```jsonc
{ "id": "hair_front",
  "inputs": [ { "param": "ParamAngleX", "weight": 1.0, "mode": "lag" },
              { "param": "ParamAmbientSway", "weight": 0.25 } ],   // mode defaults to "follow"
  "output": { "param": "ParamHairFront", "scale": 0.7 },
  "mass": 1.0, "stiffness": 77.0, "damping": 7.0 }
```

Inputs are one or more distinct, existing parameters. The output exists, is not an input
of the same rig and is driven by no other rig. `mass > 0`, `stiffness > 0`,
`damping ≥ 0`, and both `sqrt(stiffness/mass)` and `damping/mass` are at most
`MAX_PHYSICS_RATE` = 60 /s, the range the fixed 1/60 s sub-step integrates
stably. Semantics in 2.6.

**Expression** — a named pose a host (or an LLM) plays by id:

```jsonc
{ "id": "smile", "description": "a warm, closed-mouth smile",
  "fade_in": 0.4, "fade_out": 0.4,          // seconds, default 0.4
  "params": [ { "param": "ParamMouthForm", "value": 1.0, "blend": "overwrite" },
              { "param": "ParamCheek", "value": 0.5 } ] }   // blend defaults to "add"
```

`blend` is `add`, `multiply` or `overwrite`; each parameter appears once.

### 1.10 Versioning

- `format` must be `"vts-model"`; `version` is an integer, currently 1.
- Any schema change bumps `version`. A reader accepts exactly the versions it
  knows and rejects the rest with a clear error, checked before the schema so
  a newer version's new fields do not mask it (1.1); converters may upgrade.
- Until the project's 1.0, version 1 may still change in place; such a change
  is called out in the commit and the README.

### 1.11 Validation

`Model::from_json` / `load` validate after parsing; `to_json` / `save`
validate before writing; `Model::validate` checks a model built in code.
Parse errors carry the JSON path (`parts[2].mesh.indices[1]: invalid type:
string "seven", expected u16 at line 1 column …`); rule violations are
collected in document order (at most 64) as `path: message`, e.g.
`parts[3].mesh.indices[12]: index 40 out of range (14 vertices)`. The rules:

- `format`, `version`; canvas sides in `1..=16384`.
- Every number finite and within `±MAX_MAGNITUDE` (1e6): far beyond real
  models, far enough below `f32::MAX` that one evaluation step (a morph sum,
  one deformer) cannot overflow. Chains still compound (nested deformers,
  many scale keys multiplied), so the engine bounds what each step hands on
  (2.4).
- Ids non-blank and unique per kind (parameters, parts, deformers, physics
  rigs, expressions).
- Parameters: `min < max`, `default` in range.
- Textures: `1..=16384` px per side, PNG signature, IHDR size equals the
  declared size.
- Meshes: texture index in range; ≥ 3 vertices, ≤ 65 536; one UV per vertex,
  UVs in `0..=1`; indices non-empty, length a multiple of 3, each below the
  vertex count.
- Part `opacity` in `0..=1`; `parent` names a deformer; `clip` names other,
  unclipped parts, without duplicates.
- Morphs: 1–2 axes on distinct existing parameters; 2..=64 (`MAX_STOPS`)
  strictly ascending stops; key count = product of stop counts; offsets empty
  or one per point; opacity only on part keys, in `0..=1`.
- Deformers: `parent` exists and comes earlier; warps have `1..=256` cells
  (`MAX_WARP_CELLS`) per side and a rect at least 1 px wide and high; rotation
  `scale > 0`.
- Physics and expressions as in 1.9; expression fades ≥ 0, at least one
  parameter.

A model that validates cannot make the engine panic or produce a non-finite
position.

## 2. Engine semantics (`vts-engine`)

The engine is pure CPU, host-agnostic and deterministic: no wall clock, no
threads, no I/O, no global state. Time enters only as a caller-supplied `dt`
in seconds; randomness only from a seed. Determinism is per target: `sin` and
`cos` (rotation affines, the ambient sway) come from the platform's math
library, and glibc, macOS, MSVC and wasm's bundled libm differ in the last
bits, so frames on different targets agree to rounding but not bit for bit.
Switch to the `libm` crate if cross-platform replays or golden frames ever
need bit-identical output.

### 2.1 Types

| type | role |
|---|---|
| `Rig` | a validated `Model`, ids resolved to indices; static data for the renderer |
| `ParamStore` | live parameter values, clamped; cheap to clone |
| `Frame` | every part's deformed positions in one array (part `i` at `Rig::vertex_range(i)`) and opacities; reused every frame |
| `Physics` | spring state; `step(&mut ParamStore, dt)` |
| `Idle` | blink, breath, gaze, head drift, ambient sway; `update(dt)` + `apply(&mut ParamStore)` |
| `Expressions` | expression fades; `play(id)`, `stop()`, `update(dt)`, `apply(..)` |
| `Puppet` | all of the above composed in the order of 2.2, plus lip-sync |

### 2.2 Frame order

`Puppet::update(dt)`:

1. `live ← base` — the host's values (sliders, a face tracker, an LLM's
   "look left"). `base` is only ever written by the host.
2. Idle (when enabled) advances by `dt` and composes onto `live` (2.7).
3. Expressions advance by `dt` and blend onto `live` (2.8).
4. Lip-sync overwrites `ParamMouthOpenY` (and `ParamMouthForm` if given).
5. Physics steps by `dt`, reading `live` and writing its outputs into it.
6. `Rig::evaluate_into(&live, &mut frame)`.

Writes are clamped to range; non-finite writes are dropped (the last good
value holds), so one bad sample from a live signal cannot poison a frame.
Physics never writes a non-finite value (2.6).

### 2.3 Keyform interpolation

For each axis, the parameter value `v` is bracketed on its stops:
`v ≤ s₀ → (i=0, t=0)`; `v ≥ sₙ₋₁ → (i=n−2, t=1)`; otherwise
`sᵢ ≤ v < sᵢ₊₁, t = (v − sᵢ)/(sᵢ₊₁ − sᵢ)`. No extrapolation. A 1D morph blends
keys `i` and `i+1` by `(1−t, t)`; a 2D morph blends the four keys around the
point bilinearly (`(1−tₓ)(1−t_y)`, `tₓ(1−t_y)`, `(1−tₓ)t_y`, `tₓt_y`, key index
`i + nₓ·j`). Zero-weight keys are skipped. Offsets and opacity factors are
blended with the same weights.

### 2.4 Deformers and parts

Per frame, each deformer is resolved once, in array order:

- **warp**: control points `= rest lattice + Σ morph offsets`;
- **rotation**: `angle = Σ`, `offset = Σ`, `scale = Π` over its morphs, the
  product saturating at `MAX_MAGNITUDE`; the affine is
  `p ↦ pivot + offset + scale · R(angle) · (p − pivot)` with
  `R(θ) = [[cos θ, −sin θ], [sin θ, cos θ]]` (clockwise on a `y`-down screen).

Each part then:

1. starts from its rest positions;
2. adds every morph's blended offsets and multiplies its opacity by every
   morph's blended opacity factor (result clamped to `0..=1`);
3. passes each vertex up its deformer chain, **innermost first**: through
   `parent`, then that deformer's parent, and so on to the root.

Every point is clamped to `±MAX_POSITION` (1e7 px) after its morphs and after
each deformer. Real models stay far inside it; it exists because validation
bounds each number, not chains (review finding): seven scale keys of 1e6
multiply to infinity, and nested warps extrapolating far outside multiply
their gradients level by level. With the saturating scale and the clamp,
every input of every step is bounded, so no step overflows and a `Frame` is
always finite: no NaN reaches the GPU or the fold check (3.9), whose
signed-area comparisons a NaN triangle would pass silently.

Through a warp, a point keeps its bilinear coordinates in its **rest** cell:
`u = (x − rect.x)/rect.width · cols`, `col = clamp(⌊u⌋, 0, cols−1)`,
`s = u − col` (likewise `v, row, t`), and lands at the bilinear blend of the
moved cell's four corners. Outside the rect (`s` or `t` outside `0..1`) it
continues linearly along the nearest edge cell's tangent
(`P(s_c, t_c) + (s − s_c)·∂P/∂s + (t − t_c)·∂P/∂t` with `s_c, t_c` clamped),
which is exact whenever the lattice moves affinely (translation, rotation,
scale) and never flattens a part onto the border (Iki clamps). Linear
extrapolation still amplifies a lattice's *gradient* with distance, so the
rigger makes every warp cover its children (3.4); extrapolation is a safety
net, not a modelling tool.

Through a rotation, a point is mapped by the affine. Because composition is
per point, a warp under a rotation bends in the rotation's rest frame and then
turns with it — curvature stays attached to the head instead of world axes.
The converse is a limit (raised in review): a rotation under a warp is per
point too, so its pivot does not ride the lattice as a rigid frame (as in
Iki's `warpRigidFrame` for matrix children of warps) and whatever hangs from
it shears with the lattice's gradient. v1 hangs no rotation under a warp
(3.4); arm rotations under `body_warp` need a rigid-frame mode first (6).

### 2.5 What the renderer gets

Static (upload once): `Rig::mesh(i)` (indices, UVs, texture page),
`Rig::vertex_range(i)` and `Rig::vertex_count()` (where each part's vertices
sit in the shared vertex buffers), `Rig::model().textures`,
`Rig::clip_masks(i)`, `Rig::is_mask(i)`, `Rig::draw_order()` (`0..parts`).
Per frame: `Frame::positions()` (canvas px, every part in one array, so one
buffer write uploads them) and `Frame::opacities()`; `Frame::part(i)`
borrows one part's slice and opacity. Evaluating into a reused `Frame`
allocates nothing. *(Revised after review: positions were one `Vec` per
part, which would have cost a gather or one write per part every frame.)*
A part with opacity 0 can be skipped (as a mask it would cover nothing
either).

`Rig::evaluate_into` rebuilds a frame some other rig made (after a viewer
swaps models) instead of indexing past it, and panics with a clear message
on a `ParamStore` of another rig. The rig shares its model (`Arc`), so
cloning a `Rig` or a `Puppet` does not copy the texture pages.

### 2.6 Physics

Ported from Iki's `physics-motion.ts` and `frame-clock.ts`.

- Each input is normalized around its default: `n = clamp((v − d)/u, −1, 1)`,
  `u = max(max − d, d − min)`. Target `T = Σ wᵢ·nᵢ`; `L = Σ_lag wᵢ·nᵢ`.
- The spring `x` (velocity `v`) chases `T`:
  `a = (k/m)·(T − x) − (c/m)·v; v += a·h; x += v·h` (semi-implicit Euler; the
  ratios are formed once),
  `h = FIXED_DT = 1/60 s`.
- Output: `out = default + scale·(x + v·r − L)`, `r` the accumulator's
  leftover time (so the output follows the frame's time, not the sub-step
  count). A `follow` input's held value stays in the output; a `lag` input's
  settles out (the output swings only while it moves).
- `step(dt)`: `dt` clamped to `0..=MAX_DT` (0.1 s), added to the accumulator;
  at most `MAX_SUBSTEPS` (6) sub-steps run and the leftover is capped at one
  sub-step; a non-finite `dt` re-emits the last outputs. Rigs step one after
  another in model order, each reading its inputs once when it steps, so a rig
  sees the same-frame output of an earlier rig (and the base value of a later
  rig's output).
- The first step after creation or `reset()` (whatever its `dt`) seeds every
  spring at rest on its current target (no kick when a model loads mid-pose).
- A spring whose state goes non-finite snaps back to rest on its target; a
  non-finite output writes the parameter's default.

### 2.7 Idle motion

Ported from Iki's `idle-motion.ts`; all constants in `idle.rs`. The idle
clock advances by `dt` clamped to `0..=0.1 s`. A `SplitMix64` generator seeded
by the host draws, in a fixed order: the first blink and gaze times, three
head-noise seeds and the first breath length; then, as they fall due, at the
end of each blink the double-blink coin (first blinks only) and, unless a
second blink follows, the next interval; at each gaze retarget the
eye-contact coin and, if it fails, the target's x and y, then the next wait;
and at each breath cycle its length. Host calls draw nothing, so the same seed
and `dt` sequence always replay the same motion.

| channel | behaviour |
|---|---|
| blink | every 1.5–6 s (uniform); close 60 ms (smoothstep), hold 20 ms, open 100 ms (quadratic ease-out); 18 % are followed by a second blink 70 ms later; brows dip 0.06 with the lids |
| breath | cycle of 3.2–4.6 s drawn per cycle; smoothstep up to 1 by 40 %, down to 0 by 88 %, rest |
| gaze | retarget every 0.8–3.3 s; 40 % back to (0, 0), else uniform in ±0.8 × ±0.5; eyes follow on a spring ω = 16, ζ = 0.9 |
| head | per axis a spring (ω = 7.4, ζ = 0.72) chasing two-octave value noise (amplitudes 6°/4°/4°, rates 0.18/0.15/0.12 Hz, faded in over 4 s) plus 10° per unit of gaze target on X and Y, plus 1° of lift at full breath on Y |
| ambient | `0.6·sin(2πt/2.9) + 0.4·sin(2πt/4.3)` |

`apply` composes onto the store it is given: `EyeLOpen/EyeROpen ×= blink` (a
host's half-closed eyes still blink), brows `+=` dip, `EyeBallX/Y` and
`AngleX/Y/Z +=` gaze and head (a host can aim the head and the idle keeps it
alive), `Breath` and `AmbientSway` are replaced. Each channel can be switched
off (`IdleChannels`), e.g. the head channel while a face tracker drives the
head. Channels gate only what `apply` writes: the motion keeps running
underneath (so the random sequence never depends on them), and the head still
follows the gaze target and the breath when those channels are off. `set_gaze_target(Some([x, y]))` holds the gaze (and the head's follow)
on a point such as the mouse; `None` returns to the schedule.

### 2.8 Expressions

Each active expression is a layer with a weight `w` that moves linearly.
`play(id)` holds the existing layers and fades the new one in over its
`fade_in`; if `id` is the newest layer and still fading out, it resumes from
its weight instead. Once the newest layer is fully in, the layers under it are
dropped. `stop()` fades every layer out over the newest one's `fade_out`, each
at a speed proportional to its weight so all reach zero together and no older
layer shows through; calling it again while they fade out changes nothing (a
host may call it every frame). A zero fade is instant, even before the next
`update`.

At most 8 layers are kept. Only switching expressions faster than they fade
in stacks more, and then `play()` drops, never the newest, the layer that
moves the result least: its `smoothstep(w)` times what the layers above it
let through, `Π (1 − smoothstep(wⱼ))`. A fully-in expression under a burst of
switches therefore stays, and the dropped layers were barely visible.

`apply` starts each parameter at its frame value `base` and visits the layers
oldest first; each moves it toward its target by `smoothstep(w)`:
`v += (target − v) · smoothstep(w)`, with `target = base + value`,
`base · value` or `value` (add / multiply / overwrite) where the layer sets the
parameter and `target = base` where it does not. A new expression therefore
replaces the old one without a dip, and parameters only the old one set ease
back to the frame's value.

### 2.9 How hosts drive the puppet

- **Sliders / trackers / an LLM**: `Puppet::set_param(id, v)` or
  `base_mut()`; standard ids, so a tracker's output maps 1:1.
- **Lip-sync**: `set_lip_sync(Some(open))` every frame from the TTS audio
  envelope (or visemes), 0..1; `None` returns the mouth to expressions.
  `set_mouth_form(Some(f))` optionally overwrites `ParamMouthForm` too (vowel
  width). Lip-sync is applied
  after expressions, so a smiling expression keeps its form while the mouth
  talks. Vowels (visemes) are mouth poses of the rigger's (3.6): per
  syllable, `set_lip_sync(Some(loudness · open))`,
  `set_mouth_form(Some(form))` and `set_param("ParamMouthWidth", width)`
  from the vowel table there.
- **Expressions**: `play_expression(id)` / `stop_expression()`; descriptions
  let an LLM choose.
- **Gaze**: `idle_mut().set_gaze_target(..)` for mouse or camera follow.
- **Idle**: `set_idle_enabled(false)` for a fully host-driven puppet.

## 3. Auto-rigger (`vts-rig`)

`vts_rig::rig(&LayerSet, &Options) -> Result<Rigged, RigError>`, where
`Rigged { model, report }` carries the `Report` (3.9) for the user's "check
motion" step. `Options` holds the model's `name`, `texture_scale` (3.3) and
`check_folds` (3.9). Geometry only, no ML, no file or thread work (it builds
for `wasm32-unknown-unknown`). Everything below is in canvas pixels, `y`
down. Constants are Iki's tuned values (its `profile.ts`), converted to our
axes, except where marked as this design's own; they all live in
`vts_rig::profile` so they can be retuned by eye. One module per step:
`measure` (3.2), `mesh` and `atlas` (3.3), `parts`, `deformers` (3.4),
`turn` and `pin` (3.5), `motions` (3.6), `body` and `physics` (3.7),
`expressions` (3.8), `checks`, `inspect` and `report` (3.9).

### 3.1 Input

A bust-cropped layer set (`vts-layers`): one canvas, RGBA layers named by
role; `face`, `eye_L`, `eye_R`, `mouth` required. The See-through sample
(`workspace/sample-layers`, 1100 × 1189) has `hair_back body face nose mouth
eye_L/R iris_L/R lash_lower_L/R lash_L/R brow_L/R eyewear hair_front`
(roles in paint order: `eyewear`, glasses, over the brows and under every
hair layer); its face box
(alpha ≥ 8) is x 305..773, y 327..760 and `eye_L` is x 603..707, y 535..597.
Missing optional roles simply drop their motions.

The See-through mapper (`vts layers from-seethrough`, `vts_layers::seethrough`)
checks the decomposition against the source picture, `src_img.png`, before
it crops, because a decomposition model paints every layer anew and can add
paint the picture never showed; `mapping.json` lists what it did (`dropped`,
`cleaned`):

- **Accessory paint the picture lacks** is erased. See-through paints
  `headwear` and `earwear` whole, hidden parts included, but they are
  merged on top of the bangs and into the face, so a part the picture does
  not show was either hallucinated or lies behind something it would now be
  drawn in front of. Only opaque pixels (alpha ≥ 128) are judged, and not
  where the rig draws something above the accessory (earwear under the
  cleaned bangs): a translucent pixel's straight colour is not what the
  picture shows, and a covered one may rightly be hidden there. A pixel is
  shown when the picture holds a colour within RGB distance 40 at or next to
  it, after aligning its 8-connected island to the picture by the shift
  within ±3 px that shows most of it (the layers sit a few pixels off the
  picture, which a thin hairpin would not survive). An island with nothing
  judged is left alone. One the picture shows under 25 % of, with no solid
  shown block (no shown pixel whose 5 × 5 neighbourhood is all shown), is
  dropped whole: the sample's grey "headwear" strip beside the hair, over
  the white background, shows 16 % in a thin line and specks. Otherwise
  every connected run of at least 16 unshown judged pixels is erased, with
  the translucent fringe nearer to it than to what stays; smaller runs are
  colour noise or a missed rim. Silver's real flowers show 87–100 % and lose
  nothing. *(Revised after review: islands were kept or dropped whole, so a
  real band the bangs hide but for 18 % lost its visible end, and one seen
  at 30 % kept its hidden 70 % drawn over the bangs; earwear under the hair,
  a hairpin 2–3 px off and a sheer ribbon were judged as unseen too.)*
- **Headwear the decomposition cut short** *(added after the first run on
  a third character, the kemonomimi sample: See-through drew her bow up to
  a straight vertical cut, its outer 30 % in no layer at all, its own
  reconstruction included)* grows back from the picture before the check
  above (`grow_accessory`). An island of which the picture shows at least
  64 opaque pixels and at least half of them grows into the picture pixels
  8-connected to it that no layer covers (every tag's alpha under 128) and
  that lie within RGB distance 24 of a colour the picture shows of the
  island, taking the picture's colour. A flat background (one colour, 16
  levels a channel, on at least 30 % of the uncovered picture) is never
  grown into, and a gain larger than the island itself is a leak and is
  not taken. The island's own soft edge within 2 px of the gain takes the
  picture's colour, opaque (left translucent it drew a pale line down the
  bow), and the gain gets a soft edge of its own: a pixel beside it, as
  much of its colour as the picture shows there over what lies one pixel
  further out. The bow gained 733 source px (it had 2446). The sample's
  hallucinated grey strip, 16 % shown, does not grow (it would have, by the
  87 px of the picture that happen to match it). A part the picture shows
  beyond a strand of hair crossing the accessory is not reached (the bow's
  lowest tip).
- **Headwear behind the head** *(added with the above)* leaves the bangs'
  role for the back hair's (`split_behind`, `lay_behind`). An island the
  check above cut where the picture hides it, when at least 60 % of the
  opaque pixels it lost are under the back hair, the face, the ears, the
  bangs or the body, and at most 2 % of those it kept are under the parts
  drawn over the back hair, lies behind them in the picture: merged on top
  of the bangs with a hole where a tuft or an ear covers it, the hole
  opened beside that part on every head turn (the bow tore along the tuft
  of hair in front of it). It keeps all the paint See-through gave it and
  goes into `hair_back`: over the back hair where the picture shows it,
  under it where the picture shows hair, so the layer at rest is the
  picture and the bow turns with the hair as one piece. An island cut over
  the background (paint the picture never had) or shown over the face
  stays as it was.
- **Glasses** (See-through's `eyewear` tag, the `eyewear` role) are an
  accessory checked the same way, the bangs guarding them and so does a
  hand, a held object or a scarf the picture shows in front of them (the
  rig draws those under the face, so a rim erased where a hand lay left a
  gap in the frame over the face), but judged over the parts beneath them,
  which are known by then: the roles mapped so far (the back hair already
  recoloured, below: See-through's grey fill showed beside the sample's
  end pieces, 53 from the picture's hair) and the nose and the mouth as
  See-through drew them (they are cleaned only later, with the glasses
  guarding them; left out, the sample-sized nose mark of a synthetic test
  pulled the alignment 3 px off), composited. Only the frames are judged
  so, opaque paint (alpha ≥ 128) in a line; a lens's tint is the lens
  matte's below even when See-through paints it at least half opaque:
  paint under alpha 240 within 2 px of a pixel whose whole 5 × 5 square is
  that opaque and that translucent is a lens's fill, not a frame's line
  (the sample has none; its frames are thinner). The picture is aligned by
  the parts beneath, not by the frames: the shift within ±3 px whose colour
  steps (each pixel to its right and lower neighbour, as the nose's matte
  aligns) best match the picture's over the glasses' box grown by 8 px,
  more than 3 px from their frames (where the picture shows the frames and
  the parts beneath cannot; a lens's tint they show through, so the eyes
  behind it count), so the layers' common offset places the glasses too. A
  frame pixel is judged only where the part beneath it differs from its
  colour by RGB distance 50 (over a dark lash a dark frame looks the same
  worn or not, 26 apart, while white, silver, gold and pastel frames over
  pale skin are 54 to 76 apart), and it is shown when, at it or a
  neighbour over such a part, the picture holds its colour (within 40) or
  explains it over that part at 0.35 of its own opacity at least
  (`S ≈ a·N + (1 − a)·U`, the nose's matte below, with its miss rule), and
  not past its colour by more than 1.25 of the line from the part's colour
  through it (no opacity of it gives that). Islands are then kept, dropped
  or trimmed as above. Measured: the sample's frames show 100 % and stay
  whole; round glasses painted over silver's eyes (as See-through might
  hallucinate them) show 0 % and go whole; silver's own `eyewear.png` is
  empty, so she gets none. *(Revised after the first run on the sample:
  judged like headwear, its picture's thin lower rim of the right lens, a
  soft line as light as `[150, 119, 104]` over the blush against the
  layer's `[42, 34, 29]`, matched no colour and 64 source px of it were
  erased; and with the shift free to make the most of the frames, the
  glasses painted over silver slid onto her lashes and a third of them
  stayed. Revised after review: a pixel was judged where a neighbour's part
  beneath differed from it, so a rim lying on a lash line lost its top and
  bottom rows; any tint hid the eyes from the alignment, which then read
  the flat skin around the glasses and left tinted glasses 2–3 px off the
  picture cut up; a tint painted at alpha 170 was judged as frame and
  erased, with 1 px frames the whole pair; at distance 80 light frames
  painted on a face that wears none were never judged and stayed, and at
  half their opacity 1 and 2 px frames a small picture draws at 35–47 %
  went whole.)* The lenses: a lens is a connected run of lens pixels, the
  translucent paint off the frames' antialiased edge (within 2 px of the
  frame and within RGB distance 60 of its colour there) and the tint fills
  above. Its pixels are judged unless within 2 px of the frames (a picture
  a pixel off shows the frame there), under the bangs or a raised hand, or
  over no opaque part; a lens with fewer than 16 judged pixels is left as
  it is. Each lens stays only when the parts beneath with it over them come
  nearer the picture than without it: their summed RGB error under 0.85 of
  the error without, at its own opacity or at 0.75 or 0.5 of it, the best
  counting (a decomposition can paint a real tint up to twice as opaque as
  the picture shows it), measured where neither the parts beneath nor the
  picture step by more than 32 to a neighbour (at the eyes' edges a pixel
  the picture draws a little differently costs as much with the lens as
  without it, and swamped a faint tint). Otherwise it goes whole, every
  pixel of it, judged or not (a ring of haze inside the frames and its
  part under the bangs stayed, to slide out when they sway). In a lens that
  stays, each judged pixel keeps the opacity that best explains the
  picture, at most its own (the nose's matte), where the parts beneath and
  the picture are smooth; at their edges (where a darker neighbour
  explained more of a lens painted too opaque and outlined the eyes), where
  its colour is too like the part beneath for the picture to tell (a white
  glare over an eye white, which the matte faded to nothing), and at the
  pixels not judged, the lens keeps the share of its alpha its sure pixels
  keep (their median). A tint painted at alpha 50 over silver's eyes fits
  at 2.25–3.06 (1.54–1.93 at half its opacity) when the picture lacks it
  and at 0.30–0.45 when the picture shows it (pixel by pixel the matte
  alone kept 63 % of such a haze, from the noise between the layers and the
  picture). The sample's glasses have no lens beyond the frames' edge. The
  rig draws the glasses under the bangs, and `mapping.json` says how they
  lie against them in the picture: where both are opaque, at how many
  pixels the picture, at the pixel the glasses' alignment puts there, is
  nearer the bangs' colour or the glasses' by 8 (the sample: 118 px, the
  bangs at 35, the glasses at 52, the rest alike; the nearest colour of
  each anywhere around a pixel found both beside a thin frame, so glasses
  the picture shows over the bangs read "either"). Where a strand of the
  bangs crosses the frames (at the bridge, along the frame's left end) the
  picture shows the strand in front; the 52 lie mostly at the right end
  piece, over the ear, where See-through's bangs paint the lock over the
  ear as well (both hidden at rest, 6). The sample's picture draws the top
  rims inside the thick lash lines, and See-through put them in the lash
  layer: its glasses are the lower rims and the bridge (6).
- **The nose and the mouth** get their alpha re-derived from the picture:
  where the face lies opaque underneath and nothing in front of the features
  covers the spot, a pixel of feature colour `N` over face colour `F` keeps
  the opacity `a` that best explains the picture's colour `S`,
  `S ≈ a·N + (1 − a)·F`, at most its own (and none where `N` is within RGB
  distance 4 of `F`, ramping in over the next 12). In front: the cleaned
  bangs (with their headwear), the cleaned glasses where they are at least
  half opaque (read raw from disk before, a nose pad of glasses the picture
  lacks guarded the nose's skin disc from this cleanup; and the picture
  shows a feature through a lens's translucent tint, while a haze there,
  which the lens matte then cleared, shielded a skin disc under it), the
  eyes, brows and lashes, the
  hands, held objects and neckwear (a hand or a mask over the mouth), and,
  for the nose, the cleaned mouth, which the rig draws above it (so the
  mouth is cleaned first, and a nose's hallucinated disc never shields the
  mouth's). The layer is first aligned to the picture by the shift within
  ±3 px whose colour steps (each pixel to its right and lower neighbour)
  best match the picture's, ties going to the smaller shift, and a pixel may
  be explained by the picture one pixel away when that colour lies near the
  line from `F` through `N`. See-through drew silver's soft nose shading as
  an opaque skin disc with a dark rim; this keeps 64 % of it, the shading,
  highlight and nostril the picture shows. A feature under 8 source px
  across (the sample's: the face is 115 px wide there) is left alone, since
  the layers sit a few pixels off the picture; so is one with no pixel
  uncovered on the face, and one of which fewer than 4 pixels keep alpha 24
  (the picture explains next to none of it: covered, or the layer is off).
  A plain difference key against the face was tried first and kept exactly
  the wrong part, the dark rim. *(Revised after review: aligning by colour,
  a disc painted in the face's shading matched the darker face a few pixels
  over better than the small mark matched itself, and the mark was erased;
  a soft nose whose alpha re-derived under 128 everywhere was reverted to
  the opaque disc; the guard read the layers raw from disk, the
  hallucinations just erased included, and left out hands and masks.)*
- **A nose layer that holds the face** *(added after the kemonomimi
  sample: See-through drew her nose as a copy of the whole face's skin,
  outline and forehead included, which the matte above keeps wherever the
  picture shows skin; slid by `nose_turn`, it drew a second chin line
  beside the face's own on every head turn)* is confined to its mark
  (`confine_nose`). A nose can lie in a band along the face's middle: from
  the height between the eyes' centres down to the mouth's centre (0.9 eye
  distances below the eyes with no mouth), within 0.3 eye distances of the
  line joining the two, so the band tilts and turns with the head. With
  more than 25 % of the nose's alpha outside the band (the sample: 99 %;
  silver and the first sample: 0 %), only the pieces of mark inside stay:
  paint at least RGB distance 16 from the opaque face beneath, not under
  the parts drawn above, not reaching the band's edge, and at least a
  quarter of the largest such piece. Everything else is composited onto
  the face, the layer drawn right beneath, so the picture at rest is
  unchanged and that paint turns with the face.

- **Hair painted grey where the picture does not show it** *(added after
  the first visual review: the sample's back hair was grey below the face
  and behind the neck, where the picture shows black hair or the face and
  body in front; a turn or a sway brought the grey into view)*. See-through
  paints each layer whole and filled the sample's hidden back hair with
  grey. For `hair_back` and `hair_front` (`recolour.rs`), a solid pixel
  (alpha ≥ 200) is **confirmed** when nothing drawn in front of the layer
  (every other role for the back hair, with the nose, the mouth and the
  glasses as See-through drew them: the back hair is recoloured before the
  glasses are judged over it; the cleaned headwear, a hand or a held
  object, for the bangs) has alpha ≥ 128 within 2 px and the
  picture holds a colour within RGB distance 36 within 2 px. The bangs are
  recoloured before their headwear goes on top, so a hat or a flower never
  teaches them its colours and a pin the accessory check keeps 3 px off the
  picture is never recoloured as hair. The layer's own colours are learnt
  from confirmed pixels where the picture is smooth (5 × 5 luma deviation
  under 16: antialiased line art confirms a little of every grey), trimmed
  to their 3rd–97th brightness percentiles (sample: luma 31–65; silver
  131–229), with their hue (colour less luma) per luma bin. An unconfirmed
  solid pixel moves toward them by how far its luma lies above that range
  (fully from 16 over), below it (fully from 40 under) or its hue from
  theirs (12–24 away), but only while it is greyer than their hue at its
  luma (4 under its norm, none from 8 over; at least norm 12 counts as
  grey, since the sample's black hair has 1.6 and its fill 3): a more
  colourful pixel, at any brightness, is an ornament (silver's flowers, a
  red pin on lavender hair); and not when it is as dark as line art below
  the range (none under luma 48, or the range's bottom less 24 on darker
  hair, fully from 24 above that), so dark line art in hidden strands
  stays. The translucent fringe within 2 px of moved pixels moves too. A
  mover inside the range keeps its luma and takes the confirmed hue there;
  the movers above it take the confirmed colour of their brightness rank
  among themselves over the top `reach` of the trimmed colours, `reach`
  rising (smoothstep) from none where their median lies a quarter of the
  range's width over its top to all of it a whole width over (the sample's
  fill, two widths over, keeps its shading over the whole range; silver's
  hidden highlights, a tenth over, stay at its top), and those below
  likewise at the bottom. *(Revised after review: the ornament guard
  spared only the hue term, so a red pin darker than lavender hair or a
  gold one brighter was painted over; every pixel 40 under the range moved
  fully, line art most; every mover took the colour of its rank among all
  movers, so a hidden highlight just over the hair's brightest spread over
  the whole range, its edge turning into the darkest shadow, a dark ring;
  and the bangs learnt their colours with their headwear in them.)*
  `mapping.json` says what moved: the sample's back hair 83 363 source px
  (of 1879 confirmed), silver's 21 843 (hidden bright highlights under the
  bangs, toned down slightly; its line art now stays) and 2217 of its bangs
  (620 before; of the 1446 that change, 659 lie under the flowers, which
  go on top afterwards).

### 3.2 Measurements

`box(role, a)`: the tight box of pixels with alpha ≥ `a`. Crop boxes use
`a = 8`. Landmark boxes `lbox(role)` use `a = 128`, falling back to `a = 8`
when that is empty; every `eye`, `iris`, `lash`, `brow`, `nose` and `mouth`
box below (`lash.y1`, `lash_w`, the brow's centre, ...) is an `lbox`.

| name | definition |
|---|---|
| `axis_x` | mean x-centre of `box(eye_L,128)` and `box(eye_R,128)` (the face centre line; robust to ears and asymmetric hair) |
| `face_w` | width of `box(face, 128)` |
| `eye_y` | mean y-centre of the iris boxes, else of the eye-white boxes |
| `eye_box[s]` | `lbox(eye_s)`; `eye_w`, `eye_h` its size |
| `iris_w[s]` | width of `lbox(iris_s)`, else `0.46 · eye_w` |
| `chin_y` | lowest opaque (`≥128`) face row within `|x − axis_x| ≤ 0.15 · face_w` |
| `hh` | `max(1, chin_y − eye_y)`, the head unit; most amplitudes scale with it (sample ≈ 190 px) |
| `mouth_box` | `lbox(mouth)`; `mouth_c`, `mouth_w`, `mouth_h` |
| `lip(x)` | the closed mouth's parting line (own): the parabola `k₀ + k₁·u + k₂·u²`, `u = (x − mouth_c.x)/(mouth_w/2)` clamped to `±1`, fitted by weighted least squares to each column of `mouth_box` at the mean height of its darkest pixels (darkness: alpha × (255 − luma) over every pixel of alpha ≥ 8, the darkest and those within 90 % of it), each column weighing its darkest darkness squared; kept inside `mouth_box`'s rows. The tilt `k₁` stays only when it leaves under half the level curve's weighted squared error. A drawn smile parts along its curve, a slanted (3/4-view) stroke along its slant, a ring or a blob level about its middle (an unconditional tilt made the sample's small ring part on a slant). *(Revised after review: the fit read only pixels of alpha ≥ 128, so where cleanup left silver's stroke faint, alpha 18–90 across its middle, the line followed the top of the opaque lower lip 3–4 px below it, and the level parabola could not follow the slant; opened, the interior's top edge cut across the stroke and its corner stuck out past it. The middle still sits on the lip there, 1–2 px under the faint stroke: a parabola through the clear sides passes there too.)* |
| `nose_at`, `nose_top` | centre and top of `lbox(nose)` |
| `face_top` | top of `box(face, 128)` |
| `hair_*_box` | crop boxes of the hair layers |
| `shoulder_y` | first body row, from the top, whose span from leftmost to rightmost pixel with alpha ≥ 128 exceeds `1.5 · face_w`; else `chin_y + 0.5 · hh`, or the body crop's middle row when that lies at or below the body's bottom (a close-up), so the body's weight still falls to 0 there (3.7) |
| `root_y[s]` | for `hair_side_s`: first row with an opaque pixel not covered by opaque `hair_front`, else top + ¼ of its box |

Reject (with `RigError`) a canvas side outside `1..=16384` (the format's
limit, checked before any work; it used to surface as an invalid model
after all of it), a required layer with no pixel of alpha ≥ 8, a face
narrower or shorter than 24 px (Iki's check; the height was added after
review), `eye_L` not to the right of `eye_R` (the character's
left eye is on the viewer's right), or a mouth above the eyes. An optional
layer with no pixel of alpha ≥ 8 is treated as absent, and so are arms
without a body (they have nothing to ride); the report says why.

### 3.3 Meshes and atlas

- **Sprites**: every used layer cropped to its alpha-8 box (a role whose box
  is empty is skipped); the synthesized `mouth_inner` (3.6) is one more
  sprite. Shelf-pack them, tallest first, into pages of at most 2048 × 2048
  (as many pages as needed), each sprite's origin and padded size a multiple
  of 8 px with at least 8 px of transparent gap to its neighbours, so the
  renderer's four mip levels (section 4) never blend two sprites. A sprite
  too big for a page is scaled down uniformly to fit; `Options::texture_scale`
  (in `(0, 1]`) scales every sprite (e.g. 0.5 for the web), resampled with
  premultiplied alpha. Scaling changes only texture resolution: positions stay
  in canvas pixels and UVs stay normalized. Each page is trimmed to the
  extent its sprites use (still a multiple of 8).
- **UVs**: a vertex at canvas `(px, py)` of a part whose crop box starts at
  `(cx0, cy0)` with size `(cw, ch)`, and whose sprite content sits at
  `(sx, sy)` with size `(sw, sh)` on a page of `W × H`:
  `u = (sx + (px − cx0)·sw/cw) / W`, `v = (sy + (py − cy0)·sh/ch) / H`.
  Transparent texels may keep any colour: the renderer premultiplies, so
  nothing bleeds.
- **Grid mesh** over the crop box: `cols = clamp(⌈cw / cell⌉, min, max)`,
  likewise rows, two triangles per cell. Drop cells with no texel of alpha
  ≥ 8 within 2 px of the cell (in the layer), drop unused vertices and
  reindex; a part left with no cell is skipped. Cell targets:

| roles | cell | min..max cells |
|---|---|---|
| eyes, irises, lashes, brows, nose, blush | `hh/12` | 2..12 |
| mouth | `hh/12` | 2..12 rows, 8..12 columns (own: a smooth parting and opening on a small mouth) over the lips' landmark box, plus a column out to faint paint more than a column past it (a stray speck spread the columns over the crop and left the lips three), plus the lip-line cut (3.6) |
| face | `hh/7` | 4..24 |
| hair_front | `hh/8` | 3..40 (split locks bend smoothly) |
| hair_side | `hh/10` | 3..24 (rows matter for sway) |
| hair_back | `hh/3.5` | 3..18 |
| body, arms | `hh/4` | 2..16 |
| eyewear | `hh/16` | 2..48 (own: one frame spans both eyes, and the turn's field curves across it; cells without paint drop, so a thin frame keeps only those along it: the sample's, 198 vertices) |

### 3.4 Parameters and deformer tree

Declare the standard parameters (1.3) whose parts exist: always the head
angles, both eyes, mouth open and form, and breath; gaze with irises; brows
with brows; cheek with blush; body angles with a body; `HairFront` with
`hair_front`, `HairSide` with a side lock, `HairBack` with `hair_back`, and
`AmbientSway` with any hair. The rigger also declares parameters of its own
(not Live2D standard ids; `profile::CUSTOM_PARAMS`) where a part's morph
uses one: `ParamEyeLSmile` and `ParamEyeRSmile` (Live2D's ids for the eye
smile, `0..1`) with eyes, `ParamMouthWidth` (`−1..1`, for vowels) with a
mouth, and `ParamHairSideL`, `ParamHairSideL2`, `ParamHairSideR`,
`ParamHairSideR2` for locks split from the bangs (3.6), each `−1..1`,
default 0, which physics drives.

Deformers, parents first:

```
body_warp       warp      root        members: body, arm_L/R          body motion (3.7), grid hh/8          [body]
upper_body      rotation  root        pivot (axis_x, H)               carries everything above the neck (3.7)
└ head          rotation  upper_body  pivot (axis_x, chin_y)          AngleZ roll (3.5)
  ├ face_turn        warp  head       members: face, blush_L/R                grid hh/10
  ├ eye_L_turn       warp  head       members: eye_L, iris_L, lash_lower_L, lash_L   hh/16
  ├ eye_R_turn       warp  head       members: eye_R, iris_R, lash_lower_R, lash_R   hh/16
  ├ brow_L_turn      warp  head       members: brow_L                         hh/12
  ├ brow_R_turn      warp  head       members: brow_R                         hh/12
  ├ nose_turn        warp  head       members: nose                           hh/16
  ├ mouth_turn       warp  head       members: mouth_inner, mouth             hh/16
  ├ eyewear_turn     warp  head       members: eyewear                        hh/16
  ├ hair_front_turn  warp  head       members: hair_front, hair_side_L/R      hh/8
  └ hair_back_turn   warp  head       members: hair_back                      hh/3
```

(`H` is the canvas height.) The head does **not** hang from `body_warp`: the
engine sends every point through every ancestor (2.4), so a head inside the
body's lattice would be bent by the body's vertical gradient (the breath, the
shoulders' fade). Instead `upper_body` repeats, as one rigid transform, what
`body_warp` does at the neck (the axis on its top rows, 3.7), and the head
hangs from that. Without a body
there is no `body_warp`, and `upper_body` keeps only the breath. Without
`hair_front`, side locks hang from `face_turn`.

**Rects.** A warp's rect covers everywhere its members' vertices can be when
they reach it, that is after their own morphs (which run before the warp):
the union of the members' crop boxes (for `mouth_inner`, its open box) and,
for every member vertex `(x, y)`, the box
`[x + Σₘ minₖ dx, x + Σₘ maxₖ dx] × [y + Σₘ minₖ dy, y + Σₘ maxₖ dy]` (sum
over the vertex's morphs `m`, min/max over each morph's keys `k`); then grown
by `0.05·hh`. So no child point is ever outside its warp, whatever the
parameter combination. Every lattice lies on a fixed grid, and its rect
grows outward to whole cells of it, so its control points are grid points:
`body_warp`'s on the body's grid (3.7: lines through `(axis_x, H)`,
`hh/8` apart), a turn warp's on its family's grid (3.5): lines through the
head's centre, `cell` apart (the table's `hh/k`). Either grid is coarser
if the canvas would need more than 160 cells across twice its larger
side.

**Turn keys.** Every `*_turn` warp carries one 2D morph: axes `AngleX` stops
`[-30, 0, 30]` and `AngleY` stops `[-30, 0, 30]`; key `i + 3j` (i over X, j
over Y) holds, for each control point `p`, the projection offset of 3.5 at
`a = X[i]/30`, `b = Y[j]/30`, the corners turning and pitching together.
Key 4 (rest) is zero. Between keys the engine blends linearly, a chord of
the rotation's arc (at half a turn a point 180 px from the axis lands
about 4 px inside the arc), which does not show.

**Stops.** Every morph whose parameter rests inside its range uses a stop at
the rest value with an all-zero key (e.g. `[-10, 0, 10]`): a rotation's
offsets are not linear in its angle, so `[-10, 10]` alone would not give zero
at rest.

### 3.5 Head turn, nod and roll

*(Revised after the first visual review: v1's turn was translation
parallax, the plate sliding `0.12·hh` with every feature sliding over it by
its depth; the user found turns and nods flat, since the face's outline
never changed.)* A turn is a pseudo-3D projection, this design's own. The
head is an ellipsoid fitted to the face; each turn warp's control points
are lifted onto their family's surface, rotated, and projected back
orthographically, and that projection, less the rest point, is the key's
offset (`turn.rs`).

**The head.** `half_w` is half the face's widest opaque row (leftmost to
rightmost pixel of alpha ≥ 128) from its top down to `0.25·hh` above the
eye row, where ears usually start (silver 184 px, the sample 182.5; without
such rows `0.4·face_w`), and at least `0.25·face_w` *(revised after
review: a face layer left unpainted under the bangs, its forehead a sliver
there, shrank the head and its turn to that sliver)*. The ellipse is
centred at `axis_x` midway between the face's top and the chin, with
semi-axes `R_x = 1.1·half_w` and `R_y = 1.15·(chin_y − face_top)/2` (span
at least `hh`), so the face's own edges sit inside its rim, where the
surface still has depth; its depth at the centre is
`R_z = min(0.8·half_w, 1.2·R_y)`: the surface's slope down the face, up to
1.6 `R_z/R_y` (1.15 times that on the bangs' shell), then stays under 2.2,
so a nod keeps every cell at 0.4 of its height and the frame pin's
inversion converges *(revised after review: on a face three times wider
than tall a nod folded the face and the bangs)*. For a point `p`, `(u, v)` are its offsets
from the centre over the semi-axes and `r = √(u² + v²)`.

**The surface.** `z(p) = R_z·g(r)`, `g` a sphere `√(1 − r²)` out to
`r = 0.8`, then a cubic easing to 0 with a level tangent at `r = 1.3`. A
sphere's slope grows without bound at its rim, where the turned far side
folds over itself; the easing keeps the slope under 1.6 (the far side
keeps 0.4 of its width at a full turn) and meets the flat outside
smoothly. Past `r = 1.3` a point moves as the point where its ray from the
centre meets the `r = 1.3` ellipse does, at depth 0: the field stays
bounded and smooth however far a lattice reaches (bangs falling to the
shoulders do not shrink toward the head).

**Families** (depths in shares of `R_z`):

| warp | surface |
|---|---|
| `face_turn` | the surface |
| `eye_*_turn` | the surface `+ 0.03` |
| `brow_*_turn` | `+ 0.06` (the brow ridge) |
| `mouth_turn` | `+ 0.05` |
| `eyewear_turn` | `+ 0.08`, the nose's bridge (its lift at its top): glasses rest there, in front of the eyes and the brows and behind the nose's tip, and lead the eyes by `0.05·R_z·sin 25°` on a full turn (3 px on the sample) and `0.05·R_z·sin 15°` on a nod. Own. A rigid plane at the bridge's depth was weighed: it narrows a lens to `cos 25°` of its width while this surface widens the near eye to 1.07, and by the sample's measurements the near eye's outer corner would reach the rim at a full turn; on the surface the glasses stay registered with the eyes. Toward the rim the lift is at most two thirds of the bangs' lead over the face there (`0.1·z(p)` against the bangs' `0.15·z(p)`), which takes over where the surface's depth falls under 0.8 (`r` 0.6): the end pieces and temples, which the bangs are drawn over, settle onto the surface behind them, and past its edge move as the face does; the lead over the eyes falls to 1.5 px at the sample's outer eye corners (`r` 0.84) *(revised after review: a constant lift led the bangs past `r` 0.85, against the order they are drawn in, and floated the temples 5 px ahead of the ears on the sample's full turn)* |
| `nose_turn` | `+ 0.08` at the top of the nose box, rising (smoothstep) to `+ 0.25` at its bottom: the tip leads the bridge; the rise spans at least `0.15·R_z` up from the bottom, so a small nose (a dot, a dash) moves as its tip *(revised after review: across a 4 px dash the whole rise fell in one lattice cell, which a turn sheared and a nod squeezed flat, and on a head wider than 1.7 hh flipped)* |
| `hair_front_turn` | `1.15·z(p)`: over the forehead the bangs ride in front of it and lead it; beside the cheeks, where the surface has turned away, a lock moves as the cheek's edge does *(revised: on a 10 % larger ellipse the locks led the cheeks' edges and slid over the near cheek)* |
| `hair_back_turn` | every point moves as the point `0.15·R_z` behind the centre does: the other way from the face, the same everywhere |

**The rotation.** With `a = AngleX/30` and `b = AngleY/30` at a key, yaw
`θ = 25°·a` and pitch `φ = 15°·b` (the angles the picture shows, not the
parameter's 30; tuned by eye). A point at `(x, y, z)` from the centre
pitches first, `y₁ = y·cos φ − z·sin φ`, `z₁ = y·sin φ + z·cos φ` (a
positive pitch raises the front), then turns, `x₂ = x·cos θ + z₁·sin θ` (a
positive yaw carries the front to the viewer's right), and lands at
`(x₂, y₁)`. So at a turn the front moves most, the near half of the face
widens and the far half narrows (the far eye to about 0.75 of its width,
the near one to 1.07), the face's outline moves with the surface under it,
the near side uncovers the hair behind it, and the nose leads; at a nod the
features shift on the sphere while the forehead and the chin foreshorten.
On silver at `AngleX 30` the face's centre moves 61 px, its far edge 13 px
and the nose 75 px (v1: 23, 23 and 62).

**Lattices.** Every turn warp's lattice lies on its family's grid (3.4), so
the field the engine evaluates, bilinear between control points that are
grid points, is known before the warp's rect is: `Turn::field` is that
field (between keys, the keys blended as the engine blends them, a chord
of the rotation), and the frame pin below inverts it exactly (it inverted the
analytic field before, about 0.6 px off on bangs). The grids are fine
where the surface curves (the face `hh/10`, about 25 × 25 cells; the bangs
`hh/8`) and on small features and the glasses (`hh/16`; the glasses' grid is
the eyes', so their lattices share control points), coarse on the even back hair.
These are the cells on a canvas small enough; no grid is finer than twice
the canvas's larger side over 160 cells (6), so on the sample's 1100 × 1189
canvas (hh 195) the eyes', the nose's, the mouth's and the glasses' grids
are 14.9 px, `hh/13` rather than `hh/16` (the face's, the brows' and the
bangs' are coarser and keep theirs), and they still share their grid
lines. A
test checks that no key of any family, alone or blended halfway with its
neighbours, leaves a lattice cell under 0.2 of its area out to 600 px from
the centre, and the fold check (3.9) finds no fold in any part of either
real set.

**Roll.** `head` carries a rotation morph on `AngleZ`, stops `[-30, 0, 30]`,
angles `−R, 0, R` with `R = 12.5°` with a body (`upper_body` adds the other
`1.5°`, 3.7) and `R = 14°` without. Hair hangs instead of swinging like a board:
part morphs on `AngleZ` (stops `[-30, 0, 30]`) rotate each vertex by
`−(v/30)·14°·g(y)`, a share `g` of the head's world roll (as Iki's
`tiltHang` takes `ROLL_DEG`), which the head's roll then turns back:

- `hair_back`: about `(axis_x, chin_y)`, `g = 0.35·smoothstep(chin_y, bottom, y)`
  with `bottom` the crop's bottom; no hang if `bottom ≤ chin_y`.
- `hair_side_s`: about `(crop centre x, root_y)`,
  `g = 0.45·smoothstep(root_y, root_y + 0.2·hh, y)`.
- Bangs do not hang.

The hang keys sit at `[-30, 0, 30]`; between them a rotation's offsets
drift off the arc by a pixel or two, which on hanging hair does not show (on
hair cut by the frame it does, below).

**Hair cut by the frame** (this design's own, after the first visual check).
A bust crop often cuts long hair at the canvas bottom; hung from the head,
that cut edge swung up on a roll and opened a gap in the picture (silver's
back hair at `AngleZ ±30`). A hair layer whose crop reaches the canvas
bottom (`y1 ≥ H − 1`) therefore gets, instead of its hang morph, pin morphs
that blend it from its own motion to the body's. At a pose, the part alone
would take a vertex at `p` to `f = p + h + d`, `h` its hang above (about its
own pivot: a lock still turns about its root) and `d` its sway (3.6). The
pin takes it to `f + share(y)·(C⁻¹(B(p) + d) − f)`, where `C` is the part's
head chain at that pose (its turn warp's field as the engine evaluates it,
`Turn::field`; the head roll; `upper_body`), inverted exactly for the
rotations and by fixed-point iteration for the warp (until a step moves
under 0.001 px, at most 64 steps; the fields' gradients stay under about
0.7; four fixed steps left 1.4 px on v1's steepest bangs field), and `B` is where `body_warp`
takes `p` (its row weight `w(y)` to the crop's bottom; without a body,
nowhere). The sway is added in the world, so a swaying cut edge slides along
the frame instead of tipping up with the roll. `share =
smoothstep(pin_top, H, y)` with `pin_top = chin_y` (locks: the end of their
hang band, at least `chin_y`, or `chin_y` when that end lies within `hh` of
the bottom; kept above `H − 1`, so the ramp never turns over and pins the
part whole). *(Revised after review: a lock rooted near the bottom, under
the bangs, started its ramp a pixel above the bottom, where the head's roll
about the chin, carried down to it, met the body's motion within a row and
flipped it, to −2.9 of its area.)* A key stores that
position less `p + d` (the sway has its own morph).

The pin has one 2D morph on `AngleX × AngleY` (the turn warps' stops) and 1D
morphs on `AngleZ` every 7.5 (`[-30, -22.5, …, 30]`), on `BodyAngleZ` every
5 and, where they exist, on `BodyAngleX/Y` and `Breath`: a rotation's
offsets are not linear in its angle, and with stops `[-30, 0, 30]` the cut
edge rose 2.7 px at `AngleZ ±15`. Morph offsets add but the chain does not
(a roll turns every offset that runs before it: `AngleZ 30` with
`BodyAngleX 10` lifted the edge 4.7 px, with the sway 11 px), so every pair
of these parameters and the part's sway whose combined pose needs at least
0.05 px more than the sum of its two single keys somewhere gets a 2D morph
on stops `[min, 0, max]` holding that difference at its corners (the
products are close to bilinear, so its corners carry it). One exception:
where the turn varies across a row (the bangs' family, over their edge
band), the turn pairs only with the rolls; its pairs with the slides and the
sway change sharply from column to column there, and stacked at a corner of
the parameter box they folded a narrow lock cut by the bottom. Measured on both
real sets, the cut bottom then stays within 0.4 px of the frame at every
key, between keys and at any combination, every head and body angle, the
breath and the sways at their extremes together included (24 px before).
Bangs reaching the bottom get the same pin from the chin down. The pin adds
about 6 % to a model.

A hair layer whose crop reaches the canvas's left or right edge (`x0 ≤ 1`,
`x1 ≥ W − 1`: within a pixel of it, as for the bottom, crop boxes being in
pixel edges; the body's layers likewise, 3.7; silver's back hair runs off
the left edge, whose straight cut swung into view on a roll and on every
idle sway) is held on that side too, by `side(x) = smoothstep(b, 0, x)`
(mirrored for the right edge), `b = 0.5·hh`, at most half the canvas *(the
two bands overlapping on a canvas narrower than `hh` flipped the held
direction at its middle)*. Its
sway (3.6) is scaled by `1 − side(x)`, and it gets the pin morphs above even
when not cut at the bottom (bottom share 0, so only its own hang and sway),
each key then corrected so that where the key's motion would carry a point
in from the edge, its world `x` moves back toward its rest `x` by
`side(x)`: `C⁻¹((Pₓ + side·(pₓ − Pₓ), P_y)) − p`, `P = C(q)` the point
after the bottom pin. Moving out past the edge shows no gap and is left
free: held both ways, a roll's large motion near the edge folded the band
where the hold eases off. Acting only inward, the hold does not add across
keys, so the pair morphs keep it only among the nod and the two rolls
(`AngleY`, `AngleZ`, `BodyAngleZ`) and leave it out elsewhere, as measured:
kept in every pair, random full-range poses brought silver's left edge
26 px in; left out of every pair, the two rolls together brought it 10 px
in, and kept for the turn too, full-range poses went wrong again (the turn
alone carries the edge straight in or out). A cut side then stays within
0.6 px at every key, between keys and at every pair, within 1.4 px at
random full-range poses, and within 3 px with every head and body angle at
its extreme together (silver; 13.6 px before).

### 3.6 Per-role motions (part morphs, before the turn)

`v` is the morph's parameter value at a key; offsets are `(dx, dy)` per
vertex at `(x, y)`. Per eye, `crease = eye.y0 + 0.72·eye_h` (the lid travels
0.72 of the eye's height; own, Iki uses 0.6: the white folds onto the crease
from both sides, and with 0.6 its lower edge rose 0.4 of the eye, cutting
the iris flat at the bottom in half-closed and smiling eyes at `EyeOpen`
0.85); `EyeOpen` is that side's `ParamEyeLOpen` or `ParamEyeROpen`,
likewise for the brow parameters.

- **lids** *(revised after the first visual review: the eyes had no smile,
  the smile expression only narrowed them)*: the eye white and both lashes
  carry one 2D morph on `EyeOpen × EyeSmile` (`ParamEyeLSmile` /
  `ParamEyeRSmile`, Live2D's ids, declared by the rigger, `0..1`), stops
  `[0, 1]` each, key `i + 2j` (`i` over the opening). With `u` across the
  white's box (clamped to `±1`), the smile's **arch**
  `A(x) = crease + 0.1·eye_h − 0.35·eye_h·(1 − u²)` (highest in the
  middle) and the open smile's **lift** `0.3·eye_h·(1 − u²)`:
  - **eye white**: shut (key 0) `dy = crease − y`, folding flat onto the
    crease: the upper lid falls 0.72 of the eye, the lower lid rises the
    other 0.28 (the blink's "lower lid rising a little" was there; the
    smile's lower lid is what was missing); shut and smiling (key 2)
    `dy = A(x) − y`, the `^` of a laugh; open and smiling (key 3) the lower
    half lifts, `dy = −lift·clamp((y − eye.cy)/(eye.y1 − eye.cy), 0, 1)`,
    so the clipped iris loses its bottom, the smiling eye.
  - **lower lash**: as the white's points where it lies: shut onto the
    crease, shut and smiling onto `A(x)`, open and smiling up by the lift
    times the white's factor at its row *(revised after review: lifted
    whole, the lash's corners, which run up the white's sides where the
    white lifts less, floated over the lower iris)*.
  - **upper lash**: shut, `dy = y' − y` with
    `y' = crease + 0.04·eye_h − 0.5·(lash.y1 − y) + 0.3·lash_h·(1 − u'²)`,
    `u' = (x − lash.cx)/(lash_w/2)` clamped to `±1` (the vertices span the
    crop, the box is the landmark box, and a faint tail past it swung up by
    `u'²`): the bottom edge lands just under the crease, the thickness
    halves and the middle sags so the closed lid does not read as a smile;
    shut and smiling, `y' = A(x) + 0.04·eye_h − 0.5·(b(x) − y)`, `b(x)`
    the lash's drawn lower edge in that column (its lowest opaque pixel in
    the box; the box's end columns' past its ends), so each column's lower
    edge lands on the arch without the sag; open and smiling, unmoved.
    *(Revised after review: measured from `lash.y1`, a lash drawn arched,
    its middle about half the eye above its corners, landed its middle a
    fifth of the eye over the arch, and half way through a smiling blink
    skin showed between the lash and the white. The plain blink keeps
    `lash.y1`: there the sag lowers the middle as much again.)*
- **iris**: `clip: [eye_s]`. `ParamEyeBallX` stops `[-1, 1]`:
  `dx = v·0.2·iris_w`. `ParamEyeBallY` stops `[-1, 1]`: `dy = −v·0.1·iris_w`.
  No blink morph: the folding white cuts it away.
- **brow**: `BrowY` stops `[-1, 1]`: `dy = −v·0.15·hh`. `BrowAngle` stops
  `[-1, 0, 1]`: offsets of a rotation about the brow box's centre by
  `θ = −v·15°` for `brow_L`, `+v·15°` for `brow_R` (`+1` raises the outer end).
  If every brow pixel with alpha ≥ 128 (≥ 8 for a brow with none that
  opaque, such as one drawn translucent through the bangs) lies on a face
  pixel with alpha ≥ 128, add `clip: [face]` so a turned brow never shows
  over the hair beside the face.
- **mouth** (a closed drawing opens in two parts along its drawn line;
  `H = clamp(0.6·mouth_w·(1 + k), 0.08·hh, 0.12·hh)` is the open height
  and every point widens by `dx = k·(x − mouth_c.x)`, with
  `k = 0.1 + 0.3·clamp(1 − mouth_w/(0.3·hh), 0, 1)`). `H`, the widening
  and the taper below are this design's own values, not Iki's (Iki opens a
  single drawing to `0.8·width` and widens it 1.2×, i.e.
  `dx = 0.2·(x − c)`); tuned by eye: the cap by `hh` keeps a wide smile
  (silver's 66 px mouth) from dropping its jaw, and the floor and the extra
  widening let a small mouth read when it talks *(revised after the first
  visual review: the sample's 17 px ring opened 10 px; now 15.6 px, and
  23 px wide)*. At `MouthOpenY` 1 a
  point at `x` on the upper lip moves `(dx, −0.15·H·τ(x))`, on the lower lip
  `(dx, 0.85·H·τ(x))`, with the taper `τ(x) = (1 − u²)^0.5` (`u` as in
  `lip`, 0 outside the box): the corners stay shut and the lips part in a
  lens. *(Revised after the integration check: the first version cut the
  drawing along the straight row `L = mouth_c.y` and moved each island as a
  block, so a smile's curve was cut across, the islands showed straight cut
  edges at the corners, and an ellipse floated between them.)*
  - `mouth`: its mesh gets a row on the lip line (the nearest interior row,
    neither the first nor the last, moves to the line's mean height if
    within a quarter cell, else one is added), and that row's vertices are
    duplicated so the cells above and below form two islands; each then
    moves onto `lip(x)`, kept a pixel inside the rows around it, and the UVs
    come from these final positions. `ParamMouthOpenY` stops `[0, 1]`,
    key 1: every upper-island vertex moves as the upper lip at its `x`,
    every lower-island vertex as the lower lip.
  - `mouth_inner`, synthesized: a strip over the mouth's columns, 2 cells
    high, every vertex collapsed onto the parting line at rest. Opened, its
    top row moves as the upper lip and its bottom row as the lower lip (the
    middle row halfway), so it fills the lens between the islands exactly,
    corner to corner. Its sprite is a band `H` tall in the darkest mouth
    colour (lowest `0.299R + 0.587G + 0.114B` among mouth pixels with alpha
    ≥ 128) mixed 50 % with `#7a2a35`, its top 45 % darkening by up to 30 %
    and a lighter tongue (`#c86e6e`, up to 55 %) at the bottom middle, so it
    reads as a mouth rather than a hole; each vertex samples it by its
    column and row, so the shading follows the lens however it opens. Base
    opacity 1. `ParamMouthOpenY` stops `[0, 0.1, 1]`: key 0 opacity 0, no
    offsets; keys 0.1 and 1 opacity 1 with `v` times the full opening. The
    shape opens linearly; the extra stop only makes the interior opaque from
    10 % open (with stops `[0, 1]` a half-open mouth was half see-through).
    Drawn before `mouth`.
  - Both: `ParamMouthForm` stops `[-1, 0, 1]`, key at `v`:
    `dx = v·(v > 0 ? 0.05 : 0.03)·(x − mouth_c.x)`,
    `dy = −v·0.3·mouth_h·(u² − 0.3)`, `u = (x − mouth_c.x)/(mouth_w/2)`
    clamped to `±1` as for the lash (a smile lifts the corners). Every offset depends on `x` alone, so the
    interior and the islands stay together.
  - Both: `ParamMouthWidth` (the rigger's own, `−1..1`), stops
    `[-1, 0, 1]`: `dx = v·(v > 0 ? 0.25 : 0.35)·(x − mouth_c.x)`, a wide
    or pursed mouth for vowels, `x` alone again.
  - **Vowels** (own, tuned by eye; a lip-sync host plays them per syllable,
    2.9; `profile::VOWELS`), the opening scaled by the voice's loudness:

    | vowel | `MouthOpenY` | `MouthForm` | `MouthWidth` |
    |---|---|---|---|
    | a | 1.0 | 0 | 0.1 |
    | i | 0.3 | 0.5 | 0.7 |
    | u | 0.35 | −0.1 | −0.8 |
    | e | 0.55 | 0.3 | 0.4 |
    | o | 0.75 | −0.1 | −0.5 |
  - Later layer sets with `mouth_open` or lip roles replace this path.
- **blush**: base opacity 1; `ParamCheek` stops `[0, 1]`: key opacities
  `0.4`, `1` for a blush layer the set has. A set without one gets a blush
  painted (`blush.rs`; the report's `added`), key opacities `0`, `1`, so
  the model at rest is the picture: under each eye, an ellipse 0.5 by 0.22
  eye widths in radius along the line through the eyes (a tilted head
  tilts it), centred 0.3 eye widths below the eye's lower edge and 0.08
  toward the ear, in the cheek's own skin colour moved 70 % toward
  `[240, 100, 115]`, alpha 0.6 in the middle fading as `(1 − r²)²` to the
  rim and scaled by the face's alpha. A cheek off the face gets none.
- **hair sway**: `ParamHairSide` (side-lock layers), `ParamHairBack`, and
  `ParamHairFront` on bangs cut by the frame, stops `[-1, 1]`:
  `dx = v·0.24·hh·share(y)`,
  `share = clamp((y − top)/(bottom − top), 0, 1)^1.4` over the crop (locks:
  `top = root_y`), times `1 − side(x)` on a layer cut by a side of the
  frame (3.5).
- **bangs and their locks** *(revised after the first visual review: the
  user saw the hair barely move; `hair_front` was one piece, so its locks
  beside the face could only sway with the bangs)*. A decomposed
  `hair_front` is one layer but stays one mesh (no seam can open); its
  vertices get shares of separate sways (`hair.rs`). A column of the crop
  belongs to a lock when its lowest opaque pixel lies over `0.35·hh` below
  the eye row (the bangs end near the eyes); runs of such columns closer
  than `0.03·hh` join, runs narrower than `0.08·hh` are strands of the
  bangs, and the runs right of the axis are the character's left lock
  (`L`), those left of it the right lock (`R`), each spanning its runs
  (bangs between two runs of one side then swing with the lock, which
  folds nothing; neither real set has two).
  Silver: a long left-of-axis lock (x 330–490, to y 1102) and short strands
  right of it (x 670–760); the sample: a lock each side (x 340–470 and
  640–770). A run centred exactly on the axis is `L`'s. A lock swings from
  `root = eye_y − 0.1·hh` (above, it is the bangs' mass, though held: the
  lock's columns take neither sway there, section 6) to its lowest
  paint; its membership is 1 over its columns, easing to 0 (smoothstep)
  over a band outside them, at least `0.35·hh` wide and, down the lock,
  `1.5·(0.22·t^1.4 + 0.12·u^1.4 + 0.12·t_b^1.4)·hh / 0.75` (`t`, `u`, `t_b`
  below, at that row): wide enough that with the lock's two links and the
  bangs at full and opposite the sway's slope across it stays under 0.75,
  so a cell beside the lock keeps a quarter of its width. A sway moves
  points only sideways, so the band's change down the lock is a shear and
  keeps every triangle's area. *(Revised after review: a fixed `0.35·hh`
  band let silver's left lock, swinging against the bangs, flip a strand
  beside its tip to −0.51 of its area, at poses the fold check did not
  take.)* Where the two locks' bands overlap, their memberships are scaled
  to sum to 1, so no sway counts twice. At ±1:
  - bangs, `ParamHairFront`: `dx = v·0.12·hh·t_b^1.4·(1 − m_L − m_R)`,
    `t_b` from the crop's top to the lowest opaque paint outside the locks
    (for bangs drawn translucent all over, their lowest paint at all), `m`
    the locks' memberships;
  - lock `s`, `ParamHairSide{s}` (upper link, its whole length):
    `dx = v·0.22·hh·t^1.4·m_s`, `t` from its root to its bottom;
    `ParamHairSide{s}2` (lower link): `dx = v·0.12·hh·u^1.4·m_s`,
    `u = (t − 0.45)/0.55` clamped at 0.
  Bangs cut by the frame keep the single sway above (the frame pin answers
  one sway).
- **arms**: no motion of their own in v1; they ride `body_warp`.
- **glasses** (`eyewear`): no motion of their own. They ride
  `eyewear_turn` (3.5, at the nose's bridge, settling onto the surface
  toward its rim) and the head's roll, so blinks, the eye smile, the
  gaze and the brows leave them where they are; they clip to nothing and
  mask nothing, so the eye whites still clip the irises alone; drawn over
  the eyes, lashes and brows and under the side locks and the bangs. Every
  other part is rigged exactly as without them.

These morphs run before the turn warp, so a swayed vertex samples the turn
field a little to the side; the field's gradient is small (an error of about
`0.02·hh` at full sway and full turn). Iki avoids even that by baking the
hair's turn as per-vertex morphs; switch to that if it shows.

### 3.7 Body, breath and physics

*(Revised after the first visual review: the body barely moved, a
`0.10·hh` slide at `BodyAngleX ±10`, `0.03·hh` of breath, and nothing in
the idle drove it.)*

`body_warp` follows 3.4 (its members have no morphs, so its rect is their
crops plus `0.05·hh`), on a grid of cells `hh/8` through `(axis_x, H)`, so
a cut bottom lies on a grid row and the field the engine evaluates is known
in advance (`Torso::field`, which the frame pin rests hair on; between keys
it blends the keys as the engine does: the pin asks about `BodyAngleZ ±5`,
between this warp's keys, where the motion at the value itself, a lean's
arc rather than its chord, rests hair 0.3 px off the body on silver's
shoulders). Row weight
`w(y) = 1` at or above `top`, else
`1 − smoothstep(top, body_bottom, y)`, 0 from `body_bottom` down, so a
waist cut at the canvas edge stays put. `body_bottom` is the last grid row
at or above the crop's bottom, not the bottom itself: a vertex on the cut
lies in the cell below that row and blends it, so a moving row there lifted
the cut half a pixel. `top` is `shoulder_y`, or `body_bottom` less
`max(0.3·hh, 2 cells)` when that is higher *(revised after review: a
shoulders' row measured in the body's last cell, a crop showing only their
top, took the whole motion up in that one cell and folded it)*.

Each body motion is stated once (`BODY_MOTIONS`) as a pose at a key: a
slide (hh), a lean (degrees about `(axis_x, H)`), a twist and a chest
widening. At control point `p` it moves `body_warp` by `w(y)` of it:

- **twist** by `ψ` degrees: the torso is a cylinder about the axis, of
  half-width `torso_half_w` (half the body's opaque span on the shoulders'
  row) and depth `0.5·torso_half_w`, its depth across the head's surface
  profile `g` (3.5); `dx = (x − axis_x)·(cos ψ − 1) + depth·g(|x − axis_x|/half)·sin ψ`,
  past `1.3` half-widths as the edge (bounded). The chest turns, the
  shoulders' ends barely move.
- **lean**: the rotation of `p` about `(axis_x, H)` by `w·angle`.
- **slide** `w·offset·hh`; **widen** `w·k·(x − axis_x)`.
- A body cut by the canvas's left or right edge (any of `body`, `arm_*`
  reaching it) is held there *(was deferred: silver's hand and lantern moved
  in from its right edge by 20 px at `BodyAngleX ±10` and 49 px with every
  angle at its extreme)*: a key's `dx` that moves a point in from that
  edge is scaled by `1 − side(x)`, `side` rising from 0 at
  `FRAME_SIDE_BAND` hh in, or three grid cells in where the grid is coarser,
  to 1 one grid cell in from the edge (a vertex on the edge then blends two
  held control points). *(Revised after review: a small head on a big
  canvas coarsens the grid to twice the canvas over 160 cells; with the
  band inside the held cell the step turned over, the whole torso froze
  against moves in from that side, and the head moved on 39 px off the
  neck.)* Moving along the edge or
  out past it shows no gap and is kept: held both ways, a lean toward the
  edge squeezed the cells beside it to 0.11 of their area. Silver's cut side now stays within
  2.4 px at every corner of the head, body, eye and mouth parameters.

`upper_body`, which carries the head, takes at each key the motion of the
neck, the axis at or above `top`, where `w = 1`: the slide plus the
twist's `depth·sin ψ`, and the lean as its angle, at the head's share. So
the neck and the chin always move together.

| parameter, stops | pose at `v` | head share |
|---|---|---|
| `Breath [0, 1]` | slide `(0, −0.03·v)`, widen `0.015·v` | ⅔ |
| `BodyAngleX [-10, 0, 10]` | twist `(v/10)·10°` | 1 |
| `BodyAngleY [-10, 0, 10]` | slide `(0, −(v/10)·0.08)` (− bows) | 1 |
| `BodyAngleZ [-10, 0, 10]` | lean `(v/10)·5°` | 1 |
| `AngleX [-30, 0, 30]` | twist `(v/30)·0.35·10°` (the body follows the head) | 1 |
| `AngleY [-30, 0, 30]` | slide `(0, −(v/30)·0.25·0.08)` | 1 |
| `AngleZ [-30, 0, 30]` | lean `(v/30)·0.3·5°` | 1 |

The head's own roll is then `14° − 1.5° = 12.5°` (3.5). Following the
head's angles, the body sways with the idle's head drift (2.7); the idle has
no body channel of its own (6).

**Neck.** The neck's top follows the head: one more `body_warp` morph on
`AngleX × AngleY` (keyed like the turn warps) moves a point by
`0.5·smoothstep(shoulder_y, chin_y, y)` of the face's turn offset at the
chin `(axis_x, chin_y)` (3.5), held at a cut side like the rest, so the
neck bends under a turned or nodding chin instead of standing still under
it. *(Iki also narrows the turning torso by 5 %; the cylinder does that.)*

A test evaluates every key and checks that a control point on the axis at
`w = 1` and a point riding `upper_body` move alike (the breath by its
share); others check that each body motion moves the neck by at least
`0.07`–`0.1·hh`, keeps the cut bottom on the frame, and holds a body cut by
a side (on a coarse grid too, with the neck moving as the chin does); a
body whose shoulders' row lies at its cut bottom folds nothing.

Physics rigs (normalized: output `±1` is the full sway of 3.6, so Iki's scales
divide by its ±20 sway range):

Revised after the first visual review (v1's were Iki's and the hair barely
moved): larger output scales, less damping, the body's twist and lean as
inputs, and a chain per split lock. `B` stands for BodyAngleX (0.4, lag)
and BodyAngleZ (0.4, lag); inputs the model does not declare are left out
(a rig left with none is dropped).

| rig | inputs (weight, mode) | output, scale | mass, stiffness, damping |
|---|---|---|---|
| `hair_front` | AngleX (1, lag), AngleZ (0.64, lag), `B`, AmbientSway (0.3, follow) | `ParamHairFront`, 1.0 | 1, 77, 6 (f₀ 1.4 Hz, ζ 0.34) |
| `hair_side` | AngleX (1, lag), AngleZ (0.64, lag), `B`, AmbientSway (0.3, follow) | `ParamHairSide`, 0.9 | 1, 50, 5 |
| `hair_side_L` | AngleX (1.3, lag), AngleZ (0.8, lag), `B`, AmbientSway (0.35, follow) | `ParamHairSideL`, 1.0 | 1, 38, 3.6 (f₀ 1 Hz, ζ 0.29) |
| `hair_side_L2` | ParamHairSideL (1, follow), AngleX (0.5, lag) | `ParamHairSideL2`, 1.0 | 1, 26, 3 |
| `hair_side_R` | as `L`, AmbientSway 0.3 | `ParamHairSideR`, 1.0 | 1, 42, 3.8 |
| `hair_side_R2` | ParamHairSideR (1, follow), AngleX (0.5, lag) | `ParamHairSideR2`, 1.0 | 1, 29, 3.2 |
| `hair_back` | AngleX (1, lag), AngleZ (0.4, lag), `B`, AmbientSway (1.73, lag) | `ParamHairBack`, 0.6 | 1, 32, 4 (f₀ 0.9 Hz) |

**Two-link locks.** The engine's springs are one-dimensional, but rigs
step in model order and a rig reads an earlier rig's output of the same
frame (2.6), so a lock's lower link is a second, softer spring that
follows the upper link's output (and lags the turn a little): the tip
trails the lock and whips past it, with no engine change. The two locks'
springs differ slightly, so they do not swing in step. Turning the head
from 0 to 30 in half a second, the springs peak at 0.30 (bangs, about 7 px
at their tips), 0.54–0.57 and 0.66–0.67 (locks: about 40 px at a long
lock's tip) and 0.30 (back hair); a real-set test keeps every peak between
0.15 and 0.95. A still render (`vts render --param`) shows settled springs,
so physics shows only in time: `vts render --motion` (3.9).

### 3.8 Expressions

A default set with descriptions an LLM can pick from (a starting point; tune
by eye). Parameters the model does not declare are dropped, and an expression
left empty is dropped, as is one whose look rests on parameters the model
declares none of (Iki's `needs`): `sad` and `angry` on the brows, `shy` on
the cheek, `laugh` on the eye smiles, since an LLM choosing by description would otherwise get a plain
frown for "angry" or a small smile for "blushing". (See-through layer sets
have no blush layer; until the rigger painted one, their models had no
`shy` and a smile without its flush.) `L/R` means both sides.

| id | parameters (value, blend) |
|---|---|
| `smile` | MouthForm (1, overwrite), EyeL/RSmile (1, overwrite), EyeL/ROpen (0.8, multiply), Cheek (0.4, add), BrowL/RY (0.2, add) |
| `laugh` | MouthForm (1, overwrite), MouthOpenY (0.6, overwrite), EyeL/RSmile (1, overwrite), EyeL/ROpen (0, overwrite), Cheek (0.6, add), BrowL/RY (0.3, add); needs the eye smiles |
| `sad` | MouthForm (−0.7, overwrite), BrowL/RAngle (−0.6, overwrite), BrowL/RY (−0.2, add), EyeL/ROpen (0.85, multiply) |
| `angry` | BrowL/RAngle (0.8, overwrite), BrowL/RY (−0.4, add), MouthForm (−0.5, overwrite) |
| `surprised` | BrowL/RY (1, overwrite), MouthOpenY (0.4, overwrite) |
| `shy` | Cheek (1, overwrite), MouthForm (0.3, overwrite), EyeBallY (−0.3, add) |
| `eyes_closed` | EyeL/ROpen (0, overwrite) |

**How a smile reads.** Three things made the smile look unnatural on a
See-through layer set, and the rigger answers each:

- *The lid.* A smiling open eye lifts its lower lid (the white's lower
  half rises into an arc, `SMILE_LIFT` 0.35 of the eye's height, and the
  iris loses its bottom). Without a drawn lower lash that edge is nothing,
  and the eye looked cut off. An eye whose lower lash is absent or spans
  less than 0.4 of the eye's width gets a lid line painted along its
  white's lower edge (`lid.rs`): 0.05 of the eye's height thick in the
  middle, fading to the corners, in the upper lash's colour. It follows
  the white as a lower lash does and shows only while the eye smiles open
  (its opacity is 0 at the other three keys of `EyeOpen × EyeSmile`), so
  the model at rest is still the picture. The report lists it as added.
- *The mouth.* The corners' lift was 0.3 of the mouth's height, which on a
  mouth drawn as a line is 2 px. It is now at least 0.22 of the mouth's
  width, and the smile widens the mouth by 0.12 (was 0.05).
- *The lift's limit.* 0.4 of the eye's height folds an eye's triangle when
  the head is turned 30° (the fold check); 0.35 does not.

What the rigger does not do: draw what the picture does not have. A mouth
line with a faint middle stays so, and an open mouth shows the painted
interior, not teeth.

### 3.9 Checks, report and tests

- Morph offsets are rounded to 1/100 px (a smaller file, a byte-stable
  re-rig); then validate the model before returning it (`Model::validate`).
- Fold check (diagnostic, like Iki's `folds.ts`; needs `vts-engine`, which
  `vts-rig` then depends on; skipped with `Options::check_folds = false`):
  evaluate, as Iki's `foldPoses` does, the rest pose, every parameter alone
  at its min and its max, every corner of the parameter box (head angles ×
  body angles × eyes × mouth open × mouth form × breath: a smile while
  lip-syncing, the breath on a bowing body), every corner of the head's turn
  and nod with the eyes' opening and smile and the mouth's opening, form and
  width (a laugh, a vowel over a smile), and the corners of the head and
  body angles and the breath with every hair sway (`ParamHair*`, the split
  locks' links included) at its min, then its max (what the sway stacks on,
  on hair cut by the frame above all), every corner of the head's turn and
  nod with the brows' rise and tilt and the gaze, and every pattern of the
  sways as physics drives them, crossed with the head's turn, nod and roll
  at their min, rest and max: each spring on its own and each split lock's
  two links independently, each at its min, rest or max (the bangs at
  1.4 Hz drift out of phase with a lock at 1 Hz, and a lock's lower link
  lags its upper and whips past it), crossed only among the sways that move
  a part together (both key a morph of it or of a deformer above it: the
  bangs' sway and their split locks' links, all on `hair_front`; the check
  is per part, so crossing the back hair's sway with the bangs' added
  poses, not coverage), and 512 random poses over the whole box from a
  fixed seed (physics and the idle drive every parameter continuously and
  independently, so a fold between the corners would ship); a parameter at
  its rest value is no part of a pose when they are deduplicated. 10 229
  poses for either real set (10 183 before the nod joined the sways'
  patterns, which were crossed across parts then; 2871 before the sway
  patterns, which a lock swinging against silver's bangs, a strand flipped
  to −0.51, showed were missing, and the random poses), and
  report triangles whose signed area flips or falls below 10 % of rest (a
  NaN ratio, which finite frames cannot give, would count as the worst),
  one line per part (how many triangles, the worst one, its ratio and
  pose). Skip the intended closures (eye whites and lower lashes at a pose
  where their eye is not fully open, `mouth_inner`) and triangles of rest
  area below 0.01 px². The check tests part triangles, not warp lattice
  cells (Iki's `refuseFold` tests those for the body): a folded cell shows
  only through the vertices it moves, which the triangles see.
- Fill the `Report` (`vts_rig::Report`, `#[non_exhaustive]`): the
  measurements, each part (parent, vertex and triangle counts, page), the
  atlas page sizes, the warps, every dropped role or motion (absent roles,
  parameters left undeclared, expression parameters dropped), warnings, the
  number of fold-check poses and the folds. `vts rig` prints it and writes it
  as JSON beside the model, `mika.vts.json` → `mika.rig.json`, so models
  written to one directory (e.g. a desktop and a half-scale web build) keep
  their own reports. It names the model after its file (`mika`; `--name`
  overrides) and passes `--texture-scale` through.
- Warnings (this design's own thresholds) flag layers that rig but look
  wrong, so the "check motion" step looks at them; cleaning pixels is not the
  rigger's job: a layer with no pixel of alpha ≥ 128 (landmarks fall back to
  the faint box); a nose box over `0.12·hh` (silver's split left a 36 px skin
  disc that slid over the face on a turn; the See-through mapper now turns
  it back into the picture's soft nose shading, which still spans
  `0.16·hh` at alpha 128, so the warning stays for that set); eyes whose
  centres differ by over `0.15·hh`; a mouth wider than half the face; an
  iris wider than 1.1× its eye white; a brow below its eye; an eye, iris,
  brow, nose, mouth or the glasses centred outside the face's crop; glasses
  centred more than `0.35·hh` from the eye row (pushed up onto the forehead
  or the hair, they would not ride at the nose's bridge; the face's crop
  reaches the hairline under the bangs, 1.2 hh above the sample's eye row,
  so it never caught them; the sample's sit 0.18 hh below) or with more
  than half of their opaque pixels under the bangs (drawn over them, the
  bangs would hide glasses the picture shows over the bangs; the sample's:
  31 %, where strands cross the frames and over the ear); a chin closer than 20 % of the face's
  height to the eye row; and, in `hair_front`, `hair_back`, `body` and
  `face`, a separate opaque island of at least 1 % of the layer whose mean
  luma differs from the main island's by 100 or more (the sample's grey
  headwear blob in `hair_front`, which the See-through mapper now drops
  because the source picture does not show it). Layer sets from other
  sources get no such cleanup, so the warnings stay.
- Key no mask part's opacity (1.8): parts that something clips to (the eye
  whites, the face) keep their base opacity.
- Tests: synthetic layer sets (rectangles, as in `vts-layers`'s See-through
  tests) for each rule above (the white collapses at `EyeOpen 0`; the nose
  moves more than the plate at `AngleX 30`; the projection is the identity
  at rest, mirrors left and right, narrows the far half and widens the near
  one, keeps a lock beside a cheek with the cheek, foreshortens on a nod,
  stays bounded far away and folds no lattice cell at any key or halfway
  between; the engine moves every head part by exactly `Turn::field`;
  physics outputs exist; every child
  point lies inside its warp at every key; frame-cut back hair, bangs and
  locks stay on the frame, with and without a body, between keys and at
  every pair of motions, hair cut by a side never moves in from it, a cut
  lock still hangs from its root, and a short body keeps its cut bottom
  planted; a canvas too large for the format is refused first; faint lash
  tails and lip shading past their landmark boxes do not swing out; a dot
  mouth's interior opens with its lips; a stray speck beside the mouth
  leaves the lips their columns; a faint brow past the face is not
  clipped to it; the fold check finds a fold only a roll between its keys
  makes (by its random poses), and one that only the mouth form with
  the open mouth, or the breath with a bow, makes, tells a collapse from a
  flip, and skips the intended closures; a curved mouth parts along
  its line, its corners stay shut and the interior's edges lie on the lips;
  a planted fold is found); the real sets when present (`sample-layers`,
  `silver-layers`): rig them, validate, evaluate every corner of the head,
  body, eye and mouth parameters crossed with every other parameter at its
  min, default and max (1536 poses), and every sway pattern above, part by
  part, on the head's turn, nod and roll, assert finite output, no folds at any
  of those poses (the fold check's triangle test, not just its own poses),
  hair and the body cut by the frame within 1 px of the bottom and 4 px of a side there,
  and within 0.5 px of the bottom and 1 px of a side between the rolls'
  keys and at every pair of pin parameters at their ends; exactly the
  expected warnings (none for the sample, the nose box for silver, from
  layer sets the current mapper made); turn a puppet's head from 0 to 30 in
  half a second and keep every hair spring's peak between 0.15 and 0.95;
  and run a puppet through every expression with lip-sync. Synthetic tests
  also split bangs with a lock each side and check each lock answers its
  own two links and the bangs' sway leaves it, that a strand beside a short
  lock keeps a tenth of its area with the lock and the bangs swinging
  against each other, and that the fold check finds a fold only such
  opposite sways make; that a face three times wider than tall nods
  without folding, a forehead showing only a sliver keeps the head a
  quarter of the face's width, and a 4 px nose on a wide head keeps every
  cell at 0.4 of its area at every key; that a smiling eye's arched lash
  closes on the arch and meets the white through a smiling blink, and the
  lower lash lifts with the white. Glasses (the synthetic full set wears
  round ones with a faint tint, so every rule above covers them): their
  field is the nose's bridge's above its rise and leads the eyes by the
  depth between them times the yaw's or the pitch's sine, at every key and
  between keys, and toward the rim they never lead the bangs and past the
  surface's edge move as the face does; the engine moves them by exactly
  that field; blinks, the eye
  smile, the gaze, the brows and the mouth leave them where they are; they
  are drawn over the brows and under the hair, clip to nothing and are no
  mask (the irises still clip to their whites alone); every other part,
  warp and parameter is rigged exactly as without them; the fold check
  finds a fold planted in them, and one only the bangs and a lock swinging
  opposite ways on a nod make; glasses pushed up onto the bangs warn of the
  eye row and of the bangs over them, and glasses slid onto the cheeks of
  the eye row. On the sample (`real_sets.rs`) the same, through the model
  alone: where the glasses' lattice and the left eye's share a control
  point (they lie on one grid), every key moves the glasses' by the depth
  between the glasses' lift there (the bridge's out to `r` 0.6, settling
  beyond) and the eye's, turned by the key's pitch and yaw; silver has
  none. `vts-layers` tests that glasses the picture shows stay (frames,
  tint, bridge) and glasses it lacks go whole, that a lash under a
  hallucinated frame does not keep it, that a thin frame the picture draws
  soft and light stays (and 1 and 2 px frames drawn at 35–47 %), that a
  rim lying on a lash line keeps its whole thickness, that light frames
  painted on a face that wears none go, that a frame the picture shows
  darker than any opacity of it is not shown, that tinted glasses 2–3 px
  off the picture are aligned by the eye behind the lens and the alignment
  reads colour steps, not colours, that a lens tint the picture shows stays
  and a haze it lacks goes whole (also over layers a little off the
  picture), with its ring by the frames and its part under the bangs, the
  frames' own edge staying, that a tint painted at alpha 170 is matted to
  what the picture shows (with 1 px frames too) without outlining the eyes,
  that a tint painted up to twice too opaque is matted, not cleared, that a
  faint tint survives an eye the picture draws a little differently, that
  a kept lens keeps its glare where the picture cannot tell, that the bangs
  and nothing beneath leave lens pixels unjudged but going or staying with
  their lens, that dropped glasses guard no feature from its cleanup nor
  does a haze the lens matte clears, that glasses under a hand in the
  picture stay there, that glasses over the bangs are reported so, that
  glasses left with nothing are not listed as merged, and that glasses are
  judged over the back hair as recoloured; on
  real data (`tests/real_sets.rs`) that the mapped sample wears its glasses
  and silver none, and, with `VTS_SEETHROUGH_OUTPUTS` naming See-through's
  output folders, that mapping keeps the sample's frames whole, gives silver
  none, and drops round glasses painted over her eyes.
- `crates/vts-rig/examples/rig_dir.rs` rigs a layer directory like
  `vts rig` without the CLI; `examples/sheet.rs` tiles renders into a contact
  sheet for eyeballing. For the "check motion" step, `vts render` also takes
  `--area X,Y,W,H` (a close-up, e.g. of the head; with `--sheet` too) and
  `--motion SCRIPT|demo -o DIR`: it steps a `Puppet` at the script's frame
  rate (fixed `dt`, so physics, blinks and fades show; below 10 fps each
  frame's `dt` is split into updates the engine takes whole, since it
  clamps an update to 0.1 s and would play in slow motion) through eased
  parameter moves (`SECONDS ID=VALUE ...`), `hold`, `talk SECONDS` (a
  speech-like lip-sync envelope), `vowels SECONDS` (the same, each
  syllable taking the next vowel's mouth shape), `expression ID|stop`,
  `idle on|off`, `seed` and `fps` (only before the first frame: the GIF
  plays at one rate), at most 10 000 frames (`frame_%04d.png`); it first
  deletes the `frame_NNNN.png` an earlier run left in the directory (a
  shorter script's GIF spliced them in), then writes `frame_NNNN.png`, a
  `contact.png` strip of up to 24 frames and, when `ffmpeg` is on the PATH,
  `motion.gif`. `demo` turns, nods and tilts the head each way and
  combined, blinks, talks, talks through the vowels, smiles, laughs, sways,
  leans and bows the body, then idles for 6 s.

## 4. Renderer (`vts-render`)

One renderer on **wgpu** for every target: Vulkan/Metal/DX12 on desktop,
WebGPU in browsers that have it and the WebGL2 backend elsewhere. The same
code runs on native and wasm; only device creation and read-back differ.
The drawing scheme (premultiplied textures and blending, clip masks drawn
colour-free into the stencil with a 0.5 alpha cutoff) and the
aspect-preserving view fit are ported from Iki's `player.ts` and `view.ts`.

- **Versions**: `wgpu = "30.0.2"` in `[workspace.dependencies]`, exactly
  the wgpu that `egui-wgpu` 0.37.0 depends on (`wgpu = "30.0"`, resolving
  to 30.0.2), the version `eframe` 0.37.0 uses — the newest stable eframe
  on 2026-12-01 — so `vts-render` and `vts-studio` share one wgpu (checked
  with a throwaway crate on eframe 0.37.0: the API below compiles inside an
  `egui_wgpu::CallbackTrait`, natively and for `wasm32-unknown-unknown`).
  `vts-render` enables wgpu's default backends plus `webgl`, the features
  egui-wgpu enables. wgpu 30 needs Rust 1.87, inside the workspace's 1.88;
  eframe 0.37 needs Rust **1.95**, so `vts-studio` must declare
  `rust-version = "1.95"` itself (or the workspace raises its own) when it
  adds eframe. When eframe moves to a new wgpu, bump the workspace entry to
  match.
- **Device**: `vts_render::required_limits(&adapter.limits())` is
  `Limits::downlevel_webgl2_defaults()` raised to the adapter's texture
  sizes (`using_resolution`), so the native build cannot use anything WebGL2
  lacks; the offscreen path requests exactly that. `pollster` blocks on the
  async device and read-back calls natively. The workspace forbids unsafe
  code, so no `bytemuck` derives: vertex data is `[[f32; 2]]` / `[u16]` /
  `[f32]`, uploaded with the safe `bytemuck::cast_slice`.
- **Upload once** (`Renderer::new(&Device, &Queue, &Rig, target_format)`):
  each page decoded, converted to premultiplied alpha, given four mip levels
  on the CPU (2 × 2 box filter on premultiplied texels; an odd last row or
  column is averaged in; the sampler's `lod_max_clamp` is 3, matching the
  atlas's 8 px sprite gaps) and uploaded as `Rgba8Unorm`; one index buffer,
  one UV buffer and one position buffer for all parts, in part order,
  drawn per part by binding that part's slices of the vertex buffers
  (`set_vertex_buffer(.., slice)`, the slice from `Rig::vertex_range(i)`)
  with the part's own indices and `base_vertex = 0` — WebGL2 has no base
  vertex. The indices are widened to `u32` on upload *(revised after
  review: they were uploaded as `u16`)*: WebGL2 always treats the index
  format's largest value as a primitive restart, in triangle lists too
  (WebGL 2.0 section 5.18), and a part may have 65 536 vertices (1.11), so
  every triangle using vertex 65 535 would vanish in the browser; no model
  index reaches `u32::MAX`. Parts are kept by part index (the frame's
  opacities and the clip masks use it) and drawn in `Rig::draw_order()`,
  so a draw order other than `0..parts` (draw-order keyforms, 6) needs no
  change here. `new` returns an error, not a panic, for a page that fails
  to decode or exceeds the device's `max_texture_dimension_2d` (validation
  reads only the PNG header, 1.4); the decoder's message is the error's
  source, not part of its text, so error chains print it once. Bind
  groups: per page `{texture, sampler (linear, mipmapped, clamp to
  edge)}`; shared `{view uniform, per-part uniform with dynamic offset}`.
  A model with no parts uploads no textures or geometry and draws nothing.
- **Per frame** (`prepare(&mut self, &Queue, &Frame, &View)`): all positions
  in one `write_buffer(.., cast_slice(frame.positions()))`, after checking
  that the frame's vertex and part counts and each part's vertex count are
  the uploaded ones (a frame of another model is
  `RenderError::FrameMismatch`; after a model swap the viewer builds a new
  renderer). A frame of another model with the very same counts (the same
  layer set rigged again with other options) still passes; closing that
  needs a cheap identity on `Frame`, such as the rig's shared `starts`
  array, which is the engine's to expose (deferred; the viewer's model
  generation already guards it). Per-part uniforms (opacity, padded to
  `vec4<f32>`, each slot aligned to `min_uniform_buffer_offset_alignment`,
  256 B on WebGL2) in one dynamic-offset buffer — WebGL2 has no storage
  buffers. `View { area: Rect, target_size: [u32; 2] }` maps a model rect
  (`View::canvas` for the whole canvas) to the target with aspect-preserving
  fit, centred, and a `y` flip into clip space; `to_target` / `to_model`
  convert points (mouse follow, hit tests). A degenerate view (empty target,
  area without positive finite size or centre, or a fit or transform that
  overflows `f32`, e.g. a 1e-38 px wide area) draws nothing, `to_model`
  gives `None` and `to_target` the target's centre: no infinity or NaN
  reaches the GPU.
- **Draw** (`draw(&self, &mut RenderPass)`, into the caller's pass) back to
  front with premultiplied blending, `(One, OneMinusSrcAlpha, Add)` on both
  colour and alpha so a transparent target (offscreen, companion window)
  ends up correctly premultiplied; the fragment shader multiplies all four
  channels by the part's opacity. Parts with opacity 0 are skipped. Colour
  math stays in sRGB-encoded space, as in the painting tools the art comes
  from: textures and targets are `Unorm`, not `UnormSrgb`. The viewport is
  left as the pass set it. Record one model per pass.
- **Clip masks via stencil**: the pass's depth-stencil attachment is
  `DEPTH_STENCIL_FORMAT` = `Depth24PlusStencil8` (available on WebGL2 and
  WebGPU), stencil cleared to 0 at the start of the pass, depth unused;
  `create_depth_stencil(&Device, [w, h])` and
  `depth_stencil_attachment(&TextureView)` make both. For each clipped part
  take the next reference `r` (1..=255): draw its masks with the mask
  pipeline (no colour writes; fragments discarded when
  `alpha · opacity < 0.5`; stencil `Always`/`Replace`), then the part with
  stencil `Equal r`. A mask whose opacity is below 0.5 cannot cover anything
  (texel alpha ≤ 1) and is skipped; a clipped part none of whose masks
  reaches 0.5 — in particular one whose masks all have opacity 0 — is
  skipped. When `r` would pass 255, reset the stencil with a fourth
  pipeline: a full-screen triangle from `vertex_index`, no buffers, no
  colour writes, stencil `Replace` with reference 0 (wgpu has no mid-pass
  clear). Pipelines: normal, mask-write, clipped, stencil-reset; all share
  one layout, so switching never unbinds a group.
- **Offscreen** (native only, since mapping a buffer on the web completes on
  the event loop): `Offscreen::new(&Rig)` creates a headless device — the
  adapter named by `WGPU_ADAPTER_NAME` (substring, e.g. `llvmpipe`), else
  wgpu's default among the backends `WGPU_BACKEND` allows, else a software
  fallback adapter — and uploads the rig; `render(&Frame, &RenderOptions)`
  can then be called many times (the pose sheet). `render_image(&Rig, &Frame,
  &RenderOptions) -> Result<Image, RenderError>` does both for one picture.
  `RenderOptions { size, background, area }`. Each render clears to the
  background premultiplied, renders into an `Rgba8Unorm` texture, copies out
  with 256-byte-aligned rows in bands of rows that each fit one read-back
  buffer (`max_buffer_size`: WebGL2's limits allow 256 MiB, less than a
  picture over about 8192 × 8192 px, so before this every side up to the
  texture limit passed the size check and then failed in `create_buffer`),
  maps, and un-premultiplies to straight alpha (alpha 0 stays transparent
  black). GPU errors of every kind (validation, out of memory, internal)
  are caught with error scopes and returned as `RenderError::Gpu`, from the
  upload and from each render (`catch_gpu_errors`, native only since it
  blocks on the scopes, also used by the viewer); wgpu's default handler
  would panic on them. No adapter at all is `RenderError::NoAdapter`; a
  `WGPU_ADAPTER_NAME` that names no adapter is
  `RenderError::AdapterNotFound`, a setup error, so tests that skip without
  an adapter fail on it instead of passing having tested nothing. Used by
  `vts render` and by tests.
- **`vts render`**: `--param ID=VALUE` (repeatable), `--size WxH` (fitted,
  aspect kept), `--background #rrggbb|transparent` (six hex digits; Rust's
  `from_str_radix` alone would also take a sign), and `--sheet`: a grid
  (5 columns, 8 px gaps) of the check poses — neutral, eyes closed, mouth
  open, smile (`MouthForm` 1), `AngleX`/`Y`/`Z` ±30, look left/right/up/down
  (viewer's; `EyeBallX`/`Y` ±1) — each included only when the model has all
  its parameters, with one printed line per cell (`3 (row 1, column 3):
  mouth open [ParamMouthOpenY=1]`). With `--sheet`, `--size` is a cell's
  size (default: the canvas fitted into 384 × 384) and `--param` values are
  every cell's starting pose. Physics outputs stay at their defaults (a
  still pose is what settled springs show for lag inputs). The output is a
  PNG whatever the file is called (`save_with_format`; the format is not
  guessed from the extension).
- **Tests**: synthetic models compared pixel by pixel (tolerance 2 per
  channel, premultiplied) against a CPU reference of the same semantics: a
  striped quad clipped to a soft circle mask (the clip edge at the 0.5
  crossing), the same mask at opacity 0 (nothing clipped in, mask not drawn)
  and 0.4 (nothing clipped in, mask drawn faintly), overlapping translucent
  parts on two pages over transparent and opaque backgrounds (with an
  odd-index-count part before them), 300 clip groups that each clip a
  full-canvas quad to their own cell (a stale stencil value would paint
  outside a cell), a part with 65 536 vertices whose triangles use the
  last one, and a model without parts; plus opacity morphs, output sizes
  and areas, a picture read back in 7-row bands equal to one read at once,
  and errors (bad size, foreign frame, a frame with the same totals split
  differently, corrupt page, GPU errors caught by the scopes). With
  the real layer sets present, a hand-built model renders at rest exactly as
  the layers' own composite (unclipped: max difference 8, from faint pixels
  outside the alpha-8 crops) and, clipped, differs only inside the irises.
  Tests skip with a message when no adapter exists (CI without a GPU or
  software Vulkan). They pass on Vulkan (Intel Arc integrated, NVIDIA RTX
  5070, lavapipe) and on wgpu's GL backend through Mesa
  (`WGPU_BACKEND=gl`), the backend WebGL2 runs on. (NVIDIA's own EGL
  driver here fails to create a GL device in wgpu: "Parent device is lost";
  GL reaches Mesa only with
  `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json`.)
  A CI job should set `WGPU_BACKEND` and `WGPU_ADAPTER_NAME` explicitly,
  so a run cannot pass on skipped tests. The WebGL2-only behaviour (the
  primitive restart above, the browser's framebuffer format) cannot be
  tested natively. The web build has run in Chrome 158 on WebGL2 and
  WebGPU, both with an `Rgba8Unorm` framebuffer (5, app.md 4.3); the
  primitive restart is still untested there.
- Later: per-part tint and blend modes. Soft clip edges (raised in review,
  1.8): the stencil test is binary, so feathered mask edges alias; before the
  visual check step relies on clipping, try alpha-to-coverage under 4× MSAA,
  or render the masks' coverage into an offscreen alpha texture and multiply
  the clipped part by it.

## 5. Viewer (`vts-studio`)

`eframe` 0.37 on the **wgpu** backend (its default features: wgpu with
WebGPU and WebGL2 on the web, Wayland and X11, system font fallback for
Korean and Japanese text), one app for desktop and the browser; an
`eframe::WebRunner` entry point runs it on `<canvas id="vts-studio">` for
wasm, packaged with trunk (`index.html`, `Trunk.toml`; `docs/design/app.md`
section 4). eframe is a workspace dependency next to wgpu, bumped together.
Modules: `state` (the puppet and how the host drives it; no GPU, no egui),
`panels` (the side panel), `render` (the GPU glue), `companion`, `app`
(the eframe app), `native` / `screenshot` and `web` (entry points). On the
desktop the same app also holds the character creation wizard (`wizard`,
`docs/design/app.md` section 3), which shares the puppet view
(`app::puppet_view`) and model loading (`app::load_model`) described here.

- **Drawing.** The puppet renders through `vts-render` into an offscreen
  `Rgba8Unorm` colour texture (`RENDER_ATTACHMENT | TEXTURE_BINDING`) plus its
  own depth-stencil (egui's pass has none), sized to the paint callback's
  viewport in physical pixels: the rect's corners rounded as egui rounds
  them (`epaint::ViewportInPixels`), so texels map 1:1, scaled down with the
  aspect kept to `max_texture_dimension_2d` (a minimized window, 0 × 0,
  draws nothing), recreated on resize or DPI change. An `egui_wgpu` paint
  callback renders it in `prepare` (recorded into egui's encoder, before
  egui's pass) and copies it into egui's pass in `paint` with a full-screen
  triangle and premultiplied blending (`blit.wgsl`). The callback carries a
  model generation, bumped on every load, so a frame is never drawn with
  another model's renderer. One puppet view is drawn per frame (one target
  and one renderer: a second view or a thumbnail needs a target per view,
  later). The paint callback carries a clone of the frame, one allocation
  per frame; harmless at today's sizes, a double buffer can replace it
  when the web build needs it. eframe's device is requested with
  `vts_render::required_limits` *(revised after review)* instead of
  egui-wgpu's default (`Limits::default()` with 8192 px textures), so the
  viewer exercises what the web build will have and opens every model
  `vts render` can (pages up to the adapter's texture limit). Natively,
  `Renderer::new` and the offscreen target are built inside
  `catch_gpu_errors`, so running out of GPU memory is a load error or a
  skipped frame, not a panic; on the web the scopes report from the event
  loop, so GPU errors stay with wgpu's handler there.
- **sRGB, checked against egui 0.37** (this corrects the plan, which said
  egui treats texture values as linear): egui 0.37 treats texture and vertex
  colours as sRGB-encoded, like ours, and blends them as they are on a
  `Unorm` framebuffer, which egui prefers and eframe picks whenever the
  surface offers one (`egui_wgpu::preferred_framebuffer_format`; Vulkan on
  NVIDIA here gives `Bgra8Unorm`, the GL backend on Mesa `Rgba8Unorm`). There
  the blit passes texels through. On an `*Srgb` framebuffer egui decodes
  premultiplied colour without un-premultiplying, which would darken
  translucent edges (hair tips) if the puppet were an egui image; the blit
  instead un-premultiplies, decodes sRGB to linear and premultiplies again,
  so the hardware's encode stores the puppet's own bytes for opaque pixels
  and translucent ones blend in linear space, as egui's own drawing does
  there. A test draws through the blit onto both framebuffer kinds and
  checks exactly that.
- **Each frame**: `dt = stable_dt`, then lip-sync and gaze inputs,
  `Puppet::update(dt)`, render; `ctx.request_repaint()` while the puppet
  moves on its own (idle on, or the talk oscillator), otherwise for 2 s
  after the last change (any input event, a load) so fades and springs
  settle, then the app sleeps until input. Later: ask the engine whether a
  fade or a spring is still moving instead of a fixed 2 s (a fade over 2 s
  or a lightly damped spring is cut off).
- **Framing**: the view shows the rest pose's bounding box (visible parts)
  with a margin of 6 % of its larger side, kept inside the canvas, so art
  cut off at the canvas edge (a bust's bottom) ends at the view's edge
  rather than floating; the canvas when nothing is visible. Both modes use
  it; companion windows take its aspect.
- **Side panel**: model name and counts; open a model with the native file
  dialog (`rfd`, also Ctrl+O) or drag-and-drop (natively by path with
  `Model::load`; on the web the browser reads the dropped file's bytes
  asynchronously, `DroppedFile::bytes_async`, loaded with
  `Model::from_slice`, and so are a file chosen in the browser's file
  picker, which "Open…" shows there, and `?model=<url>`, fetched at start;
  app.md 4); natively, "Create a character…" switches to the wizard. While
  the browser reads a file the panel says so, and a failed load
  shows its error and keeps the running model. *(Revised after review: a
  model whose upload failed, e.g. a page whose pixels do not decode, had
  already replaced the running one.)* `Studio::prepare` sets the new model
  up beside the running one, the renderer is built for it (and replaces
  the old one only when that succeeded), and only then `Studio::commit`
  makes it the running model and the title changes (on the web, the
  page's title: eframe has no window title there). A model given on the
  command line that cannot be loaded or drawn ends the run with its error,
  so a `--screenshot` run fails rather than capturing an empty window.
  Parameter sliders grouped
  head / eyes / mouth / brows / body / other (the standard ids by what they
  move; `Breath` and `AmbientSway` under body; non-standard ids under
  other), each driving the base value and showing the live value next to
  it; physics outputs (`Puppet::physics().outputs()`) as disabled sliders of
  the live value, and left out of the groups; idle toggle and per-channel
  checkboxes; expression buttons (descriptions as tooltips, the current one
  highlighted) and Stop; a lip-sync test, Off / Slider / Talk, the talk
  oscillator a deterministic speech-like envelope (one opening per syllable
  at 1–10 syllables per second, varying loudness, a 0.7 s pause after each
  2.6 s phrase); "follow mouse", which maps the pointer anywhere over the
  window to the idle gaze target, measured from between the eye parts
  (`eye_L` / `eye_R`, else `face`, else the framing's upper third) and
  reaching ±1 half a view away, `y` negated (`EyeBallY` + is up); `None` when
  the pointer leaves the window or the box is unticked, which hands the
  gaze back to the idle schedule. It drives the idle gaze, so it needs idle
  and its gaze channel on (the panel says so). The idle seed comes from
  `getrandom` (its `wasm_js` feature on the web), mixed with a load counter
  so each model gets its own sequence, never from `SystemTime` (it panics
  on wasm); `--seed` fixes it.
- **Desktop companion mode** (this changes the plan, which opened its own
  viewport): eframe 0.37 decides once, for every window, whether surfaces
  get a transparent alpha mode, from the root viewport's `transparent` flag
  (`egui_wgpu::winit::Painter::new(.., support_transparent_backbuffer)`), so a
  separate companion viewport could only be transparent if the root window
  were too. The root window is therefore always created with
  `with_transparent(true)`; the editor paints it opaque (`clear_color` is the
  panel fill), and companion mode switches that same window:
  `Decorations(false)`, `WindowLevel(AlwaysOnTop)` and an `InnerSize` fitted
  to the framing (small / medium / large: 320 / 480 / 720 points tall, at
  least 200 points wide so the menu fits beside a thin puppet, 3 : 4
  without a model, kept inside the monitor); `--companion` starts the
  window that way, and since the monitor's size is unknown before the
  first frame, the window is fitted once more when it is known. A
  maximized or fullscreen editor ignores `InnerSize` and would stay a
  screen-sized, borderless, always-on-top, mostly see-through window
  taking every click meant for the windows under it *(found in review)*:
  entering sends `Fullscreen(false)` / `Maximized(false)` first and fits
  again once the window reports the restore (on Wayland the restore
  brings back the old size after the first fit), and leaving restores the
  editor maximized or fullscreen (at `EDITOR_SIZE` underneath, its own
  restored size being unknown). In it
  `App::clear_color` returns `[0.0; 4]`, the central panel uses
  `egui::Frame::NONE` and the side panel is hidden; dragging the puppet
  sends `ViewportCommand::StartDrag`; a right-click menu resizes, returns to
  the editor or quits; Esc returns to the editor (with the menu open it
  only closes the menu), which restores decorations, the normal level and
  the editor's size (its content rect: Wayland reports no inner rect).
  Neither a minimum size nor a resizable switch is set, since either would
  hold back the size changes. Without a model, or with a model that shows
  no part, the window shows a translucent card saying so. A load error
  shows over the top of the window until clicked (there is no side panel).
  Later: click-through on transparent pixels with
  `ViewportCommand::MousePassthrough`, hit-tested on the CPU against the
  frame's triangles; it then needs a way out the OS provides (a tray icon
  or a global shortcut, or no passthrough while nothing is opaque), since
  a see-through window that ignores clicks cannot be found. Platform notes:
  transparency needs a compositor on X11; Wayland compositors may ignore
  always-on-top (the protocol has no such request). On GNOME (Mutter,
  Wayland) the Vulkan surface offers a transparent alpha mode, but wgpu's GL
  backend surface does not (egui-wgpu warns), so a companion window there
  would show an opaque background; and Mutter opens a new window it finds
  too big for the screen smaller (the 1024 × 640 editor opened at 960 × 540
  points on a 1536 × 864 one). On Windows wgpu's default DX12 swapchain is
  made from the window handle and offers only an opaque alpha mode, and
  Vulkan swapchains there are usually opaque too, so vts-studio asks for a
  swapchain made from a DirectComposition visual
  (`Dx12SwapchainKind::DxgiFromVisual`) and offers DX12 with GL as a
  fallback, not Vulkan (`WGPU_BACKEND` and `WGPU_DX12_PRESENTATION_SYSTEM`
  override both). This follows wgpu's code and documentation and has not
  been checked on a Windows machine yet.
- **Headless verification** (`--screenshot <PNG> [--frames N]`, default 30):
  after N frames the app sends `ViewportCommand::Screenshot`, writes the
  capture as a straight-alpha PNG (whatever the file is called), prints its
  size and its share of fully transparent pixels, and closes; a watchdog
  ends the run (status 2) after 60 s without progress: no new frame before
  the capture is requested (a window the compositor never shows), no
  capture after. *(Revised after review: it ended every run after 60 s,
  however many frames were asked for.)* egui-wgpu captures only
  `Rgba8Unorm` and `Bgra8Unorm` framebuffers and never answers on any
  other, so a screenshot run on another one fails at startup. The capture
  is what the app rendered into the surface before compositing, so in
  companion mode the pixels around the puppet are alpha 0 whatever the
  compositor does with them. `--seed N` and `--no-idle` make runs
  repeatable, and a hidden `--toggle-companion-at N` switches modes during
  the run to check the switch in a real window (with the hidden
  `--maximized`, from a maximized editor: here 509 × 600 px afterwards, as
  from a normal one, where it stayed 1920 × 996 before the fix). `RUST_LOG`
  sets the log level (`vts_studio=info` reports the adapter, the
  framebuffer format and the window at capture).
- **Tests**: the state logic (grouping, framing, gaze mapping, the talk
  envelope, the lip-sync modes, the repaint policy, seeds, loads that fail),
  the blit's sRGB handling on `Unorm` and `*Srgb` framebuffers, and the
  whole app driven headlessly on wgpu with `egui_kittest`: the puppet drawn
  through the paint callback in the editor, companion mode fitted to the
  puppet with nothing else drawn, the menu and Esc back to the editor (Esc
  with the menu open only closing it), the side panel's controls (and,
  with the rigger's sample model present in `workspace/out`, that an
  expression and the lip-sync slider visibly move it), a dropped model
  whose page does not decode leaving the running model, its picture and
  the title in place, such a model at startup failing the app, the error
  banner in companion mode, and the card for a model that shows nothing;
  the companion window's commands (maximized and fullscreen editors, the
  refit once the monitor is known) on a bare `egui::Context`; the
  watchdog; and the wgpu setup (the DX12 swapchain kind, the device
  limits). GPU tests skip when no adapter exists. The web build runs in
  Chrome 158 on WebGL2 and on WebGPU, both with an `Rgba8Unorm`
  framebuffer, where loading by URL, file picker and drop, an expression,
  the talk test and follow-mouse were checked (app.md 4); the primitive
  restart (4) is still untested there, since no model at hand has a part
  with 65 536 vertices.

## 6. Deferred

Keyframed motions (nod, shake, wave), occlusion parts, draw-order keyforms,
per-part tint and blend modes, pendulum chains of more than two links (two
are springs chained in model order, 3.7), arm roles and
poses (with rigid-frame rotations under warps, 2.4), `mouth_open` / lip-set
roles, a binary container format.

Glasses (3.1, 3.5, 3.6): they lie under all the hair, so a piece the
picture shows over the bangs is covered at rest (the sample's right end
piece, where See-through's bangs also paint the lock over the ear the
picture shows); an occlusion part, or the glasses split in two layers by
the picture's order, would draw it above. They are drawn over the nose
though its tip lies in front of them (its lift rises to 0.25 against
their 0.08): a nose drawn near the far lens's inner rim slides about
`0.17·R_z·sin 25°` toward it on a full turn (10 px on the sample) and is
covered by the rim (the sample's dot nose stays clear at `AngleX` 0, 15
and 30); a draw-order keyform on the turn would put the nose over them.
Top rims a picture draws inside the lash lines stay in the lash layer and
fold with it on a blink (the sample's), and on a turn or a nod the glasses
lead them by the bridge's depth over the eyes' (3 px on a full turn, 2 px
on a full nod), shearing the rims' corners apart; telling them from the
lash, as a thin line continuing the lower rims' curve, would move them
into the glasses. A frame pixel over a part of its own colour (a dark
frame on a dark lash or dark hair, a white one within RGB distance 50 of
the palest skin) cannot be judged and is kept as See-through drew it, and
so are glasses lying wholly under the bangs: if See-through hallucinated
them there, they can peek out when the bangs sway or turn apart from
them. Glasses ride the face's surface as a decal at the bridge's depth,
settling onto it toward its rim: a lens does not refract the eye behind
it, and glasses held in a hand or pushed up onto the hair would need a
part of their own (the rig warns when their centre lies off the eye row
or the bangs cover most of them).

Frame cuts beyond hair and the body (3.5, 3.7): a hold for parts cut by the
canvas top (tall hair, an ahoge or a hat; looking down moves the plate
about 0.15 hh). Split locks on bangs cut by the frame: such bangs keep one
sway (3.6), since the pin answers one sway; a pin per lock chain would
let a long front lock reaching the bottom swing on its own.

Hair motion (3.5, 3.6), found in review: locks split from the bangs do
not hang under a roll (bangs do not), so a shoulder-length front lock
rolls with the head while the back hair behind it gives back 35 % of the
roll; a hang on the lock would need its band to cover the hang's tens of
pixels at the tip too. Above its root a lock's columns take neither the
bangs' sway nor their own, so the bangs beside them stretch across the
band there (by up to a third at full sway on silver); hanging the lock from the
bangs (its root moving as theirs, its own sway on top) would remove that,
but changes how the locks answer the bangs' spring. A separate side-lock
layer likewise starts swinging at zero at its root, where the bangs over
it already sway (it lies under them, so they slide over it).

Lattice resolution (3.4): every grid is coarsened to twice the canvas's
larger side over 160 cells, so a small head on a big canvas (a full-body
picture) gets a turn lattice a few cells across, and its pseudo-3D turn
flattens toward a shear; grids sized by the warp's own members would keep
it (the body's side hold, which the same rule turned over, now keeps at
least three cells, 3.7). A body channel in the idle (2.7): the body follows the
head's drift through the rig (3.7), but a sway of its own needs a field in
`IdleChannels`, which hosts construct and match exhaustively (the viewer
does), so adding one is a breaking change for them; left for the viewer's
next change.

Layer mapping (3.1): nose or mouth shading that See-through also left baked
into `face.png` makes the matte fade the feature there, so the shading stays
on the plate instead of moving with the feature; a closed or hidden eye (a
wink, an eyepatch) leaves no second eye white, and both are required; an
accessory the bangs partly hide in the picture, when what shows of it lies
over the bangs' own paint or the face, keeps only its visible part, drawn
over the bangs, where an occlusion part could keep it behind them (one
whose visible part lies clear of them goes behind, into `hair_back`).
Recolouring hidden hair (3.1) tells See-through's grey fill from hair by
colour alone: a white or grey ornament the picture hides (a ribbon, pearls,
a silver pin) is as neutral as the fill and takes the hair's colours, and
so does the hidden inner colour of two-tone hair when it is greyer than the
outer colour the picture shows (a more colourful one is spared as an
ornament); a shape cue, or the wizard showing which pixels were recoloured
for the user to undo, would tell them apart.
