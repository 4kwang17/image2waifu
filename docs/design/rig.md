# The 2D rig pipeline

Status: v1 design. `vts-model` and `vts-engine` implement the format and the
engine described here; `vts-rig`, `vts-render` and `vts-studio` are skeletons
that implement the plans in the last three sections.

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

Unknown fields are rejected everywhere, so a typo or a file from a newer
version fails loudly instead of being half-read. Optional fields at their
default are omitted when writing.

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
validator checks the PNG signature and that the IHDR size equals
`width × height`; pixels are decoded by the renderer. Pages should not exceed
2048 × 2048, the size every WebGL2 device supports.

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

### 1.9 Physics and expressions

**Physics rig** — a 1D spring that drives one parameter from others:

```jsonc
{ "id": "hair_front",
  "inputs": [ { "param": "ParamAngleX", "weight": 1.0, "mode": "lag" },
              { "param": "ParamAmbientSway", "weight": 0.25 } ],   // mode defaults to "follow"
  "output": { "param": "ParamHairFront", "scale": 0.7 },
  "mass": 1.0, "stiffness": 77.0, "damping": 7.0 }
```

Inputs are distinct, existing parameters. The output exists, is not an input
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
  knows and rejects the rest with a clear error; converters may upgrade.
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
  models, far enough below `f32::MAX` that no sum or product the engine forms
  overflows.
- Ids non-blank and unique per kind (parameters, parts, deformers, physics
  rigs, expressions).
- Parameters: `min < max`, `default` in range.
- Textures: non-empty, PNG signature, IHDR size equals the declared size.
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

A model that validates cannot make the engine panic.

## 2. Engine semantics (`vts-engine`)

The engine is pure CPU, host-agnostic and deterministic: no wall clock, no
threads, no I/O, no global state. Time enters only as a caller-supplied `dt`
in seconds; randomness only from a seed.

### 2.1 Types

| type | role |
|---|---|
| `Rig` | a validated `Model`, ids resolved to indices; static data for the renderer |
| `ParamStore` | live parameter values, clamped; cheap to clone |
| `Frame` | per part: deformed positions and opacity; reused every frame |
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
- **rotation**: `angle = Σ`, `offset = Σ`, `scale = Π` over its morphs; the
  affine is `p ↦ pivot + offset + scale · R(angle) · (p − pivot)` with
  `R(θ) = [[cos θ, −sin θ], [sin θ, cos θ]]` (clockwise on a `y`-down screen).

Each part then:

1. starts from its rest positions;
2. adds every morph's blended offsets and multiplies its opacity by every
   morph's blended opacity factor (result clamped to `0..=1`);
3. passes each vertex up its deformer chain, **innermost first**: through
   `parent`, then that deformer's parent, and so on to the root.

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

### 2.5 What the renderer gets

Static (upload once): `Rig::mesh(i)` (indices, UVs, texture page),
`Rig::model().textures`, `Rig::clip_masks(i)`, `Rig::is_mask(i)`,
`Rig::draw_order()` (`0..parts`). Per frame: `Frame::part(i).positions`
(canvas px) and `.opacity`. Evaluating into a reused `Frame` allocates
nothing. A part with opacity 0 can be skipped (as a mask it would cover
nothing either).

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
  at most `MAX_SUBSTEPS` (6) sub-steps run; a non-finite `dt` re-emits the
  last outputs. Inputs are read once per frame. Rigs step in model order.
- The first step after creation or `reset()` seeds every spring at rest on its
  current target (no kick when a model loads mid-pose).
- A spring whose state goes non-finite snaps back to rest on its target.

### 2.7 Idle motion

Ported from Iki's `idle-motion.ts`; all constants in `idle.rs`. The idle
clock advances by `dt` clamped to `0..=0.1 s`. A `SplitMix64` generator seeded
by the host draws, in a fixed order: the first blink and gaze times, three
head-noise seeds and the first breath length, then each blink interval and
double-blink coin, each gaze retarget and each breath length. Host calls draw
nothing, so the same seed and `dt` sequence always replay the same motion.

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
head. `set_gaze_target(Some([x, y]))` holds the gaze (and the head's follow)
on a point such as the mouse; `None` returns to the schedule.

### 2.8 Expressions

Each active expression is a layer with a weight `w` that moves linearly.
`play(id)` holds the existing layers and fades the new one in over its
`fade_in` (an expression still fading out resumes from its weight); once it is
fully in, the layers under it are dropped. `stop()` fades every layer out over
the current one's `fade_out`. A zero fade is instant, even before the next
`update`.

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
  `set_mouth_form(Some(f))` optionally adds vowel width. Lip-sync is applied
  after expressions, so a smiling expression keeps its form while the mouth
  talks.
- **Expressions**: `play_expression(id)` / `stop_expression()`; descriptions
  let an LLM choose.
- **Gaze**: `idle_mut().set_gaze_target(..)` for mouse or camera follow.
- **Idle**: `set_idle_enabled(false)` for a fully host-driven puppet.

## 3. Auto-rigger plan (`vts-rig`)

`vts_rig::rig(&LayerSet, &Options) -> Result<Model, RigError>` (plus a report
for the user's "check motion" step). Geometry only, no ML. Everything below is
in canvas pixels, `y` down. Constants are Iki's tuned values (its
`profile.ts`), converted to our axes; keep them in one `profile.rs` so they can
be retuned by eye.

### 3.1 Input

A bust-cropped layer set (`vts-layers`): one canvas, RGBA layers named by
role; `face`, `eye_L`, `eye_R`, `mouth` required. The See-through sample
(`workspace/sample-layers`, 1100 × 1189) has `hair_back body face nose mouth
eye_L/R iris_L/R lash_lower_L/R lash_L/R brow_L/R hair_front`; its face box
(alpha ≥ 8) is x 305..773, y 327..760 and `eye_L` is x 603..707, y 535..597.
Missing optional roles simply drop their motions.

### 3.2 Measurements

`box(role, a)`: the tight box of pixels with alpha ≥ `a`. Crop boxes use
`a = 8`; landmarks use `a = 128`.

| name | definition |
|---|---|
| `axis_x` | mean x-centre of `box(eye_L,128)` and `box(eye_R,128)` (the face centre line; robust to ears and asymmetric hair) |
| `eye_y` | mean y-centre of the iris boxes, else of the eye-white boxes |
| `eye_box[s]` | `box(eye_s, 128)`; `eye_w`, `eye_h` its size |
| `iris_w[s]` | width of `box(iris_s, 128)`, else `0.46 · eye_w` |
| `chin_y` | lowest opaque (`≥128`) face row within `|x − axis_x| ≤ 0.15 · face_w` |
| `hh` | `max(1, chin_y − eye_y)`, the head unit; most amplitudes scale with it (sample ≈ 190 px) |
| `mouth_box` | `box(mouth, 128)` (fallback `a = 8`); `mouth_c`, `mouth_w`, `mouth_h` |
| `nose_at`, `nose_top` | centre and top of `box(nose, 128)` (fallback the alpha-8 box) |
| `face_top` | top of `box(face, 128)` |
| `hair_*_box` | crop boxes of the hair layers |
| `shoulder_y` | first body row whose opaque run is wider than `1.5 · face_w`, else `chin_y + 0.5 · hh` |
| `root_y[s]` | for `hair_side_s`: first row with an opaque pixel not covered by opaque `hair_front`, else top + ¼ of its box |

Reject (with `RigError`) a face narrower than 24 px, eyes that are not on
either side of `axis_x`, or a mouth above the eyes.

### 3.3 Meshes and atlas

- **Atlas**: each layer cropped to its alpha-8 box plus 2 px of transparent
  padding, shelf-packed (tallest first) into pages of at most 2048 × 2048
  (more pages if needed; optionally downscale the whole model for the web).
  UV of canvas pixel `(px, py)` = `(atlas_x + px − crop_x0, atlas_y + py −
  crop_y0) / page_size`. Transparent texels may keep any colour: the renderer
  premultiplies, so nothing bleeds.
- **Grid mesh** over the crop box: `cols = clamp(⌈w / cell⌉, min, max)`,
  likewise rows, two triangles per cell; then drop cells with no texel of
  alpha ≥ 8 within 2 px of the cell, and drop unused vertices. Cell targets:

| roles | cell | min..max cells |
|---|---|---|
| eyes, irises, lashes, brows, nose, blush | `hh/12` | 2..12 |
| mouth (see 3.6) | `hh/12` | 2..12, plus a cut row at the lip line |
| face | `hh/7` | 4..24 |
| hair_front | `hh/6` | 3..24 |
| hair_side | `hh/10` | 3..24 (rows matter for sway) |
| hair_back | `hh/3.5` | 3..18 |
| body | `hh/4` | 2..16 |

### 3.4 Parameters and deformer tree

Declare the standard parameters (1.3) whose parts exist: always the head
angles, eyes, mouth and breath; gaze with irises; brows with brows; cheek with
blush; body angles with a body; `HairFront/Side/Back` and `AmbientSway` with the
matching hair.

Deformers, parents first:

```
body_warp       warp      root         rect x 0..W, y 0..H, 4 × 6 cells      Breath, BodyAngleX/Y/Z, AngleX/Z follow   [body]
head            rotation  body_warp?   pivot (axis_x, chin_y)                 AngleZ roll; Breath lift 0.02·hh without a body
├ face_turn     warp      head         head box + 0.1·hh, cells hh/6 (4..12)  AngleX × AngleY  ← face, blush_L/R
├ eye_L_turn    warp      head         eye_L group + reach, hh/8 (2..8)       AngleX × AngleY  ← eye_L, iris_L, lash_lower_L, lash_L
├ eye_R_turn    …                                                                              ← eye_R, iris_R, lash_lower_R, lash_R
├ brow_L_turn, brow_R_turn  warp  head  brow box + reach, 2 × 2              AngleX × AngleY  ← brow_s
├ nose_turn     warp      head         nose box + pad, 2 × 2                  AngleX × AngleY  ← nose
├ mouth_turn    warp      head         mouth box + open reach, 3 × 2          AngleX × AngleY  ← mouth_inner, mouth
├ hair_front_turn warp    head         hair_front box + pad, hh/6 (3..12)    AngleX × AngleY  ← hair_front, hair_side_L/R
└ hair_back_turn  warp    head         hair_back box + pad, hh/4 (3..10)     AngleX × AngleY  ← hair_back
body ← body_warp
```

Without a body, `head` is a root, `body_warp` is omitted and `head` carries
the breath itself (a `Breath [0, 1]` key with `offset [0, −0.02·hh]`). Each warp's rect
is the union of its members' crop boxes grown by their **reach** (the farthest
their own morphs move them: gaze travel, mouth opening, brow raise) and
`0.05·hh`, so no child point leaves its warp. `body_warp` spans the **whole
canvas** so the head region, which hangs from it, is inside it: every control
point at or above `shoulder_y` moves rigidly (2.4's extrapolation would
otherwise amplify the body's vertical gradient up the head).

Every turn warp carries one 2D morph on `AngleX` × `AngleY` with stops
`[-30, 0, 30]` × `[-30, 0, 30]`; key `(i, j)` at each control point `p` is
`turn(p, X[i]) + nod(p, Y[j])` from the field of 3.5 (the fields are linear on
each side of rest and the turn and nod add, so 9 keys carry them exactly).

### 3.5 Head turn and nod: parallax fields

A turn is parallax, not a reshaped face: the face plate slides, features in
front of it lead it by their depth, the front hair rides the face, the back
hair (the far side of the head) follows a little. Let `a = AngleX/30`,
`σ = sign(a)`, `b = AngleY/30` (+ looks up). "Far" is the side the head turns
toward: `σ · (x_centre − axis_x) > 0`. Displacements are screen pixels
(`+x` viewer's right, `+y` down), at the parameter's extreme, scaled by `|a|`
or `|b|`:

| family | turn `dx` at `|a| = 1` (× `σ · hh`) | nod `dy`: look up `b = 1` / down `b = −1` (× `hh`) | extra |
|---|---|---|---|
| face plate | `0.12 + 0.10 · smoothstep(mouth_y, chin_y, y)` (the chin leads) | `−0.10` / `lerp(0.18, 0.135, t)`, `t = clamp((y − face_top)/(chin_y − face_top))` | width holds |
| eye (far / near) | `0.21` / `0.23` | `−0.16` / `+0.2175` | width about the eye centre × `1 − 0.2|a|` far, `1 + 0.1|a|` near |
| brow (far / near) | `0.21` / `0.23` | `−0.16` / `+0.2175` | — |
| nose | `0.32` | `−0.22` / `+0.2775` | tip turns `−6° · a` about `(nose_at.x, nose_top)` (swings to the far side) |
| mouth | `0.22` | `−0.16` / `+0.2175` | — |
| hair_front | `lerp(0.12, 0.036, smoothstep(inner, outer, |x − axis_x|))` | rows below `face_top`: as the plate's top; above: eased to `−0.05` / `+0.054` at the hair's top | `inner` = farthest eye corner from the axis, `outer` = half the hair box width |
| hair_back | `0.036` | `−0.03` / `+0.054` | — |

Roll: `head` turns `±14°` at `AngleZ ±30` (`±12.8°` with a body, which adds
the other `1.2°`), about the chin. Below `chin_y`, `hair_back` hangs: a 1D
`AngleZ` morph (stops `[-30, 0, 30]`) rotates each vertex back by
`0.35 · smoothstep(chin_y, bottom, y)` of the head's roll about
`(axis_x, chin_y)`; a side lock hangs `0.45` of it about
`(lock centre x, root_y)` below its root. Bangs do not hang.

### 3.6 Per-role motions (part morphs, before the turn)

Let `crease = eye.y0 + 0.6 · eye_h` per eye (the lid travels 0.6 of the eye's
height).

- **eye white** — `EyeXOpen` stops `[0, 1]`: shut key `dy = crease − y` (the
  white folds flat onto the crease), open key zero.
- **lower lash** — the same fold onto its eye's crease.
- **upper lash** — shut key: the lash's bottom edge lands on
  `crease' = crease + 0.04 · eye_h`, its thickness halves, and its middle sags
  so the closed lid does not read as a smile:
  `y' = crease' − 0.5 · (lash.y1 − y) + 0.3 · lash_h · (1 − u²)`,
  `u = (x − lash.cx)/(lash_w/2)`; `dy = y' − y`.
- **iris** — clip `[eye_s]`; `EyeBallX` stops `[-1, 1]`: `dx = ±0.2 · iris_w`;
  `EyeBallY` stops `[-1, 1]`: `dy = ∓0.1 · iris_w` (+ looks up). No blink
  morph: the folding white cuts it away.
- **brow** — `BrowsY` stops `[-1, 1]`: `dy = ∓0.15 · hh`; `BrowsAngle` stops
  `[-1, 0, 1]`: offsets of a rotation by `15°` about the brow centre, signed so
  `+1` raises the outer end (counter-clockwise for `brow_L`, clockwise for
  `brow_R`). If every opaque brow pixel lies on opaque face, clip it to
  `face` so a turned brow never shows over the hair beside the face.
- **mouth** — a closed drawing opens in three pieces:
  - `mouth_inner`, a **synthesized part**: an ellipse texture `0.9 · mouth_w`
    wide and `H = 0.6 · mouth_w` tall, the mouth's darkest opaque colour mixed
    50 % with `#7a2a35`, a 1 px soft edge; grid mesh 4 × 2, drawn before
    `mouth`. Rest: all vertices on the lip line (`mouth_c.y`), opacity 0 —
    `MouthOpenY` stops `[0, 1]`, open key: the ellipse's own shape from
    `mouth_c.y − 0.15 · H` to `+0.85 · H`, opacity 1.
  - `mouth` (the line): its mesh is cut at the lip line `mouth_c.y` (vertices
    duplicated, two islands). Open key: the upper island rises `0.15 · H`, the
    lower island drops `0.85 · H`; all vertices widen
    `dx = 0.1 · (x − mouth_c.x)`.
  - `MouthForm` stops `[-1, 0, 1]` on both parts: `u = (x − mouth_c.x)/(mouth_w/2)`,
    `dx = f · (f > 0 ? 0.05 : 0.03) · (x − mouth_c.x)`,
    `dy = −f · 0.3 · mouth_h · (u² − 0.3)` (corners up for a smile).
  - Later layer sets with `mouth_open` or a lip set replace this path.
- **blush** — `Cheek` stops `[0, 1]`: opacity `0.4 → 1`.
- **hair sway** — `HairFront` (bangs), `HairSide` (locks), `HairBack` stops
  `[-1, 1]`: `dx = ±0.24 · hh · share(y)`, `share = clamp((y − top)/h)^1.4` from
  the layer's top (locks: from `root_y`, 0 above it).
- **neck/body** — no part morphs; `body_warp` moves the body (3.7).

### 3.7 Body, breath and physics

`body_warp` control-point weight `w(y)`: 1 for rows at or above `shoulder_y`,
`1 − smoothstep(shoulder_y, H, y)` below (the cut-off waist stays put). 1D
morphs:

| morph | key at the extreme (control point `p`) |
|---|---|
| `Breath [0,1]` | `dy = −0.03 · hh · w_b(y)`, `w_b` = `w` but ⅔ above `chin_y` (the head lifts less than the shoulders) |
| `BodyAngleX [-10,10]` | `dx = ±0.10 · hh · w` |
| `BodyAngleY [-10,10]` | `dy = ∓0.06 · hh · w` |
| `BodyAngleZ [-10,10]` | rotate `p` by `±4° · w` about `(axis_x, H)` |
| `AngleX [-30,30]` | `0.3 ×` the `BodyAngleX` key (the body follows the head) |
| `AngleZ [-30,30]` | rotate by `±1.2° · w` about `(axis_x, H)` |

Every body morph moves the control points above `chin_y` as one rigid piece
(the same translation, or the same rotation), so the head, which hangs from
`body_warp`, is carried and never squashed; Iki gets this by riding its warp
rigidly (`warpRigidFrame`), our per-point chain gets it from the lattice
itself. (Iki also narrows the turning torso by 5 %; left out until it can be
confined below the neck.)

Physics rigs (normalized units: output `±1` = full sway amplitude, so Iki's
scales divide by its ±20 sway range):

| rig | inputs (weight, mode) | output, scale | m, k, c |
|---|---|---|---|
| `hair_front` | AngleX (1, lag), AngleZ (0.64, lag), AmbientSway (0.25, follow) | `HairFront`, 0.7 | 1, 77, 7 (f₀ 1.4 Hz, ζ 0.4) |
| `hair_side` | AngleX (1, lag), AngleZ (0.64, lag), AmbientSway (0.3, follow) | `HairSide`, 0.7 | 1, 50, 5.6 |
| `hair_back` | AngleX (1, lag), AngleZ (0.4, lag), AmbientSway (1.73, lag) | `HairBack`, 0.35 | 1, 32, 4.5 (f₀ 0.9 Hz) |

### 3.8 Expressions

Emit a small default set with descriptions an LLM can pick from (values are a
starting point; tune by eye): `smile` (MouthForm 1 overwrite, eyes × 0.85,
Cheek + 0.4, brows + 0.2), `sad` (MouthForm −0.7, brows angle −0.6, brows −0.2,
eyes × 0.85), `angry` (brows angle +0.8, brows −0.4, MouthForm −0.5),
`surprised` (brows +1, MouthOpenY 0.4 overwrite), `shy` (Cheek 1 overwrite,
MouthForm 0.3, gaze Y −0.3), `eyes_closed` (both eyes 0 overwrite).

### 3.9 Checks, report and tests

- Validate the model before returning it (`Model::validate`).
- Fold check (diagnostic, like Iki's `folds.ts`): evaluate every corner of
  the parameter box (head angles × body × eyes × mouth), and report triangles
  whose signed area flips or shrinks below 10 % of rest, except the
  intentional closures (eye white, lower lash, mouth interior).
- Report the measurements, the warps and any dropped motions so the CLI can
  print them and write `rig.json` beside the model for the user's check.
- Tests: synthetic layer sets (rectangles, as in `vts-layers`'s See-through
  tests) for every rule above (the white collapses at `EyeOpen 0`; the nose
  moves more than the plate at `AngleX 30`; physics outputs exist; warps cover
  their children); the real sample when present: rig it, evaluate the parameter
  corners, assert finite output and no unexpected folds.

## 4. Renderer plan (`vts-render`)

One renderer on **wgpu** for every target: Vulkan/Metal/DX12 on desktop,
WebGPU in browsers that have it and the WebGL2 backend elsewhere. The same
code runs on native and wasm; only device creation and readback differ.

- **Upload once** (`Renderer::new(device, queue, &Rig, target_format)`): each
  page decoded, converted to premultiplied alpha, mipmapped on the CPU (box
  filter on premultiplied texels) and uploaded as `Rgba8Unorm`; one index
  buffer and one UV buffer for all parts (per-part ranges); one dynamic
  position buffer sized for all vertices.
- **Per frame** (`prepare(queue, &Frame, view)`): write all positions in one
  `write_buffer`; per-part uniforms (opacity) in a dynamic-offset uniform
  buffer (WebGL2 has no storage buffers); the view uniform maps a model rect
  (the canvas by default) to the target with aspect-preserving fit and a `y`
  flip into clip space.
- **Draw** back to front with premultiplied blending (`One`,
  `OneMinusSrcAlpha`). Colour math stays in sRGB-encoded space, as in the
  painting tools the art comes from: textures and targets are `Unorm`, not
  `UnormSrgb`.
- **Clip masks via stencil** (`Depth24PlusStencil8`, available on WebGL2 and
  WebGPU): for each clipped part take the next reference `r` (1..=255): draw
  its masks with the mask pipeline (no colour writes, fragment discarded when
  `alpha · opacity < 0.5`, stencil `Always`/`Replace` with `r`), then the part
  with stencil `Equal r`. When `r` wraps, reset the stencil with a full-screen
  triangle writing 0 (no mid-pass clears in wgpu). Three pipelines: normal,
  mask-write, clipped.
- **Offscreen** (`render_image(&Rig, &Frame, &RenderOptions) -> Image`,
  native only): headless instance and adapter (software fallback allowed),
  render into an `Rgba8Unorm` texture, copy out with 256-byte-aligned rows,
  map, un-premultiply to straight alpha. Used by `vts render` and by tests.
- **Tests**: small synthetic models (a quad clipped to a circle mask, two
  overlapping translucent quads) compared pixel by pixel with tolerance against
  a CPU reference; skipped with a message when no adapter exists (CI without
  GPU or software Vulkan).
- Later: 4× MSAA for clip edges, per-part tint and blend modes.

## 5. Viewer plan (`vts-studio`)

`eframe` on the **wgpu** backend, one app for desktop and the browser.

- The puppet renders through `vts-render` into an offscreen texture sized to
  the view in physical pixels (its own stencil, independent of egui's pass),
  registered with egui as a native texture and shown as an image (egui
  expects premultiplied alpha, which the renderer produces).
- Each frame: `dt = ctx.input(|i| i.stable_dt)`, `puppet.update(dt)`,
  render, `ctx.request_repaint()` while idle or physics run.
- Side panel: open a model (file dialog / drag-and-drop; a URL on the web);
  parameter sliders grouped head / eyes / mouth / brows / body, physics
  outputs shown read-only; idle toggle and per-channel checkboxes; expression
  buttons; a lip-sync test (slider and a "talk" oscillator); "follow mouse"
  for the gaze target.
- **Desktop companion mode**: `ViewportBuilder::with_transparent(true)`,
  `with_decorations(false)`, `with_always_on_top()`, a size fitted to the
  puppet; transparent clear colour; panels hidden; dragging the puppet sends
  `ViewportCommand::StartDrag`; right-click menu to resize, return to the
  editor or quit. Later: click-through on transparent pixels with
  `ViewportCommand::MousePassthrough`, hit-tested on the CPU against the
  frame's triangles. Platform notes: transparency needs a compositor on X11;
  Wayland compositors may ignore always-on-top (the protocol has no such
  request).

## 6. Deferred

Keyframed motions (nod, shake, wave), occlusion parts, draw-order keyforms,
per-part tint and blend modes, multi-segment pendulum physics, arm roles and
poses, `mouth_open` / lip-set roles, eyewear, vowel mouth shapes, a binary
container format.
