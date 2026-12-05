//! Every tunable number of the auto-rigger, in one place, so the rig can be
//! retuned by eye without hunting through the modules (`docs/design/rig.md`
//! section 3). Lengths are in the head unit `hh` (eye row to chin tip) unless
//! a name says pixels; angles are degrees, clockwise on screen.
//!
//! Ported from Iki (MIT): `packages/editor/src/auto-rig/profile.ts` (the
//! turn, nod, roll and amplitude values), `drivers.ts` (sway, hang, blink,
//! lash, gaze, brow and mouth-form shapes), `body.ts` (body motions) and
//! `generate.ts` (physics springs). Values marked "own" are this design's,
//! not Iki's.

use vts_model::param;

// --- 3.2 measurements -------------------------------------------------------

/// Crop boxes: pixels with at least this alpha.
pub const CROP_ALPHA: u8 = 8;
/// Landmark boxes and "opaque": pixels with at least this alpha.
pub const OPAQUE_ALPHA: u8 = 128;
/// The chin is searched within this share of the face width of the axis.
pub const CHIN_BAND: f32 = 0.15;
/// The shoulder row is the first body row wider than this many face widths.
pub const SHOULDER_SPAN: f32 = 1.5;
/// Without such a row, the shoulders sit this far below the chin, hh.
pub const SHOULDER_FALLBACK: f32 = 0.5;
/// Without an iris layer, an iris is this share of its eye white's width.
pub const IRIS_FALLBACK: f32 = 0.46;
/// A side lock without an uncovered opaque row roots this far down its box.
pub const SIDE_ROOT_FALLBACK: f32 = 0.25;
/// A face narrower than this many pixels cannot be meshed (Iki's `MIN_FACE_PX`).
pub const MIN_FACE_PX: f32 = 24.0;

// --- 3.3 meshes and atlas ---------------------------------------------------

/// Atlas pages are at most this many pixels a side (what every WebGL2
/// device supports).
pub const MAX_PAGE: u32 = 2048;
/// Sprite origins and padded sizes are multiples of this, and sprites keep
/// at least this much transparent gap, so the renderer's four mip levels
/// (1/8 at the last) never blend two sprites.
pub const ATLAS_ALIGN: u32 = 8;
/// A mesh cell is kept when a texel of alpha >= `CROP_ALPHA` lies within this
/// many pixels of it.
pub const CELL_REACH: f32 = 2.0;

/// How finely a mesh or lattice is cut: about `hh / per_hh` pixels per cell,
/// `min..=max` cells a side.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cells {
    pub per_hh: f32,
    pub min: u16,
    pub max: u16,
}

const fn cells(per_hh: f32, min: u16, max: u16) -> Cells {
    Cells { per_hh, min, max }
}

/// Eyes, irises, lashes, brows, nose, blush and the mouth.
pub const FEATURE_CELLS: Cells = cells(12.0, 2, 12);
pub const FACE_CELLS: Cells = cells(7.0, 4, 24);
/// Finer than the bangs alone need, so split locks bend smoothly.
pub const HAIR_FRONT_CELLS: Cells = cells(8.0, 3, 40);
/// Rows matter for a lock's sway.
pub const HAIR_SIDE_CELLS: Cells = cells(10.0, 3, 24);
pub const HAIR_BACK_CELLS: Cells = cells(3.5, 3, 18);
pub const BODY_CELLS: Cells = cells(4.0, 2, 16);
/// Own: glasses, cut as finely as their lattice (`EYEWEAR_GRID`), since one
/// frame spans both eyes and the turn's field curves across it; cells
/// without paint drop out, so a thin frame keeps only those along it.
pub const EYEWEAR_CELLS: Cells = cells(16.0, 2, 48);
/// Own: the mouth's mesh has at least this many columns, so its parting
/// line and the opening's curve are smooth even on a small mouth.
pub const MOUTH_MIN_COLS: u16 = 8;
/// The synthesized mouth interior's rows of cells (its columns are the
/// mouth's).
pub const MOUTH_INNER_ROWS: u16 = 2;
/// The mouth's lip line takes over the nearest interior row within this
/// share of a cell; otherwise a row is added.
pub const LIP_SNAP: f32 = 0.25;

// --- 3.4 deformer tree ------------------------------------------------------

/// Every warp's rect is grown by this much past what its members can reach.
pub const WARP_GROW: f32 = 0.05;

// --- 3.5 head turn, nod and roll -------------------------------------------

/// `AngleX` / `AngleY` / `AngleZ` stops of every turn, nod and roll morph.
pub const HEAD_STOPS: [f32; 3] = [-30.0, 0.0, 30.0];

/// Own: `AngleX` ±30 turns the head's surface this far, degrees (the angle
/// the picture shows, not the parameter's), and `AngleY` ±30 pitches it
/// `NOD_PITCH_DEG`.
pub const TURN_YAW_DEG: f32 = 25.0;
pub const NOD_PITCH_DEG: f32 = 15.0;
/// Own: the head ellipsoid. Its half-width is `HEAD_WIDTH` times half the
/// face's widest row above the ears, its half-height `HEAD_HEIGHT` times
/// half the span from the face's top to the chin (centred between them),
/// and its depth `HEAD_DEPTH` times half that widest row: the face's edges
/// then sit inside the rim, where the surface still has depth, so the
/// outline moves with it.
pub const HEAD_WIDTH: f32 = 1.1;
pub const HEAD_HEIGHT: f32 = 1.15;
pub const HEAD_DEPTH: f32 = 0.8;
/// Own: the widest row is at least this share of the face's width (a
/// forehead showing only a sliver above the ears' band would shrink the
/// head and its turn to nothing), and the depth at most `HEAD_DEPTH_MAX`
/// times the half-height: the surface's slope down the face, up to 1.6
/// times depth over half-height (1.15 times more on the bangs' shell),
/// then stays under 2.2, so a nod's 15° pitch keeps every cell at 0.4 of
/// its height and the frame pin's inversion converges (a face three times
/// wider than tall folded).
pub const HEAD_MIN_WIDTH: f32 = 0.5;
pub const HEAD_DEPTH_MAX: f32 = 1.2;
/// Own: the face's width is measured on rows down to this far above the
/// eye row, hh, where ears usually start.
pub const HEAD_EAR_CLEAR: f32 = 0.25;
/// Own: the surface is a sphere out to `SURFACE_SPHERE` of the ellipse's
/// radius, then eases to flat at `SURFACE_EDGE` (`turn::surface_depth`);
/// past that, points move as the edge does on their ray.
pub const SURFACE_SPHERE: f32 = 0.8;
pub const SURFACE_EDGE: f32 = 1.3;
/// Own: features lie this far in front of the face's surface, in shares
/// of the head's depth, so they lead it on a turn: the eyes a little, the
/// brows on the brow ridge, the mouth on the lips, the nose most, its tip
/// more than its top.
pub const EYE_LIFT: f32 = 0.03;
pub const BROW_LIFT: f32 = 0.06;
pub const MOUTH_LIFT: f32 = 0.05;
pub const NOSE_LIFT_TOP: f32 = 0.08;
pub const NOSE_LIFT_TIP: f32 = 0.25;
/// Own: the nose's lift rises from its top to its tip over at least this
/// share of the head's depth up from the tip (a nod then keeps a cell over
/// a small nose at 0.55 of its height).
pub const NOSE_RAMP: f32 = 0.15;
/// Own: glasses rest on the nose's bridge, so they ride the head's surface
/// at the bridge's lift, the nose's at its top: in front of the eyes and
/// the brows, behind the nose's tip.
pub const EYEWEAR_LIFT: f32 = NOSE_LIFT_TOP;
/// Own: toward the rim, where the face's surface has turned away, the
/// glasses' lift is at most this share of the bangs' lead over the face
/// there (`HAIR_SHELL` of the surface's depth), whichever is less: the end
/// pieces and temples settle onto the face's surface, behind the bangs drawn
/// over them, and past the surface's edge move as the face does. The lift
/// is the bridge's out to where the surface's depth is 0.8 (`r` 0.6). A
/// constant lift led the bangs past `r` 0.85, against the order they are
/// drawn in, and floated the temples ahead of the ears.
pub const EYEWEAR_RIM: f32 = 2.0 / 3.0;
/// Own: the bangs lie on a shell this much deeper than the face's surface
/// (the same ellipse), so they ride in front of the forehead and lead it,
/// while locks beside the cheeks, where the surface has turned away, move
/// as the cheeks' edges do.
pub const HAIR_SHELL: f32 = 0.15;
/// Own: the back hair moves as a point this far behind the head's centre
/// does (a share of its depth): the other way from the face.
pub const HAIR_BACK_DEPTH: f32 = 0.15;
/// Own: each turn warp's lattice is a grid of cells about `hh / x` wide,
/// fine where the surface curves (the face, the bangs) and on small
/// features, coarse on the back hair (whose field is even).
pub const FACE_GRID: f32 = 10.0;
pub const EYE_GRID: f32 = 16.0;
pub const BROW_GRID: f32 = 12.0;
pub const NOSE_GRID: f32 = 16.0;
pub const MOUTH_GRID: f32 = 16.0;
pub const EYEWEAR_GRID: f32 = 16.0;
pub const HAIR_FRONT_GRID: f32 = 8.0;
pub const HAIR_BACK_GRID: f32 = 3.0;
/// No turn lattice is cut finer than twice the canvas's larger side over
/// this many cells.
pub const MAX_HEAD_CELLS: u16 = 160;

/// `AngleZ` ±30 rolls the head this far in the world.
pub const ROLL_DEG: f32 = 14.0;
/// Long back hair gives back this share of the roll by hanging, rising from
/// the chin to its tips.
pub const HAIR_BACK_HANG: f32 = 0.35;
/// A side lock gives back this share, rising over `SIDE_HANG_BAND` below its
/// root.
pub const HAIR_SIDE_HANG: f32 = 0.45;
pub const SIDE_HANG_BAND: f32 = 0.2;
/// Own: hair cut by the canvas's left or right edge stays on that edge,
/// easing back to its own motion over this far in from it, hh.
pub const FRAME_SIDE_BAND: f32 = 0.5;
/// Own: the frame pin's `AngleZ` and `BodyAngleZ` morphs undo rotations,
/// whose offsets are not linear in the angle, so they take finer stops: the
/// cut edge then strays at most about 0.2 px between keys (with
/// `[-30, 0, 30]` it rose 2.7 px at `AngleZ` ±15).
pub const PIN_ROLL_STOPS: [f32; 9] = [-30.0, -22.5, -15.0, -7.5, 0.0, 7.5, 15.0, 22.5, 30.0];
pub const PIN_BODY_ROLL_STOPS: [f32; 5] = [-10.0, -5.0, 0.0, 5.0, 10.0];
/// Own: a pair of parameters gets a 2D pin morph when their combined pose
/// needs at least this many pixels beyond the sum of their single keys
/// somewhere on the part (a roll turns the offsets of the other motions).
pub const PIN_PAIR_MIN: f32 = 0.05;
/// Own: a frame-cut lock's pin blends to the body from the end of its hang,
/// or from the chin when that end lies within this of the canvas bottom, hh
/// (a lock rooted near the bottom: started there, its last rows folded).
pub const PIN_RAMP: f32 = 1.0;

// --- 3.6 per-role motions ---------------------------------------------------

/// The lid comes down this share of the eye's height: the crease. Own
/// (Iki: 0.6): the white folds onto the crease from both sides, so with 0.6
/// its lower edge rose 0.4 of the eye on a blink and cut the iris flat at the
/// bottom in half-closed and smiling eyes (`EyeOpen` 0.85).
pub const BLINK: f32 = 0.72;
/// The closed upper lash's bottom lands this share of the eye's height
/// under the crease, ...
pub const LASH_UNDER: f32 = 0.04;
/// ... keeps this share of its thickness ...
pub const LASH_THIN: f32 = 0.5;
/// ... and its middle sags this share of its height.
pub const LASH_SAG: f32 = 0.3;
/// Own: a smiling eye (`EyeSmile` 1) shut closes onto an arch whose ends lie
/// `SMILE_DROP` of the eye's height under the crease and whose middle rises
/// `SMILE_ARCH` above them (`^`); open, its lower lid's middle lifts
/// `SMILE_LIFT` of the eye's height.
pub const SMILE_DROP: f32 = 0.1;
pub const SMILE_ARCH: f32 = 0.35;
pub const SMILE_LIFT: f32 = 0.35;
/// Own: an eye whose lower lash spans less than `LID_DRAWN` of its width
/// gets a lid line painted along its white's lower edge (`lid.rs`), shown
/// while the eye smiles open: `LID_THICK` of the eye's height thick in the
/// middle (at least `LID_THICK_MIN` px), at `LID_ALPHA`, in the upper
/// lash's colour (`LID_INK` without one).
pub const LID_DRAWN: f32 = 0.4;
pub const LID_THICK: f32 = 0.05;
pub const LID_THICK_MIN: f32 = 1.5;
pub const LID_ALPHA: f32 = 0.9;
pub const LID_INK: [u8; 3] = [70, 40, 45];
/// The iris travels this many iris widths sideways, `GAZE_Y` up and down.
pub const GAZE_X: f32 = 0.2;
pub const GAZE_Y: f32 = 0.1;
/// A brow rises and falls this far, hh, and tilts this many degrees.
pub const BROW_RAISE: f32 = 0.15;
pub const BROW_TILT_DEG: f32 = 15.0;
/// Own: the open mouth's height over its rest width (Iki opens a single
/// drawing to 0.8), ...
pub const MOUTH_OPEN_HEIGHT: f32 = 0.6;
/// ... and at most this, hh, so a wide smile does not drop its jaw.
pub const MOUTH_OPEN_MAX: f32 = 0.12;
/// The upper lip takes this share of the opening, the lower lip the rest.
pub const MOUTH_UPPER_SHARE: f32 = 0.15;
/// Own: the opening tapers to the corners as `(1 − u²)^MOUTH_OPEN_TAPER`,
/// `u` the distance from the mouth's centre in half-widths (0.5: an
/// ellipse), so the corners stay closed and the lips part in a lens.
pub const MOUTH_OPEN_TAPER: f32 = 0.5;
/// Own: the open mouth widens by this share of each point's distance from
/// its centre (Iki widens 1.2x, i.e. 0.2), ...
pub const MOUTH_WIDEN: f32 = 0.1;
/// ... and a small mouth by up to `MOUTH_SMALL_WIDEN` more, in proportion
/// to how far it falls short of `MOUTH_REF_W` hh wide; its opening is at
/// least `MOUTH_OPEN_MIN` hh tall, so a small mouth still reads when it
/// talks (the sample's 17 px ring opened 10 px).
pub const MOUTH_SMALL_WIDEN: f32 = 0.3;
pub const MOUTH_REF_W: f32 = 0.3;
pub const MOUTH_OPEN_MIN: f32 = 0.08;
/// Own: `ParamMouthWidth` +1 widens the mouth by this share of each point's
/// distance from its centre, −1 narrows it by `MOUTH_NARROW` (vowels).
pub const MOUTH_WIDE: f32 = 0.25;
pub const MOUTH_NARROW: f32 = 0.35;
/// The interior's colour: the darkest mouth colour mixed this much with
/// `MOUTH_INNER_TINT`.
pub const MOUTH_INNER_TINT: [u8; 3] = [0x7a, 0x2a, 0x35];
pub const MOUTH_INNER_MIX: f32 = 0.5;
/// Own: the interior shows fully once the mouth is this open (its opacity
/// ramps from 0 over this much; its shape opens linearly all the way).
pub const MOUTH_INNER_SHOW: f32 = 0.1;
/// Own: a lighter tongue shades the interior's lower part, mixed in up to
/// `MOUTH_TONGUE_MIX`, inside an ellipse centred at `MOUTH_TONGUE_AT`
/// (across, down: shares of the opening's half-width and of its height from
/// its top) with these radii; the top darkens by up to `MOUTH_TOP_SHADE`
/// over its upper `MOUTH_TOP_BAND`.
pub const MOUTH_TONGUE: [u8; 3] = [0xc8, 0x6e, 0x6e];
pub const MOUTH_TONGUE_MIX: f32 = 0.55;
pub const MOUTH_TONGUE_AT: [f32; 2] = [0.0, 1.0];
pub const MOUTH_TONGUE_RADII: [f32; 2] = [0.6, 0.5];
pub const MOUTH_TOP_SHADE: f32 = 0.3;
pub const MOUTH_TOP_BAND: f32 = 0.45;
/// `MouthForm`: the mouth widens by this share at a smile, `..._FROWN` at a
/// frown, and its corners lift `MOUTH_FORM_LIFT` of its height (relative to
/// `MOUTH_FORM_PIVOT`, the share of the lift the middle goes the other way).
/// Own: a mouth drawn as a line has almost no height, and its smile was
/// 2 px: the lift is at least `MOUTH_FORM_LIFT_WIDE` of the mouth's width.
pub const MOUTH_FORM_WIDEN_SMILE: f32 = 0.12;
pub const MOUTH_FORM_WIDEN_FROWN: f32 = 0.03;
pub const MOUTH_FORM_LIFT: f32 = 0.3;
pub const MOUTH_FORM_LIFT_WIDE: f32 = 0.22;
pub const MOUTH_FORM_PIVOT: f32 = 0.3;
/// At `Cheek` 0 a blush shows at this opacity; at 1 as drawn.
pub const BLUSH_REST: f32 = 0.4;
/// A blush the rigger paints for a set without one (hidden at `Cheek` 0, so
/// the model at rest is the picture): under each eye, its centre
/// `BLUSH_BELOW` eye widths below the eye's lower edge and `BLUSH_OUT`
/// toward the ear, `BLUSH_RX` by `BLUSH_RY` eye widths in radius, ...
pub const BLUSH_BELOW: f32 = 0.3;
pub const BLUSH_OUT: f32 = 0.08;
pub const BLUSH_RX: f32 = 0.5;
pub const BLUSH_RY: f32 = 0.22;
/// ... the cheek's skin colour moved this far toward `BLUSH_PINK`, at this
/// opacity in the middle, fading to nothing at the rim.
pub const BLUSH_PINK: [u8; 3] = [240, 100, 115];
pub const BLUSH_TINT: f32 = 0.7;
pub const BLUSH_ALPHA: f32 = 0.6;
/// A hair tip travels this far at full sway, hh, growing down the layer as
/// `share^SWAY_CURVE` (back hair, side-lock layers, bangs cut by the frame).
pub const SWAY: f32 = 0.24;
pub const SWAY_CURVE: f32 = 1.4;
/// Own: the bangs' tips travel this far at full `HairFront`, hh, ...
pub const SWAY_BANGS: f32 = 0.12;
/// ... a lock split from them this far at full `HairSideL/R` (its whole
/// length) and this much more at full `HairSideL2/R2` (its lower segment,
/// from `LOCK_TIP_FROM` of its length down): a two-link pendulum.
pub const SWAY_LOCK: f32 = 0.22;
pub const SWAY_LOCK_TIP: f32 = 0.12;
pub const LOCK_TIP_FROM: f32 = 0.45;
/// Own: a `hair_front` column is a lock's when its paint reaches this far
/// below the eye row, hh (the bangs end near the eyes); runs of such
/// columns closer than `LOCK_GAP` hh join, and runs narrower than
/// `LOCK_MIN_WIDTH` hh are strands of the bangs.
pub const LOCK_DROP: f32 = 0.35;
pub const LOCK_GAP: f32 = 0.03;
pub const LOCK_MIN_WIDTH: f32 = 0.08;
/// Own: a lock swings from this far above the eye row, hh (above it, it is
/// the bangs' mass, but its columns are held: rig.md 6) ...
pub const LOCK_ROOT: f32 = 0.1;
/// ... and its sway reaches at least this far past its columns, hh, easing
/// out, so a lock swinging into the bangs' columns does not fold the
/// triangles bridging them; ...
pub const LOCK_BLEND: f32 = 0.35;
/// ... farther down the lock, as far as keeps the sway's slope across that
/// band under this (a cell beside the lock keeps at least `1 − LOCK_SHEAR`
/// of its width with the lock's links and the bangs at full and opposite).
/// Revised after review: a fixed 0.35 hh band let a lock swinging against
/// the bangs flip silver's strands beside its tip (to −0.51 of their area).
pub const LOCK_SHEAR: f32 = 0.75;

// --- 3.7 body, breath and physics -------------------------------------------

/// One body motion at a key (`docs/design/rig.md` 3.7): a slide (hh), a
/// roll about `(axis_x, canvas bottom)` (degrees), a twist of the torso on
/// its cylinder (degrees, + carries the chest to the viewer's right) and a
/// widening of the chest (a share of each point's distance from the axis),
/// each scaled by the row weight `w` in `body_warp`; `upper_body` (the
/// head) takes the motion of the neck, at the axis on the shoulders' row.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BodyPose {
    pub offset: [f32; 2],
    pub roll: f32,
    pub twist: f32,
    pub widen: f32,
}

/// One body motion: its parameter, stops, the motion at a value, and the
/// share of it the head takes (`upper_body`).
#[derive(Debug, Clone, Copy)]
pub struct BodyMotion {
    pub param: &'static str,
    pub stops: &'static [f32],
    pub at: fn(f32) -> BodyPose,
    pub head_share: f32,
    /// Whether the motion exists without a body layer (only the breath).
    pub without_body: bool,
}

/// A breath lifts the shoulders this far, hh, and widens the chest by
/// `BREATH_WIDEN`; the head rises two thirds as much.
pub const BREATH: f32 = 0.03;
pub const BREATH_WIDEN: f32 = 0.015;
pub const BREATH_HEAD_SHARE: f32 = 2.0 / 3.0;
/// Own: `BodyAngleX` ±10 twists the torso this far on its cylinder (less
/// than the head turns), ...
pub const BODY_TWIST_DEG: f32 = 10.0;
/// ... whose depth is this share of its half-width (measured on the
/// shoulders' row).
pub const TORSO_DEPTH: f32 = 0.5;
/// `BodyAngleY` +10 raises the upper body this far (−10 bows it), hh.
pub const BODY_BOW: f32 = 0.08;
/// `BodyAngleZ` ±10 leans it this many degrees about the canvas bottom.
pub const BODY_ROLL_DEG: f32 = 5.0;
/// The body follows the head's turn, nod and roll at these shares of its
/// own twist, bow and lean, so the head's idle drift sways it too.
pub const BODY_FOLLOW_TWIST: f32 = 0.35;
pub const BODY_FOLLOW_BOW: f32 = 0.25;
pub const BODY_FOLLOW_ROLL: f32 = 0.3;
/// Own: the neck's top follows this share of the chin's turn and nod,
/// easing to none at the shoulders.
pub const NECK_FOLLOW: f32 = 0.5;
/// Own: `body_warp`'s lattice is a grid of cells `hh / BODY_GRID` wide
/// through the axis and the canvas bottom (fine enough for the twist's
/// curve).
pub const BODY_GRID: f32 = 8.0;
/// Own: the body's weight eases from 1 to 0 over at least this, hh (and two
/// grid cells), starting above the shoulders' row when that lies nearer
/// the body's bottom (a crop showing only the shoulders' top).
pub const BODY_RAMP: f32 = 0.3;

const fn slide(x: f32, y: f32) -> BodyPose {
    BodyPose { offset: [x, y], roll: 0.0, twist: 0.0, widen: 0.0 }
}

pub const BODY_MOTIONS: [BodyMotion; 7] = [
    BodyMotion {
        param: param::BREATH,
        stops: &[0.0, 1.0],
        at: |v| BodyPose { widen: v * BREATH_WIDEN, ..slide(0.0, -v * BREATH) },
        head_share: BREATH_HEAD_SHARE,
        without_body: true,
    },
    BodyMotion {
        param: param::BODY_ANGLE_X,
        stops: &[-10.0, 0.0, 10.0],
        at: |v| BodyPose { twist: v / 10.0 * BODY_TWIST_DEG, ..BodyPose::default() },
        head_share: 1.0,
        without_body: false,
    },
    BodyMotion {
        param: param::BODY_ANGLE_Y,
        stops: &[-10.0, 0.0, 10.0],
        at: |v| slide(0.0, -v / 10.0 * BODY_BOW),
        head_share: 1.0,
        without_body: false,
    },
    BodyMotion {
        param: param::BODY_ANGLE_Z,
        stops: &[-10.0, 0.0, 10.0],
        at: |v| BodyPose { roll: v / 10.0 * BODY_ROLL_DEG, ..BodyPose::default() },
        head_share: 1.0,
        without_body: false,
    },
    BodyMotion {
        param: param::ANGLE_X,
        stops: &HEAD_STOPS,
        at: |v| BodyPose { twist: v / 30.0 * BODY_FOLLOW_TWIST * BODY_TWIST_DEG, ..BodyPose::default() },
        head_share: 1.0,
        without_body: false,
    },
    BodyMotion {
        param: param::ANGLE_Y,
        stops: &HEAD_STOPS,
        at: |v| slide(0.0, -v / 30.0 * BODY_FOLLOW_BOW * BODY_BOW),
        head_share: 1.0,
        without_body: false,
    },
    BodyMotion {
        param: param::ANGLE_Z,
        stops: &HEAD_STOPS,
        at: |v| BodyPose { roll: v / 30.0 * BODY_FOLLOW_ROLL * BODY_ROLL_DEG, ..BodyPose::default() },
        head_share: 1.0,
        without_body: false,
    },
];

/// The head's own roll at `AngleZ` ±30: the world roll less what the body's
/// follow already gives it.
pub fn head_roll(has_body: bool) -> f32 {
    if has_body { ROLL_DEG - BODY_FOLLOW_ROLL * BODY_ROLL_DEG } else { ROLL_DEG }
}

/// A physics rig of 3.7 (outputs normalized: ±1 is the full sway of 3.6, so
/// Iki's scales are divided by its ±20 sway range).
#[derive(Debug, Clone, Copy)]
pub struct Spring {
    pub id: &'static str,
    /// `(parameter, weight, lag)`.
    pub inputs: &'static [(&'static str, f32, bool)],
    pub output: &'static str,
    pub scale: f32,
    pub mass: f32,
    pub stiffness: f32,
    pub damping: f32,
}

/// The locks split from the bangs swing on parameters of their own (not
/// Live2D standard ids): the character's left lock (on the viewer's right)
/// and right lock, each a two-link chain whose lower link follows the upper.
pub const HAIR_SIDE_L: &str = "ParamHairSideL";
pub const HAIR_SIDE_R: &str = "ParamHairSideR";
pub const HAIR_SIDE_L2: &str = "ParamHairSideL2";
pub const HAIR_SIDE_R2: &str = "ParamHairSideR2";

const HEAD_LAG: [(&str, f32, bool); 4] = [
    (param::ANGLE_X, 1.0, true),
    (param::ANGLE_Z, 0.64, true),
    (param::BODY_ANGLE_X, 0.4, true),
    (param::BODY_ANGLE_Z, 0.4, true),
];

/// The springs. Inputs a model does not declare are left out (a rig with
/// none left is dropped). Own, revised after the first visual review (the
/// hair barely moved): larger output scales, the body's twist and lean as
/// inputs, and the split locks' chains; v1's three springs were Iki's.
pub const SPRINGS: [Spring; 7] = [
    Spring {
        id: "hair_front",
        inputs: &[HEAD_LAG[0], HEAD_LAG[1], HEAD_LAG[2], HEAD_LAG[3], (param::AMBIENT_SWAY, 0.3, false)],
        output: param::HAIR_FRONT,
        scale: 1.0,
        mass: 1.0,
        stiffness: 77.0,
        damping: 6.0,
    },
    Spring {
        id: "hair_side",
        inputs: &[HEAD_LAG[0], HEAD_LAG[1], HEAD_LAG[2], HEAD_LAG[3], (param::AMBIENT_SWAY, 0.3, false)],
        output: param::HAIR_SIDE,
        scale: 0.9,
        mass: 1.0,
        stiffness: 50.0,
        damping: 5.0,
    },
    Spring {
        id: "hair_side_L",
        inputs: &[
            (param::ANGLE_X, 1.3, true),
            (param::ANGLE_Z, 0.8, true),
            HEAD_LAG[2],
            HEAD_LAG[3],
            (param::AMBIENT_SWAY, 0.35, false),
        ],
        output: HAIR_SIDE_L,
        scale: 1.0,
        mass: 1.0,
        stiffness: 38.0,
        damping: 3.6,
    },
    Spring {
        id: "hair_side_L2",
        inputs: &[(HAIR_SIDE_L, 1.0, false), (param::ANGLE_X, 0.5, true)],
        output: HAIR_SIDE_L2,
        scale: 1.0,
        mass: 1.0,
        stiffness: 26.0,
        damping: 3.0,
    },
    Spring {
        id: "hair_side_R",
        inputs: &[
            (param::ANGLE_X, 1.3, true),
            (param::ANGLE_Z, 0.8, true),
            HEAD_LAG[2],
            HEAD_LAG[3],
            (param::AMBIENT_SWAY, 0.3, false),
        ],
        output: HAIR_SIDE_R,
        scale: 1.0,
        mass: 1.0,
        stiffness: 42.0,
        damping: 3.8,
    },
    Spring {
        id: "hair_side_R2",
        inputs: &[(HAIR_SIDE_R, 1.0, false), (param::ANGLE_X, 0.5, true)],
        output: HAIR_SIDE_R2,
        scale: 1.0,
        mass: 1.0,
        stiffness: 29.0,
        damping: 3.2,
    },
    Spring {
        id: "hair_back",
        inputs: &[
            (param::ANGLE_X, 1.0, true),
            (param::ANGLE_Z, 0.4, true),
            HEAD_LAG[2],
            HEAD_LAG[3],
            (param::AMBIENT_SWAY, 1.73, true),
        ],
        output: param::HAIR_BACK,
        scale: 0.6,
        mass: 1.0,
        stiffness: 32.0,
        damping: 4.0,
    },
];

/// A parameter the rigger declares that is not a Live2D standard id:
/// `(id, name, min, max, default)`.
pub type Custom = (&'static str, &'static str, f32, f32, f32);

/// Live2D's eye-smile ids (not in `vts_model::param`'s list): 0 plain, 1
/// smiling (3.6).
pub const EYE_L_SMILE: &str = "ParamEyeLSmile";
pub const EYE_R_SMILE: &str = "ParamEyeRSmile";
/// Own: the mouth's width for vowels, −1 pursed .. 1 wide.
pub const MOUTH_WIDTH: &str = "ParamMouthWidth";

pub const CUSTOM_PARAMS: [Custom; 7] = [
    (EYE_L_SMILE, "Left eye smile", 0.0, 1.0, 0.0),
    (EYE_R_SMILE, "Right eye smile", 0.0, 1.0, 0.0),
    (MOUTH_WIDTH, "Mouth width", -1.0, 1.0, 0.0),
    (HAIR_SIDE_L, "Left lock sway", -1.0, 1.0, 0.0),
    (HAIR_SIDE_L2, "Left lock tip sway", -1.0, 1.0, 0.0),
    (HAIR_SIDE_R, "Right lock sway", -1.0, 1.0, 0.0),
    (HAIR_SIDE_R2, "Right lock tip sway", -1.0, 1.0, 0.0),
];

/// Own: the vowels as mouth poses a lip-sync host drives
/// (`docs/design/rig.md` 3.6): `(vowel, MouthOpenY, MouthForm,
/// MouthWidth)`, the opening scaled by the voice's loudness.
pub const VOWELS: [(char, f32, f32, f32); 5] = [
    ('a', 1.0, 0.0, 0.1),
    ('i', 0.3, 0.5, 0.7),
    ('u', 0.35, -0.1, -0.8),
    ('e', 0.55, 0.3, 0.4),
    ('o', 0.75, -0.1, -0.5),
];

// --- 3.8 expressions --------------------------------------------------------

/// How an expression value combines (mirrors `vts_model::Blend`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mix {
    Add,
    Multiply,
    Overwrite,
}

/// A default expression: id, description, `(parameter, value, blend)`, and
/// the parameters its look rests on (a model declaring none of them could
/// not show what the description promises; empty when nothing beyond what
/// every model declares).
pub type ExpressionSpec = (&'static str, &'static str, &'static [(&'static str, f32, Mix)], &'static [&'static str]);

const BROWS: &[&str] = &[param::BROW_L_Y, param::BROW_R_Y, param::BROW_L_ANGLE, param::BROW_R_ANGLE];

/// Own: a starting set an LLM can pick from; tune by eye.
pub const EXPRESSIONS: [ExpressionSpec; 7] = [
    (
        "smile",
        "a warm smile, the eyes curving with it",
        &[
            (param::MOUTH_FORM, 1.0, Mix::Overwrite),
            (EYE_L_SMILE, 1.0, Mix::Overwrite),
            (EYE_R_SMILE, 1.0, Mix::Overwrite),
            (param::EYE_L_OPEN, 0.8, Mix::Multiply),
            (param::EYE_R_OPEN, 0.8, Mix::Multiply),
            (param::CHEEK, 0.4, Mix::Add),
            (param::BROW_L_Y, 0.2, Mix::Add),
            (param::BROW_R_Y, 0.2, Mix::Add),
        ],
        &[],
    ),
    (
        "laugh",
        "laughing: eyes shut in happy arcs, mouth open",
        &[
            (param::MOUTH_FORM, 1.0, Mix::Overwrite),
            (param::MOUTH_OPEN, 0.6, Mix::Overwrite),
            (EYE_L_SMILE, 1.0, Mix::Overwrite),
            (EYE_R_SMILE, 1.0, Mix::Overwrite),
            (param::EYE_L_OPEN, 0.0, Mix::Overwrite),
            (param::EYE_R_OPEN, 0.0, Mix::Overwrite),
            (param::CHEEK, 0.6, Mix::Add),
            (param::BROW_L_Y, 0.3, Mix::Add),
            (param::BROW_R_Y, 0.3, Mix::Add),
        ],
        &[EYE_L_SMILE, EYE_R_SMILE],
    ),
    (
        "sad",
        "downcast: a frown with the brows' outer ends dropped",
        &[
            (param::MOUTH_FORM, -0.7, Mix::Overwrite),
            (param::BROW_L_ANGLE, -0.6, Mix::Overwrite),
            (param::BROW_R_ANGLE, -0.6, Mix::Overwrite),
            (param::BROW_L_Y, -0.2, Mix::Add),
            (param::BROW_R_Y, -0.2, Mix::Add),
            (param::EYE_L_OPEN, 0.85, Mix::Multiply),
            (param::EYE_R_OPEN, 0.85, Mix::Multiply),
        ],
        BROWS,
    ),
    (
        "angry",
        "angry: brows lowered and slanted, a frown",
        &[
            (param::BROW_L_ANGLE, 0.8, Mix::Overwrite),
            (param::BROW_R_ANGLE, 0.8, Mix::Overwrite),
            (param::BROW_L_Y, -0.4, Mix::Add),
            (param::BROW_R_Y, -0.4, Mix::Add),
            (param::MOUTH_FORM, -0.5, Mix::Overwrite),
        ],
        BROWS,
    ),
    (
        "surprised",
        "surprised: brows raised high, mouth a little open",
        &[
            (param::BROW_L_Y, 1.0, Mix::Overwrite),
            (param::BROW_R_Y, 1.0, Mix::Overwrite),
            (param::MOUTH_OPEN, 0.4, Mix::Overwrite),
        ],
        &[],
    ),
    (
        "shy",
        "shy: blushing, a small smile, eyes looking down",
        &[
            (param::CHEEK, 1.0, Mix::Overwrite),
            (param::MOUTH_FORM, 0.3, Mix::Overwrite),
            (param::EYE_BALL_Y, -0.3, Mix::Add),
        ],
        &[param::CHEEK],
    ),
    (
        "eyes_closed",
        "both eyes closed, calm",
        &[(param::EYE_L_OPEN, 0.0, Mix::Overwrite), (param::EYE_R_OPEN, 0.0, Mix::Overwrite)],
        &[],
    ),
];

// --- 3.9 checks and warnings ------------------------------------------------

/// A triangle whose signed area falls below this share of its rest area is
/// reported (at or below 0 it has flipped).
pub const FOLD_COLLAPSE: f32 = 0.1;
/// Triangles with a rest area below this many square pixels have no ratio.
pub const FOLD_MIN_AREA: f32 = 0.01;

/// Own: a nose box wider or taller than this, hh, is suspicious (a nose mark
/// is a few pixels; the silver set's split left a 47 px disc).
pub const NOSE_MAX: f32 = 0.12;
/// Own: a separate island of at least this share of a layer's opaque pixels
/// whose mean luma differs from the main island's by at least `ISLAND_LUMA`
/// is reported (the sample's grey headwear blob in `hair_front`).
pub const ISLAND_SHARE: f32 = 0.01;
pub const ISLAND_LUMA: f32 = 100.0;
/// Own: eyes whose centres differ by more than this, hh, are not level.
pub const EYE_LEVEL: f32 = 0.15;
/// Own: a mouth wider than this share of the face is suspicious.
pub const MOUTH_MAX_WIDTH: f32 = 0.5;
/// Own: an iris wider than this share of its eye white is suspicious.
pub const IRIS_MAX_WIDTH: f32 = 1.1;
/// Own: glasses sit at the eyes, their landmark box's centre within this
/// far of the eye row, hh (the sample's lower rims and bridge: 0.18 below).
/// Farther, pushed up onto the forehead or the hair, they would not ride at
/// the nose's bridge as the rig has them. The face's box does not tell: a
/// decomposition paints the face up to the hairline under the bangs (the
/// sample's reaches 1.2 hh above the eye row).
pub const EYEWEAR_ROW: f32 = 0.35;
/// Own: more than this share of the glasses' opaque pixels under the bangs'
/// (which the rig draws over the glasses) is suspicious: the picture may
/// show them over the bangs, and the model would hide them (the sample:
/// 31 %, where strands cross the frames and over the ear).
pub const EYEWEAR_COVERED: f32 = 0.5;
