//! Warnings about odd layers (`docs/design/rig.md` 3.9): the rig is still
//! built, but the user's "check motion" step should look at these. Cleaning
//! layer pixels is not the rigger's job.

use vts_layers::{Role, Side};

use crate::geom::Bounds;
use crate::measure::{Layers, Measure, si};
use crate::profile::{
    CROP_ALPHA, EYE_LEVEL, EYEWEAR_COVERED, EYEWEAR_ROW, IRIS_MAX_WIDTH, ISLAND_LUMA, ISLAND_SHARE, MOUTH_MAX_WIDTH,
    NOSE_MAX, OPAQUE_ALPHA,
};
use crate::raster::{islands, luma};

/// Layers checked for stray islands: the big ones a decomposition can leave
/// unrelated paint in.
const ISLAND_ROLES: [Role; 4] = [Role::HairFront, Role::HairBack, Role::Body, Role::Face];

fn span(b: Bounds) -> String {
    format!("x {:.0}..{:.0}, y {:.0}..{:.0}", b.x0, b.x1, b.y0, b.y1)
}

pub(crate) fn warnings(layers: &Layers<'_>, m: &Measure) -> Vec<String> {
    let mut out = Vec::new();
    for (role, layer) in layers.iter() {
        if layer.faint {
            out.push(format!(
                "{role}: no pixel reaches alpha {OPAQUE_ALPHA}; its landmarks use the faint (alpha >= {CROP_ALPHA}) box"
            ));
        }
    }
    if let Some(nose) = m.nose {
        let size = nose.w().max(nose.h());
        if size > NOSE_MAX * m.hh {
            out.push(format!(
                "nose: its box is {:.0} x {:.0} px, {:.2} hh (a nose mark is usually under {NOSE_MAX} hh); \
                 the layer split may have left a patch of skin in it, which will slide over the face on a turn",
                nose.w(),
                nose.h(),
                size / m.hh
            ));
        }
    }
    let level = (m.eye[0].cy() - m.eye[1].cy()).abs();
    if level > EYE_LEVEL * m.hh {
        out.push(format!(
            "eyes: their centres differ by {level:.0} px in height ({:.2} hh); a tilted head turns about a tilted axis",
            level / m.hh
        ));
    }
    if m.mouth.w() > MOUTH_MAX_WIDTH * m.face_w {
        out.push(format!(
            "mouth: {:.0} px wide, {:.0} % of the face; the opened mouth will be large",
            m.mouth.w(),
            100.0 * m.mouth.w() / m.face_w
        ));
    }
    for side in Side::BOTH {
        let i = si(side);
        if layers.has(Role::Iris(side)) && m.iris_w[i] > IRIS_MAX_WIDTH * m.eye[i].w() {
            out.push(format!(
                "{}: {:.0} px wide, wider than its eye white ({:.0} px); the gaze will be clipped away",
                Role::Iris(side),
                m.iris_w[i],
                m.eye[i].w()
            ));
        }
        if let Some(brow) = layers.get(Role::Brow(side))
            && brow.lbox.cy() > m.eye[i].cy()
        {
            out.push(format!("{}: sits below its eye", Role::Brow(side)));
        }
    }
    if let Some(glasses) = layers.get(Role::Eyewear) {
        // Pushed up onto the forehead or the hair, glasses would not ride
        // at the nose's bridge as the rig has them; the face's box does not
        // tell, since it reaches up to the hairline under the bangs.
        let off = glasses.lbox.cy() - m.eye_y;
        if off.abs() > EYEWEAR_ROW * m.hh {
            out.push(format!(
                "eyewear: its centre lies {:.2} hh {} the eye row (glasses sit within {EYEWEAR_ROW} hh of it); \
                 off the eyes, pushed up onto the forehead or the hair, they will not ride at the nose's bridge \
                 as the rig has them",
                off.abs() / m.hh,
                if off < 0.0 { "above" } else { "below" }
            ));
        }
        if let Some(bangs) = layers.get(Role::HairFront) {
            let (mut opaque, mut covered) = (0u32, 0u32);
            let b = glasses.lbox;
            for y in (b.y0 as u32)..(b.y1 as u32).min(glasses.img.height()) {
                for x in (b.x0 as u32)..(b.x1 as u32).min(glasses.img.width()) {
                    if glasses.img.get_pixel(x, y)[3] >= OPAQUE_ALPHA {
                        opaque += 1;
                        covered += u32::from(bangs.img.get_pixel(x, y)[3] >= OPAQUE_ALPHA);
                    }
                }
            }
            let share = covered as f32 / opaque.max(1) as f32;
            if share > EYEWEAR_COVERED {
                out.push(format!(
                    "eyewear: {:.0} % of its opaque pixels lie under hair_front, which the rig draws over the \
                     glasses: if the picture shows them over the bangs (pushed up onto the hair), the model \
                     will hide them",
                    100.0 * share
                ));
            }
        }
    }
    let face = layers.get(Role::Face).map(|l| l.crop);
    for (role, layer) in layers.iter() {
        // Glasses too: centred off the face they would not ride at the
        // nose's bridge as the rig has them.
        let centred =
            matches!(role, Role::Eye(_) | Role::Iris(_) | Role::Mouth | Role::Nose | Role::Brow(_) | Role::Eyewear);
        if let Some(face) = face
            && centred
            && !face.contains([layer.lbox.cx(), layer.lbox.cy()], 0.0)
        {
            out.push(format!("{role}: its centre lies outside the face ({})", span(face)));
        }
    }
    for role in ISLAND_ROLES {
        let Some(layer) = layers.get(role) else { continue };
        let found = islands(layer.img, OPAQUE_ALPHA, layer.crop);
        let total: u32 = found.iter().map(|i| i.pixels).sum();
        let Some(main) = found.first() else { continue };
        for island in &found[1..] {
            let share = island.pixels as f32 / total as f32;
            let (l, lm) = (luma(island.mean), luma(main.mean));
            if share >= ISLAND_SHARE && (l - lm).abs() >= ISLAND_LUMA {
                out.push(format!(
                    "{role}: a separate island at {} ({:.0} % of the layer) differs in colour from the rest \
                     (mean luma {l:.0} against {lm:.0}): likely a decomposition artefact, such as hallucinated headwear",
                    span(island.bounds),
                    100.0 * share
                ));
            }
        }
    }
    if m.hh < 0.2 * m.face.h() {
        out.push(format!(
            "face: the chin is only {:.0} px below the eye row ({:.0} % of the face's height)",
            m.hh,
            100.0 * m.hh / m.face.h()
        ));
    }
    out
}
