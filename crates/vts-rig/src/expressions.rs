//! The default expressions (`docs/design/rig.md` 3.8), limited to what the
//! model declares: a parameter it lacks is dropped, and an expression left
//! with none, or without any of the parameters its look rests on, is
//! dropped (as Iki's `needs` filter in `animations.ts` does).

use std::collections::BTreeSet;

use vts_model::{Blend, DEFAULT_FADE_SECONDS, Expression, ExpressionParam};

use crate::profile::{EXPRESSIONS, Mix};

/// One `(parameter, value, blend)` of a default expression.
type Entry = (&'static str, f32, Mix);

pub(crate) fn expressions(declared: &BTreeSet<&str>, dropped: &mut Vec<String>) -> Vec<Expression> {
    let mut out = Vec::new();
    for (id, description, params, needs) in EXPRESSIONS {
        if !needs.is_empty() && !needs.iter().any(|p| declared.contains(p)) {
            // "angry" without brows would be a plain frown, "shy" without a
            // blush a small smile: an LLM choosing by description would be
            // misled.
            dropped.push(format!("expression {id}: its look rests on {}, none declared", needs.join(", ")));
            continue;
        }
        let (kept, lost): (Vec<&Entry>, Vec<&Entry>) = params.iter().partition(|(p, ..)| declared.contains(p));
        if kept.is_empty() {
            dropped.push(format!("expression {id}: none of its parameters exist"));
            continue;
        }
        if !lost.is_empty() {
            let names: Vec<&str> = lost.iter().map(|(p, ..)| *p).collect();
            dropped.push(format!("expression {id}: without {} (not declared)", names.join(", ")));
        }
        out.push(Expression {
            id: id.to_owned(),
            description: description.to_owned(),
            fade_in: DEFAULT_FADE_SECONDS,
            fade_out: DEFAULT_FADE_SECONDS,
            params: kept
                .iter()
                .map(|&&(param, value, mix)| ExpressionParam {
                    param: param.to_owned(),
                    value,
                    blend: match mix {
                        Mix::Add => Blend::Add,
                        Mix::Multiply => Blend::Multiply,
                        Mix::Overwrite => Blend::Overwrite,
                    },
                })
                .collect(),
        });
    }
    out
}
