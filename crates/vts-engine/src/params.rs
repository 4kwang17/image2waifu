use std::collections::HashMap;
use std::sync::Arc;

use vts_model::Parameter;

/// One parameter's declaration, as the engine reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct ParamInfo {
    pub id: String,
    pub min: f32,
    pub max: f32,
    pub default: f32,
}

#[derive(Debug)]
struct Table {
    infos: Vec<ParamInfo>,
    index: HashMap<String, usize>,
}

/// The live value of every parameter of a model, each kept inside its range.
///
/// This is the one surface hosts drive (sliders, lip-sync, a face tracker)
/// and the engine reads. Values are addressed by index (fast, what the engine
/// uses) or by id. Cloning is cheap: the declarations are shared.
#[derive(Debug, Clone)]
pub struct ParamStore {
    table: Arc<Table>,
    values: Vec<f32>,
}

impl ParamStore {
    /// A store for `params`, every value at its default.
    pub fn new(params: &[Parameter]) -> Self {
        let infos: Vec<ParamInfo> = params
            .iter()
            .map(|p| ParamInfo { id: p.id.clone(), min: p.min, max: p.max, default: within(p.default, p.min, p.max) })
            .collect();
        let mut index = HashMap::with_capacity(infos.len());
        for (i, info) in infos.iter().enumerate() {
            index.entry(info.id.clone()).or_insert(i);
        }
        let values = infos.iter().map(|p| p.default).collect();
        Self { table: Arc::new(Table { infos, index }), values }
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The index of parameter `id`.
    pub fn index(&self, id: &str) -> Option<usize> {
        self.table.index.get(id).copied()
    }

    /// Declarations, by index.
    pub fn infos(&self) -> &[ParamInfo] {
        &self.table.infos
    }

    pub fn info(&self, index: usize) -> &ParamInfo {
        &self.table.infos[index]
    }

    /// Current values, by index.
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    pub fn get(&self, index: usize) -> f32 {
        self.values[index]
    }

    pub fn get_id(&self, id: &str) -> Option<f32> {
        self.index(id).map(|i| self.values[i])
    }

    /// Sets a value, clamped to its range. A non-finite value is ignored, so
    /// one bad frame from a live signal holds the last good pose.
    pub fn set(&mut self, index: usize, value: f32) {
        if value.is_finite() {
            let info = &self.table.infos[index];
            self.values[index] = within(value, info.min, info.max);
        }
    }

    /// Sets a value by id; returns false when the model has no such parameter.
    pub fn set_id(&mut self, id: &str, value: f32) -> bool {
        match self.index(id) {
            Some(i) => {
                self.set(i, value);
                true
            }
            None => false,
        }
    }

    /// Every value back to its default.
    pub fn reset(&mut self) {
        for (v, info) in self.values.iter_mut().zip(&self.table.infos) {
            *v = info.default;
        }
    }

    /// Copies every value from `other`, a store of the same model.
    pub fn copy_from(&mut self, other: &ParamStore) {
        debug_assert!(Arc::ptr_eq(&self.table, &other.table) || self.len() == other.len());
        self.values.copy_from_slice(&other.values);
    }

    /// The value as `-1..=1` around its default: the wider side of the range
    /// (default to max, or min to default) is one unit, so ±1 lands at the
    /// farther end.
    pub fn signed(&self, index: usize) -> f32 {
        let info = &self.table.infos[index];
        let unit = (info.max - info.default).max(info.default - info.min);
        if unit <= 0.0 { 0.0 } else { ((self.values[index] - info.default) / unit).clamp(-1.0, 1.0) }
    }
}

/// `value` limited to `min..=max`. Unlike `f32::clamp` it never panics, so
/// a store built from unvalidated declarations stays usable.
fn within(value: f32, min: f32, max: f32) -> f32 {
    value.max(min).min(max)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> ParamStore {
        let p = |id: &str, min, max, default| Parameter { id: id.to_owned(), name: String::new(), min, max, default };
        ParamStore::new(&[p("a", -30.0, 30.0, 0.0), p("open", 0.0, 1.0, 1.0), p("b", 0.0, 10.0, 2.0)])
    }

    #[test]
    fn starts_at_defaults_and_clamps_writes() {
        let mut s = store();
        assert_eq!(s.values(), &[0.0, 1.0, 2.0]);
        s.set(0, 99.0);
        assert_eq!(s.get(0), 30.0);
        assert!(s.set_id("open", -4.0));
        assert_eq!(s.get_id("open"), Some(0.0));
        assert!(!s.set_id("nope", 1.0));
        s.reset();
        assert_eq!(s.values(), &[0.0, 1.0, 2.0]);
    }

    #[test]
    fn ignores_non_finite_writes() {
        let mut s = store();
        s.set(0, 12.0);
        s.set(0, f32::NAN);
        s.set(0, f32::INFINITY);
        assert_eq!(s.get(0), 12.0);
    }

    #[test]
    fn signed_uses_the_wider_side_as_the_unit() {
        let mut s = store();
        s.set(2, 10.0);
        assert_eq!(s.signed(2), 1.0);
        s.set(2, 0.0);
        assert_eq!(s.signed(2), -0.25);
        s.set(0, -15.0);
        assert_eq!(s.signed(0), -0.5);
        s.set(1, 0.0);
        assert_eq!(s.signed(1), -1.0);
    }

    #[test]
    fn tolerates_unvalidated_declarations() {
        let p = Parameter { id: "x".to_owned(), name: String::new(), min: 1.0, max: -1.0, default: f32::NAN };
        let mut s = ParamStore::new(&[p]);
        s.set(0, 5.0);
        assert!(s.get(0).is_finite());
    }

    #[test]
    fn clones_share_declarations_but_not_values() {
        let mut a = store();
        let mut b = a.clone();
        b.set(0, 5.0);
        assert_eq!(a.get(0), 0.0);
        a.copy_from(&b);
        assert_eq!(a.get(0), 5.0);
        assert_eq!(a.index("b"), Some(2));
    }
}
