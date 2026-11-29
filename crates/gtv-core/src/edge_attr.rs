//! Fixed-width attribute sidecars for graph edges.
//!
//! The CSR hot arrays carry only identity and time. Amount, currency code,
//! channel and similar values belong in a sidecar indexed by
//! [`Neighbor::edge_idx`], so a predicate can be pushed into traversal without
//! widening the hot row or embedding domain semantics in the index.
//!
//! # Two numeric surfaces, on purpose
//!
//! [`EdgeAttrs`] stores `f64`. That is the right representation for a quantity
//! that is only ever *ranked* or *bounded* — "is this transfer small?" — and it
//! is the only float representation already admissible as a mapped [`Col`].
//!
//! [`EdgeAttrsI64`] stores `i64`. Money that a regulatory threshold is compared
//! against belongs here, because a reporting rule is an *equality or crossing*
//! question, not a ranking one: `0.1 + 0.2` is not `0.3` in binary floating
//! point, and a bank that posts `499999.99` must not land on a different side
//! of the line depending on how the value was accumulated. Enumeration-like
//! attributes (currency, channel) are encoded by the caller as stable numeric
//! codes in either surface; the names and decoding tables are a domain concern
//! and stay outside core.

use std::sync::Arc;

use crate::column::Col;
use crate::csr::Neighbor;
use crate::error::{GtvError, Result};
use crate::traversal::EdgePredicate;

/// One named numeric attribute column.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttrCol {
    pub name: String,
}

impl From<&str> for AttrCol {
    fn from(name: &str) -> Self {
        Self {
            name: name.to_owned(),
        }
    }
}

/// Names and stable ids of the attribute columns in one sidecar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EdgeAttrSchema {
    pub cols: Vec<AttrCol>,
}

impl EdgeAttrSchema {
    /// Build a schema, rejecting duplicates and more than `u16::MAX` columns.
    pub fn new(names: impl IntoIterator<Item = impl Into<String>>) -> Result<Self> {
        let cols: Vec<AttrCol> = names
            .into_iter()
            .map(|name| AttrCol { name: name.into() })
            .collect();
        if cols.len() > u16::MAX as usize {
            return Err(GtvError::InvalidArgument(format!(
                "edge attribute schema has {} columns, limit is {}",
                cols.len(),
                u16::MAX
            )));
        }
        for (i, col) in cols.iter().enumerate() {
            if cols[..i].iter().any(|other| other.name == col.name) {
                return Err(GtvError::InvalidArgument(format!(
                    "duplicate edge attribute column {:?}",
                    col.name
                )));
            }
        }
        Ok(Self { cols })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.cols.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cols.is_empty()
    }

    /// Column id by name.
    pub fn column(&self, name: &str) -> Option<u16> {
        self.cols
            .iter()
            .position(|c| c.name == name)
            .map(|i| i as u16)
    }

    #[inline]
    pub fn name(&self, col: u16) -> Option<&str> {
        self.cols.get(col as usize).map(|c| c.name.as_str())
    }
}

/// Numeric edge attributes, indexed by the CSR's global edge slot.
///
/// All columns must have the same length. `validity[c][e] == 0` means the value
/// for column `c` on edge `e` is null; NaN is a value, not a null, but predicates
/// reject non-finite values explicitly.
#[derive(Debug, Clone)]
pub struct EdgeAttrs {
    schema: EdgeAttrSchema,
    cols: Vec<Col<f64>>,
    validity: Vec<Vec<u8>>,
}

impl EdgeAttrs {
    /// Build a sidecar where every value is valid.
    pub fn new(schema: EdgeAttrSchema, cols: Vec<Col<f64>>) -> Result<Self> {
        if cols.len() != schema.len() {
            return Err(GtvError::Schema(format!(
                "edge attribute schema has {} columns but {} were supplied",
                schema.len(),
                cols.len()
            )));
        }
        let first = cols.first().map(Col::len);
        if let Some(expected) = first {
            for (i, col) in cols.iter().enumerate() {
                if col.len() != expected {
                    return Err(GtvError::Schema(format!(
                        "edge attribute column {} has {} rows, expected {}",
                        i,
                        col.len(),
                        expected
                    )));
                }
            }
        }
        let validity = cols.iter().map(|c| vec![1u8; c.len()]).collect::<Vec<_>>();
        Ok(Self {
            schema,
            cols,
            validity,
        })
    }

    /// Build a sidecar with explicit null bitmaps (`1` = valid).
    pub fn with_validity(
        schema: EdgeAttrSchema,
        cols: Vec<Col<f64>>,
        validity: Vec<Vec<u8>>,
    ) -> Result<Self> {
        let mut attrs = Self::new(schema, cols)?;
        if validity.len() != attrs.cols.len() {
            return Err(GtvError::Schema(format!(
                "edge attribute schema has {} columns but {} validity bitmaps were supplied",
                attrs.cols.len(),
                validity.len()
            )));
        }
        for (i, (bits, col)) in validity.iter().zip(attrs.cols.iter()).enumerate() {
            if bits.len() != col.len() {
                return Err(GtvError::Schema(format!(
                    "edge attribute validity bitmap {} has {} rows, expected {}",
                    i,
                    bits.len(),
                    col.len()
                )));
            }
        }
        attrs.validity = validity;
        Ok(attrs)
    }

    /// Convenience constructor for in-memory columns.
    pub fn from_vecs(names: &[&str], cols: Vec<Vec<f64>>) -> Result<Self> {
        let schema = EdgeAttrSchema::new(names.iter().copied())?;
        Self::new(schema, cols.into_iter().map(Col::Owned).collect::<Vec<_>>())
    }

    #[inline]
    pub fn schema(&self) -> &EdgeAttrSchema {
        &self.schema
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.cols.first().map_or(0, Col::len)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Value of `col` for the global edge slot `edge_idx`.
    ///
    /// Out-of-range slots, unknown columns and null values all return `None`;
    /// a caller that needs to distinguish them should check the slot against
    /// [`Self::len`] first.
    #[inline]
    pub fn get(&self, col: u16, edge_idx: u32) -> Option<f64> {
        let row = edge_idx as usize;
        let value = *self.cols.get(col as usize)?.get(row)?;
        if self.validity.get(col as usize)?.get(row) == Some(&0) {
            return None;
        }
        Some(value)
    }
}

/// Integer edge attributes, indexed by the CSR's global edge slot.
///
/// The `i64` counterpart of [`EdgeAttrs`], with the same null semantics and the
/// same slot keying. Built for values a threshold is compared against: exact
/// integers, no rounding, no float boundary.
#[derive(Debug, Clone)]
pub struct EdgeAttrsI64 {
    schema: EdgeAttrSchema,
    cols: Vec<Col<i64>>,
    validity: Vec<Vec<u8>>,
}

impl EdgeAttrsI64 {
    /// Build a sidecar where every value is valid.
    pub fn new(schema: EdgeAttrSchema, cols: Vec<Col<i64>>) -> Result<Self> {
        if cols.len() != schema.len() {
            return Err(GtvError::Schema(format!(
                "edge attribute schema has {} columns but {} were supplied",
                schema.len(),
                cols.len()
            )));
        }
        if let Some(expected) = cols.first().map(Col::len) {
            for (i, col) in cols.iter().enumerate() {
                if col.len() != expected {
                    return Err(GtvError::Schema(format!(
                        "edge attribute column {} has {} rows, expected {}",
                        i,
                        col.len(),
                        expected
                    )));
                }
            }
        }
        let validity = cols.iter().map(|c| vec![1u8; c.len()]).collect::<Vec<_>>();
        Ok(Self {
            schema,
            cols,
            validity,
        })
    }

    /// Convenience constructor for in-memory columns.
    pub fn from_vecs(names: &[&str], cols: Vec<Vec<i64>>) -> Result<Self> {
        let schema = EdgeAttrSchema::new(names.iter().copied())?;
        Self::new(schema, cols.into_iter().map(Col::Owned).collect::<Vec<_>>())
    }

    #[inline]
    pub fn schema(&self) -> &EdgeAttrSchema {
        &self.schema
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.cols.first().map_or(0, Col::len)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Value of `col` for the global edge slot `edge_idx`.
    ///
    /// Out-of-range slots, unknown columns and null values all return `None`,
    /// exactly as in [`EdgeAttrs::get`].
    #[inline]
    pub fn get(&self, col: u16, edge_idx: u32) -> Option<i64> {
        let row = edge_idx as usize;
        let value = *self.cols.get(col as usize)?.get(row)?;
        if self.validity.get(col as usize)?.get(row) == Some(&0) {
            return None;
        }
        Some(value)
    }
}

/// Numeric comparison used by [`AttrPred`] and [`IntAttrPred`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RangeOp {
    Eq,
    Gt,
    Gte,
    Lt,
    Lte,
    /// Inclusive lower and upper bounds.
    Between,
}

impl RangeOp {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::Gt => "gt",
            Self::Gte => "gte",
            Self::Lt => "lt",
            Self::Lte => "lte",
            Self::Between => "between",
        }
    }
}

/// Push a fixed-width attribute test into edge expansion.
///
/// A predicate that cannot see an edge slot must not guess: it returns `false`
/// and [`EdgePredicate::needs_edge_identity`] forces the traversal to use a
/// direction that can supply one.
#[derive(Debug, Clone)]
pub struct AttrPred {
    attrs: Arc<EdgeAttrs>,
    col: u16,
    op: RangeOp,
    lo: f64,
    hi: f64,
}

impl AttrPred {
    pub fn new(attrs: Arc<EdgeAttrs>, col: u16, op: RangeOp, lo: f64, hi: f64) -> Result<Self> {
        if col as usize >= attrs.schema().len() {
            return Err(GtvError::InvalidArgument(format!(
                "edge attribute column {col} is out of range (schema has {} columns)",
                attrs.schema().len()
            )));
        }
        if op == RangeOp::Between && lo > hi {
            return Err(GtvError::InvalidArgument(format!(
                "between predicate has lower bound {lo} above upper bound {hi}"
            )));
        }
        Ok(Self {
            attrs,
            col,
            op,
            lo,
            hi,
        })
    }

    pub fn eq(attrs: Arc<EdgeAttrs>, col: u16, value: f64) -> Result<Self> {
        Self::new(attrs, col, RangeOp::Eq, value, value)
    }
    pub fn gt(attrs: Arc<EdgeAttrs>, col: u16, value: f64) -> Result<Self> {
        Self::new(attrs, col, RangeOp::Gt, value, value)
    }
    pub fn gte(attrs: Arc<EdgeAttrs>, col: u16, value: f64) -> Result<Self> {
        Self::new(attrs, col, RangeOp::Gte, value, value)
    }
    pub fn lt(attrs: Arc<EdgeAttrs>, col: u16, value: f64) -> Result<Self> {
        Self::new(attrs, col, RangeOp::Lt, value, value)
    }
    pub fn lte(attrs: Arc<EdgeAttrs>, col: u16, value: f64) -> Result<Self> {
        Self::new(attrs, col, RangeOp::Lte, value, value)
    }
    pub fn between(attrs: Arc<EdgeAttrs>, col: u16, lo: f64, hi: f64) -> Result<Self> {
        Self::new(attrs, col, RangeOp::Between, lo, hi)
    }

    #[inline]
    pub fn attrs(&self) -> &EdgeAttrs {
        &self.attrs
    }

    #[inline]
    pub fn col(&self) -> u16 {
        self.col
    }

    #[inline]
    pub fn op(&self) -> RangeOp {
        self.op
    }

    #[inline]
    fn compare(&self, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        match self.op {
            RangeOp::Eq => value == self.lo,
            RangeOp::Gt => value > self.lo,
            RangeOp::Gte => value >= self.lo,
            RangeOp::Lt => value < self.lo,
            RangeOp::Lte => value <= self.lo,
            RangeOp::Between => value >= self.lo && value <= self.hi,
        }
    }
}

impl EdgePredicate for AttrPred {
    #[inline]
    fn keep(&self, edge: &Neighbor) -> bool {
        let Some(slot) = edge.edge_idx() else {
            return false;
        };
        self.attrs
            .get(self.col, slot)
            .is_some_and(|value| self.compare(value))
    }

    #[inline]
    fn needs_edge_identity(&self) -> bool {
        true
    }
}

/// Integer counterpart of [`AttrPred`], for thresholds that must be exact.
///
/// The operators mean the same thing; the difference is that every comparison
/// is arithmetic on `i64` instead of `f64`. In particular `Eq` is a real
/// equality here — this type never has to reason about whether `0.1 + 0.2`
/// equals `0.3` — which is what makes it usable for a reporting threshold
/// stated as a fixed amount.
#[derive(Debug, Clone)]
pub struct IntAttrPred {
    attrs: Arc<EdgeAttrsI64>,
    col: u16,
    op: RangeOp,
    lo: i64,
    hi: i64,
    /// `RangeOp::Between` only: whether a value exactly at `hi` matches.
    hi_inclusive: bool,
}

impl IntAttrPred {
    pub fn new(attrs: Arc<EdgeAttrsI64>, col: u16, op: RangeOp, lo: i64, hi: i64) -> Result<Self> {
        if col as usize >= attrs.schema().len() {
            return Err(GtvError::InvalidArgument(format!(
                "edge attribute column {col} is out of range (schema has {} columns)",
                attrs.schema().len()
            )));
        }
        if op == RangeOp::Between && lo > hi {
            return Err(GtvError::InvalidArgument(format!(
                "between predicate has lower bound {lo} above upper bound {hi}"
            )));
        }
        Ok(Self {
            attrs,
            col,
            op,
            lo,
            hi,
            hi_inclusive: true,
        })
    }

    pub fn eq(attrs: Arc<EdgeAttrsI64>, col: u16, value: i64) -> Result<Self> {
        Self::new(attrs, col, RangeOp::Eq, value, value)
    }
    pub fn gt(attrs: Arc<EdgeAttrsI64>, col: u16, value: i64) -> Result<Self> {
        Self::new(attrs, col, RangeOp::Gt, value, value)
    }
    pub fn gte(attrs: Arc<EdgeAttrsI64>, col: u16, value: i64) -> Result<Self> {
        Self::new(attrs, col, RangeOp::Gte, value, value)
    }
    pub fn lt(attrs: Arc<EdgeAttrsI64>, col: u16, value: i64) -> Result<Self> {
        Self::new(attrs, col, RangeOp::Lt, value, value)
    }
    pub fn lte(attrs: Arc<EdgeAttrsI64>, col: u16, value: i64) -> Result<Self> {
        Self::new(attrs, col, RangeOp::Lte, value, value)
    }

    /// `lo <= value < hi`, the half-open band a reporting threshold wants.
    ///
    /// Half-open because the upper bound is usually the reporting line itself:
    /// a value exactly at it is reportable, so it does not belong to the band
    /// below. `RangeOp::Between` stays inclusive-inclusive for callers that
    /// already rely on it.
    pub fn range(attrs: Arc<EdgeAttrsI64>, col: u16, lo: i64, hi: i64) -> Result<Self> {
        if lo >= hi {
            return Err(GtvError::InvalidArgument(format!(
                "attribute band [{lo}, {hi}) is empty"
            )));
        }
        Ok(Self {
            attrs,
            col,
            op: RangeOp::Between,
            lo,
            hi,
            hi_inclusive: false,
        })
    }

    #[inline]
    pub fn col(&self) -> u16 {
        self.col
    }

    #[inline]
    fn compare(&self, value: i64) -> bool {
        match self.op {
            RangeOp::Eq => value == self.lo,
            RangeOp::Gt => value > self.lo,
            RangeOp::Gte => value >= self.lo,
            RangeOp::Lt => value < self.lo,
            RangeOp::Lte => value <= self.lo,
            RangeOp::Between if self.hi_inclusive => value >= self.lo && value <= self.hi,
            RangeOp::Between => value >= self.lo && value < self.hi,
        }
    }
}

impl EdgePredicate for IntAttrPred {
    #[inline]
    fn keep(&self, edge: &Neighbor) -> bool {
        let Some(slot) = edge.edge_idx() else {
            // A predicate that cannot see the value must not assume it is in
            // band: silence would look like compliance.
            return false;
        };
        self.attrs
            .get(self.col, slot)
            .is_some_and(|value| self.compare(value))
    }

    #[inline]
    fn needs_edge_identity(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn neighbor(slot: u32) -> Neighbor {
        Neighbor {
            dst: 1,
            edge_type: 0,
            valid_from: 10,
            valid_to: 20,
            edge_idx: slot,
        }
    }

    #[test]
    fn schema_rejects_duplicates_and_out_of_range_ids() {
        let schema = EdgeAttrSchema::new(["amount", "channel"]).unwrap();
        assert_eq!(schema.column("channel"), Some(1));
        assert_eq!(schema.name(0), Some("amount"));
        assert_eq!(schema.column("missing"), None);
        assert!(EdgeAttrSchema::new(["a", "a"]).is_err());
    }

    #[test]
    fn get_is_keyed_by_the_global_edge_slot() {
        let attrs =
            EdgeAttrs::from_vecs(&["amount", "code"], vec![vec![10.0, 20.0], vec![1.0, 2.0]])
                .unwrap();
        assert_eq!(attrs.len(), 2);
        assert_eq!(attrs.get(0, 0), Some(10.0));
        assert_eq!(attrs.get(0, 1), Some(20.0));
        assert_eq!(attrs.get(1, 1), Some(2.0));
        assert_eq!(attrs.get(0, 2), None);
        assert_eq!(attrs.get(2, 0), None);
    }

    #[test]
    fn attribute_predicate_needs_edge_identity() {
        let attrs = Arc::new(EdgeAttrs::from_vecs(&["amount"], vec![vec![5.0, 50.0]]).unwrap());
        let pred = AttrPred::gt(attrs.clone(), 0, 10.0).unwrap();
        assert!(pred.needs_edge_identity());
        assert!(!pred.keep(&neighbor(0)));
        assert!(pred.keep(&neighbor(1)));
        assert!(!pred.keep(&neighbor(u32::MAX)));
    }

    #[test]
    fn between_is_inclusive_and_null_or_nan_never_matches() {
        let attrs = Arc::new(
            EdgeAttrs::with_validity(
                EdgeAttrSchema::new(["amount"]).unwrap(),
                vec![Col::Owned(vec![10.0, 20.0, f64::NAN])],
                vec![vec![1, 0, 1]],
            )
            .unwrap(),
        );
        let pred = AttrPred::between(attrs, 0, 10.0, 20.0).unwrap();
        assert!(pred.keep(&neighbor(0)));
        assert!(!pred.keep(&neighbor(1)));
        assert!(!pred.keep(&neighbor(2)));
        assert!(AttrPred::between(
            Arc::new(EdgeAttrs::from_vecs(&["v"], vec![vec![]]).unwrap()),
            0,
            2.0,
            1.0
        )
        .is_err());
    }

    #[test]
    fn an_integer_band_is_half_open_so_the_threshold_itself_is_excluded() {
        // 49_999_999 and 50_000_000 minor units are one cent apart; that is the
        // boundary a reporting threshold cares about, and exactness is the
        // whole point of the integer surface.
        let attrs = Arc::new(
            EdgeAttrsI64::from_vecs(&["amount_minor"], vec![vec![49_999_999, 50_000_000]]).unwrap(),
        );
        let band = IntAttrPred::range(attrs.clone(), 0, 0, 50_000_000).unwrap();
        assert!(
            band.keep(&neighbor(0)),
            "one cent below the line is in band"
        );
        assert!(!band.keep(&neighbor(1)), "the line itself is not in band");
        // Inclusive `between` keeps its old meaning.
        let incl = IntAttrPred::new(attrs.clone(), 0, RangeOp::Between, 0, 50_000_000).unwrap();
        assert!(incl.keep(&neighbor(1)));
        assert!(IntAttrPred::range(
            Arc::new(EdgeAttrsI64::from_vecs(&["a"], vec![vec![]]).unwrap()),
            0,
            5,
            5
        )
        .is_err());
    }

    #[test]
    fn an_integer_predicate_never_matches_a_missing_value_or_slot() {
        let attrs = Arc::new(EdgeAttrsI64::from_vecs(&["amount_minor"], vec![vec![1]]).unwrap());
        let pred = IntAttrPred::eq(attrs, 0, 1).unwrap();
        assert!(pred.keep(&neighbor(0)));
        assert!(!pred.keep(&neighbor(1)), "slot past the end");
        assert!(!pred.keep(&neighbor(u32::MAX)), "no edge identity");
        assert!(pred.needs_edge_identity());
    }

    #[test]
    fn a_missing_column_is_refused_rather_than_read_as_zero() {
        let attrs = Arc::new(EdgeAttrsI64::from_vecs(&["amount_minor"], vec![vec![1]]).unwrap());
        assert!(IntAttrPred::eq(attrs.clone(), 3, 0).is_err());
        assert_eq!(attrs.schema().column("amount_minor"), Some(0));
        assert_eq!(attrs.len(), 1);
    }
}
