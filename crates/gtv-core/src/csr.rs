//! Immutable in-memory Temporal-CSR index.
//!
//! # Adaptive temporal lookup (B1-2)
//!
//! Edges are sorted by `(src, valid_from, valid_to, dst)`, so each source's run
//! is ordered by `valid_from`. Neighbor lookup uses two prunings:
//!
//! 1. **Binary search on `valid_from`** — only edges with `valid_from <= T` can
//!    be active, so everything after that point is skipped outright.
//! 2. **Chunk zone maps** — the run is split into [`CHUNK_SIZE`] chunks, each
//!    storing the maximum `valid_to`. A chunk whose max `valid_to <= T` is
//!    entirely expired and skipped without touching its edges. (`valid_to` is
//!    not monotonic inside a run, which is why a zone map is needed instead of a
//!    second binary search.)
//!
//! Low-degree nodes keep the simple linear scan (fastest for tiny runs).

use std::sync::Arc;

use arrow::array::{ArrayRef, TimestampNanosecondArray, UInt16Array, UInt64Array};
use arrow::record_batch::RecordBatch;

use crate::column::Col;
use crate::error::{GtvError, Result};
use crate::receipt::EdgeRef;
use crate::selection::Sel;
use crate::table::edge_schema;
use crate::traits::TemporalGraphIndex;
use crate::traversal::{
    BudgetTracker, CancelToken, Discovery, EdgePredicate, KhopOpts, KhopResult,
    TraversalBudget, TruncReason, Truncation, UnreachableReason, VisitedSet,
};

/// Edges per zone-map chunk.
pub const CHUNK_SIZE: usize = 64;
/// Runs below this degree use the plain linear scan.
pub const LINEAR_SCAN_MAX_DEGREE: u32 = 16;

/// A single neighbor edge resolved at a point in time.
///
/// `edge_idx` is the edge's slot in this CSR's sorted arrays and is stable for
/// the life of the snapshot. It is the join key for the attribute sidecar and
/// for provenance, and it costs nothing: the struct is 32 bytes either way
/// (`valid_from` 8 + `valid_to` 8 + `dst` 8 + `edge_idx` 4 + `edge_type` 2 =
/// 30, aligned to 32) — the field occupies padding that was already there.
///
/// `u32::MAX` means "no identity", which only happens for the synthetic forward
/// edge the pull-direction traversal rebuilds from a transposed graph; a
/// predicate that reads `edge_idx` forces push (see
/// [`crate::traversal::EdgePredicate::needs_edge_identity`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Neighbor {
    pub dst: u64,
    pub edge_type: u16,
    pub valid_from: i64,
    pub valid_to: i64,
    /// Slot in this CSR's edge arrays; `u32::MAX` when unknown.
    pub edge_idx: u32,
}

/// The padding claim above is load-bearing for the cache budget: it must never
/// grow. If a future field pushes this to 40 bytes, every hot loop pays for it.
const _: () = assert!(std::mem::size_of::<Neighbor>() == 32);

impl Neighbor {
    /// Identity of this edge within the snapshot, if known.
    pub fn edge_idx(&self) -> Option<u32> {
        (self.edge_idx != u32::MAX).then_some(self.edge_idx)
    }
}

/// Which lookup strategy a `(src, T)` query used (for telemetry / tests).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeighborStrategy {
    /// Linear scan over the whole source run.
    LinearScan,
    /// Binary search on `valid_from` + chunk zone maps on `valid_to`.
    BinarySearchZoneMap,
}

/// BFS expansion direction for [`TemporalCSR::khop_directed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectionMode {
    /// Expand the frontier edge by edge (`|frontier| × degree`).
    Push,
    /// Scan unvisited nodes and pull from their in-neighbours (`V + E_rev`).
    Pull,
    /// Pick the cheaper direction per hop (needs the transposed graph).
    Auto,
}

/// Aggregate index statistics.
#[derive(Debug, Clone)]
pub struct TemporalCsrStats {
    pub node_count: usize,
    pub edge_count: usize,
    pub chunk_count: usize,
    pub max_degree: u32,
    /// `hist[k]` = number of nodes whose degree falls in the bucket with
    /// `floor(log2(degree)) == k`; `hist[0]` also holds degree 0 and 1.
    pub degree_histogram: Vec<u64>,
}

/// A read-only view of every CSR column plus its scalar metadata.
///
/// This is the serialization boundary: a segment writer can read columns from
/// either an owned or an mmap-backed CSR without knowing which backend is in
/// use, and tests can compare the two backends column by column.
pub struct CsrColumns<'a> {
    pub node_count: usize,
    pub offsets: &'a [u32],
    pub dst: &'a [u64],
    pub valid_from: &'a [i64],
    pub valid_to: &'a [i64],
    pub edge_type: &'a [u16],
    pub max_valid_from: i64,
    pub min_valid_to: i64,
    pub chunk_size: usize,
    pub chunk_index: &'a [u32],
    pub chunk_max_valid_to: &'a [i64],
}

#[derive(Debug, Clone, Copy)]
struct EdgeRow {
    src: u64,
    dst: u64,
    valid_from: i64,
    valid_to: i64,
    edge_type: u16,
}

/// Immutable in-memory Temporal-CSR.
///
/// Edges are sorted by `(src, valid_from, valid_to, dst)`; `offsets` partitions
/// the parallel edge arrays into contiguous runs per source node, so a neighbor
/// lookup scans only the run belonging to the queried source node.
#[derive(Debug, Clone)]
pub struct TemporalCSR {
    node_count: usize,
    offsets: Col<u32>,
    dst: Col<u64>,
    valid_from: Col<i64>,
    valid_to: Col<i64>,
    edge_type: Col<u16>,
    /// Global temporal bounding box: `max_valid_from` is the largest `valid_from`
    /// over all edges, `min_valid_to` the smallest `valid_to`. Together they let a
    /// caller skip per-edge activity checks when every edge is active at a time.
    max_valid_from: i64,
    min_valid_to: i64,
    /// Edges per chunk (zone-map granularity).
    chunk_size: usize,
    /// `chunk_index[s]..chunk_index[s + 1]` = global chunk ids of source `s`.
    chunk_index: Col<u32>,
    /// `chunk_max_valid_to[c]` = max `valid_to` over the edges of global chunk `c`.
    chunk_max_valid_to: Col<i64>,
    /// Snapshot this graph was materialised from, when known. Used to reject a
    /// [`crate::Sel`] built for a different snapshot; `None` means the caller
    /// has not declared one and the check is skipped.
    snapshot_id: Option<u64>,
    /// Whether this index's slots are *the* edge identities. False for a
    /// transpose, whose arrays are re-sorted: a slot there is a slot in the
    /// transposed copy, and handing it out as an edge id would silently point
    /// at the wrong row.
    edge_identity: bool,
    /// Optional physical provenance for each edge slot: the immutable
    /// `(segment_id, row_in_segment)` the edge was read from.
    ///
    /// `None` when the CSR owns its rows (a single segment, where slot *is* the
    /// physical row and [`EdgeRef::from_slot`] is authoritative) or when the
    /// caller did not ask for provenance. `Some` only for materialised graphs
    /// whose slots were re-ordered by a k-way merge, where a slot alone cannot
    /// name the source row. Length always equals `edge_count`; a slot whose
    /// source has no stable address (an unflushed WAL row) carries
    /// [`EdgeRef::UNRESOLVED`].
    origins: Option<Vec<EdgeRef>>,
}

/// One hop's raw expansion output. `parents` is empty unless requested; when
/// populated it is strictly parallel to `children` until the caller reorders
/// both together during sort/dedup.
struct Expansion {
    children: Vec<u64>,
    parents: Vec<u64>,
}

impl TemporalCSR {
    /// Build the index from parallel edge column arrays.
    pub fn from_arrays(
        src: &UInt64Array,
        dst: &UInt64Array,
        valid_from: &TimestampNanosecondArray,
        valid_to: &TimestampNanosecondArray,
        edge_type: &UInt16Array,
        node_count: usize,
    ) -> Result<Self> {
        Self::from_edge_columns(
            src.values().as_ref(),
            dst.values().as_ref(),
            valid_from.values().as_ref(),
            valid_to.values().as_ref(),
            edge_type.values().as_ref(),
            node_count,
        )
    }

    /// Build the index from native fixed-width edge columns — no Arrow arrays,
    /// no encoding, no decompression.
    ///
    /// This is the P1 ingest path: `MemSegment` holds exactly these five
    /// `Vec`s, so a flush is one sort (`O(E log E)`) followed by contiguous
    /// column writes. `from_arrays` delegates here for the Arrow/Parquet path.
    /// Sorting happens **once**, by `(src, valid_from, valid_to, dst)`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_edge_columns(
        src: &[u64],
        dst: &[u64],
        valid_from: &[i64],
        valid_to: &[i64],
        edge_type: &[u16],
        node_count: usize,
    ) -> Result<Self> {
        Self::build_edge_columns(src, dst, valid_from, valid_to, edge_type, node_count, false)
            .map(|(csr, _)| csr)
    }

    /// Like [`from_edge_columns`], but also reports which **input row** ended up
    /// in each CSR slot.
    ///
    /// An edge-attribute sidecar ([`crate::edge_attr::EdgeAttrs`]) is addressed
    /// by `edge_idx`, i.e. the CSR *slot*, while callers hold their attributes
    /// in input-row order. Those two orders are not the same: the build sorts by
    /// `(src, valid_from, valid_to, dst)`. Aligning them by position therefore
    /// happens to work only for already-sorted input, and silently misattributes
    /// attributes otherwise — an attribute attached to the wrong edge is a
    /// wrong answer, not a slow one.
    ///
    /// `slot_to_input[i]` is the input row now living at slot `i`; a caller
    /// permutes its columns through it once, at build time.
    #[allow(clippy::too_many_arguments)]
    pub fn from_edge_columns_permuted(
        src: &[u64],
        dst: &[u64],
        valid_from: &[i64],
        valid_to: &[i64],
        edge_type: &[u16],
        node_count: usize,
    ) -> Result<(Self, Vec<u32>)> {
        Self::build_edge_columns(src, dst, valid_from, valid_to, edge_type, node_count, true)
            .map(|(csr, perm)| (csr, perm.unwrap_or_default()))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_edge_columns(
        src: &[u64],
        dst: &[u64],
        valid_from: &[i64],
        valid_to: &[i64],
        edge_type: &[u16],
        node_count: usize,
        want_permutation: bool,
    ) -> Result<(Self, Option<Vec<u32>>)> {
        let n = src.len();
        if dst.len() != n || valid_from.len() != n || valid_to.len() != n || edge_type.len() != n {
            return Err(GtvError::InvalidArgument(
                "edge arrays have mismatched lengths".into(),
            ));
        }
        if n > u32::MAX as usize {
            // `offsets` is u32-addressed and `Neighbor::edge_idx` is u32; a
            // larger graph would silently alias edge identities.
            return Err(GtvError::InvalidArgument(format!(
                "edge count {n} exceeds the u32 address space ({} edges)",
                u32::MAX
            )));
        }

        let mut rows: Vec<(EdgeRow, u32)> = (0..n)
            .map(|i| {
                (
                    EdgeRow {
                        src: src[i],
                        dst: dst[i],
                        valid_from: valid_from[i],
                        valid_to: valid_to[i],
                        edge_type: edge_type[i],
                    },
                    i as u32,
                )
            })
            .collect();

        if let Some(bad) = rows
            .iter()
            .map(|(r, _)| r.src)
            .find(|s| *s >= node_count as u64)
        {
            return Err(GtvError::NodeOutOfRange(bad));
        }

        rows.sort_unstable_by_key(|(r, _)| (r.src, r.valid_from, r.valid_to, r.dst));

        let mut offsets = vec![0u32; node_count + 1];
        for (r, _) in &rows {
            offsets[r.src as usize + 1] += 1;
        }
        for i in 0..node_count {
            offsets[i + 1] += offsets[i];
        }

        let mut dst_vec = Vec::with_capacity(n);
        let mut vf_vec = Vec::with_capacity(n);
        let mut vt_vec = Vec::with_capacity(n);
        let mut et_vec = Vec::with_capacity(n);
        let mut max_valid_from = i64::MIN;
        let mut min_valid_to = i64::MAX;
        for (r, _) in &rows {
            dst_vec.push(r.dst);
            vf_vec.push(r.valid_from);
            vt_vec.push(r.valid_to);
            et_vec.push(r.edge_type);
            max_valid_from = max_valid_from.max(r.valid_from);
            min_valid_to = min_valid_to.min(r.valid_to);
        }

        // Chunk zone maps: one max-valid_to per CHUNK_SIZE edges of each run.
        let chunk_size = CHUNK_SIZE;
        let mut chunk_index = Vec::with_capacity(node_count + 1);
        let mut chunk_max_valid_to = Vec::new();
        chunk_index.push(0u32);
        for s in 0..node_count {
            let start = offsets[s] as usize;
            let end = offsets[s + 1] as usize;
            let mut c = start;
            while c < end {
                let ce = (c + chunk_size).min(end);
                let mut mx = i64::MIN;
                for &v in &vt_vec[c..ce] {
                    mx = mx.max(v);
                }
                chunk_max_valid_to.push(mx);
                c = ce;
            }
            chunk_index.push(chunk_max_valid_to.len() as u32);
        }

        let perm = want_permutation.then(|| rows.iter().map(|(_, i)| *i).collect());
        Self::from_columns(
            node_count,
            offsets.into(),
            dst_vec.into(),
            vf_vec.into(),
            vt_vec.into(),
            et_vec.into(),
            max_valid_from,
            min_valid_to,
            chunk_size,
            chunk_index.into(),
            chunk_max_valid_to.into(),
        )
        .map(|csr| (csr, perm))
    }

    /// Read-only view of every column plus the scalar metadata.
    ///
    /// Backend-agnostic: works the same for an owned CSR and for one served
    /// directly from a memory-mapped GTVSeg. This is the serialization and
    /// equivalence-comparison boundary.
    #[inline]
    pub fn columns(&self) -> CsrColumns<'_> {
        CsrColumns {
            node_count: self.node_count,
            offsets: &self.offsets[..],
            dst: &self.dst[..],
            valid_from: &self.valid_from[..],
            valid_to: &self.valid_to[..],
            edge_type: &self.edge_type[..],
            max_valid_from: self.max_valid_from,
            min_valid_to: self.min_valid_to,
            chunk_size: self.chunk_size,
            chunk_index: &self.chunk_index[..],
            chunk_max_valid_to: &self.chunk_max_valid_to[..],
        }
    }

    /// Build a CSR from already-typed columns, regardless of their backend.
    ///
    /// `from_arrays` uses this for owned vectors; `gtv-storage`'s
    /// `open_segment` uses it for mmap-backed [`Col`]s. Structural invariants
    /// are re-checked here because a persisted segment is untrusted input: a
    /// matching checksum proves the bytes were not corrupted, not that they
    /// describe a well-formed CSR. The checks are O(V) over the two `u32`
    /// index columns (a few MB for a million nodes), not over the edge columns.
    #[allow(clippy::too_many_arguments)]
    pub fn from_columns(
        node_count: usize,
        offsets: Col<u32>,
        dst: Col<u64>,
        valid_from: Col<i64>,
        valid_to: Col<i64>,
        edge_type: Col<u16>,
        max_valid_from: i64,
        min_valid_to: i64,
        chunk_size: usize,
        chunk_index: Col<u32>,
        chunk_max_valid_to: Col<i64>,
    ) -> Result<Self> {
        let edge_count = dst.len();
        if edge_count > u32::MAX as usize {
            return Err(GtvError::InvalidArgument(format!(
                "edge count {edge_count} exceeds the u32 address space ({} edges)",
                u32::MAX
            )));
        }
        if valid_from.len() != edge_count
            || valid_to.len() != edge_count
            || edge_type.len() != edge_count
        {
            return Err(GtvError::InvalidArgument(
                "CSR edge columns have mismatched lengths".into(),
            ));
        }
        if offsets.len() != node_count + 1 {
            return Err(GtvError::InvalidArgument(format!(
                "offsets length {} != node_count + 1 ({})",
                offsets.len(),
                node_count + 1
            )));
        }
        if chunk_index.len() != node_count + 1 {
            return Err(GtvError::InvalidArgument(format!(
                "chunk_index length {} != node_count + 1 ({})",
                chunk_index.len(),
                node_count + 1
            )));
        }
        if chunk_size == 0 {
            return Err(GtvError::InvalidArgument("chunk_size must be > 0".into()));
        }
        if offsets[node_count] as usize != edge_count {
            return Err(GtvError::InvalidArgument(format!(
                "offsets[node_count] = {} but edge_count = {edge_count}",
                offsets[node_count]
            )));
        }
        if chunk_index[node_count] as usize != chunk_max_valid_to.len() {
            return Err(GtvError::InvalidArgument(format!(
                "chunk_index[node_count] = {} but chunk_max_valid_to has {} entries",
                chunk_index[node_count],
                chunk_max_valid_to.len()
            )));
        }
        for s in 0..node_count {
            if offsets[s] > offsets[s + 1] {
                return Err(GtvError::InvalidArgument(format!(
                    "offsets is not monotone at node {s}"
                )));
            }
            if chunk_index[s] > chunk_index[s + 1] {
                return Err(GtvError::InvalidArgument(format!(
                    "chunk_index is not monotone at node {s}"
                )));
            }
        }

        Ok(Self {
            node_count,
            offsets,
            dst,
            valid_from,
            valid_to,
            edge_type,
            max_valid_from,
            min_valid_to,
            chunk_size,
            chunk_index,
            chunk_max_valid_to,
            snapshot_id: None,
            edge_identity: true,
            origins: None,
        })
    }

    /// Attach physical provenance for every edge slot.
    ///
    /// `origins[e]` names the immutable `(segment_id, row_in_segment)` that
    /// slot `e` was read from. Length must equal [`Self::edge_count`]. Use
    /// [`EdgeRef::UNRESOLVED`] for slots whose source has no stable address.
    /// This is opt-in because a materialised graph pays 12 B per edge for it,
    /// and most traversals never cite a physical row.
    pub fn with_origins(mut self, origins: Vec<EdgeRef>) -> Result<Self> {
        if origins.len() != self.edge_count() {
            return Err(GtvError::InvalidArgument(format!(
                "provenance has {} rows but the CSR has {} edges",
                origins.len(),
                self.edge_count()
            )));
        }
        self.origins = Some(origins);
        Ok(self)
    }

    /// Whether this CSR carries per-slot physical provenance.
    #[inline]
    pub fn has_origins(&self) -> bool {
        self.origins.is_some()
    }

    /// Physical row this edge slot was read from, when it can be named.
    ///
    /// With an attached provenance sidecar the answer is exact even after a
    /// k-way merge re-ordered the slots. Without one, a graph that owns its
    /// rows falls back to `(current segment, slot)` — the identity a single
    /// segment's sorted columns already guarantee — while a re-sorted copy
    /// (a transpose) reports `None` rather than a misleading slot.
    #[inline]
    pub fn origin_of(&self, edge_idx: u32) -> Option<EdgeRef> {
        let e = edge_idx as usize;
        if let Some(origins) = &self.origins {
            return origins.get(e).copied().filter(|r| r.is_resolved());
        }
        if !self.edge_identity || e >= self.edge_count() {
            return None;
        }
        EdgeRef::from_slot(0, edge_idx)
    }

    /// Declare which snapshot this graph came from (builder form).
    ///
    /// Only then can [`crate::Sel`] values be checked against it; a graph with
    /// no declared snapshot accepts any candidate set.
    pub fn with_snapshot_id(mut self, snapshot_id: u64) -> Self {
        self.snapshot_id = Some(snapshot_id);
        self
    }

    /// The declared snapshot, if any.
    pub fn snapshot_id(&self) -> Option<u64> {
        self.snapshot_id
    }

    pub fn node_count(&self) -> usize {
        self.node_count
    }

    pub fn edge_count(&self) -> usize {
        self.dst.len()
    }

    /// Number of zone-map chunks (telemetry).
    pub fn chunk_count(&self) -> usize {
        self.chunk_max_valid_to.len()
    }

    /// True when *every* edge is active at `t` (`valid_from <= t < valid_to`).
    ///
    /// Uses the global temporal bounding box, so this is O(1) and lets hot loops
    /// skip the per-edge activity test — which reads two columns and compares
    /// twice per edge — when the answer is known up front.
    #[inline]
    pub fn all_active_at(&self, t: i64) -> bool {
        t >= self.max_valid_from && t < self.min_valid_to
    }

    #[inline]
    fn edge_range(&self, src: u64) -> Result<(usize, usize)> {
        if src >= self.node_count as u64 {
            return Err(GtvError::NodeOutOfRange(src));
        }
        let s = src as usize;
        Ok((self.offsets[s] as usize, self.offsets[s + 1] as usize))
    }

    /// Degree (out-edge count) of `src`.
    #[inline]
    pub fn degree(&self, src: u64) -> Result<u32> {
        let (start, end) = self.edge_range(src)?;
        Ok((end - start) as u32)
    }

    /// Maximum out-degree over all nodes.
    pub fn max_degree(&self) -> u32 {
        (0..self.node_count)
            .map(|s| self.offsets[s + 1] - self.offsets[s])
            .max()
            .unwrap_or(0)
    }

    /// Power-of-two degree histogram: `hist[k]` counts nodes with
    /// `floor(log2(degree)) == k` (degree 0 and 1 both land in bucket 0).
    pub fn degree_histogram(&self) -> Vec<u64> {
        let mut hist = vec![0u64; 65];
        for s in 0..self.node_count {
            let d = self.offsets[s + 1] - self.offsets[s];
            let bucket = if d <= 1 {
                0
            } else {
                (32 - d.leading_zeros()) as usize
            };
            hist[bucket] += 1;
        }
        hist
    }

    /// Index statistics for telemetry / planning.
    pub fn stats(&self) -> TemporalCsrStats {
        TemporalCsrStats {
            node_count: self.node_count,
            edge_count: self.dst.len(),
            chunk_count: self.chunk_max_valid_to.len(),
            max_degree: self.max_degree(),
            degree_histogram: self.degree_histogram(),
        }
    }

    /// Global position of the chunk containing edge `pos` of source `src`.
    #[inline]
    fn chunk_of(&self, src: usize, pos: usize) -> u32 {
        let start = self.offsets[src] as usize;
        let within = (pos - start) / self.chunk_size;
        self.chunk_index[src] + within as u32
    }

    /// First edge position after the chunk containing `chunk` of source `src`.
    #[inline]
    fn chunk_end(&self, src: usize, chunk: u32) -> usize {
        let base = self.chunk_index[src];
        let within = (chunk - base) as usize;
        let start = self.offsets[src] as usize;
        (start + (within + 1) * self.chunk_size).min(self.offsets[src + 1] as usize)
    }

    /// Parallel raw edge slices for `src`: `(dst, valid_from, valid_to, edge_type)`
    /// covering only that source's contiguous run.
    ///
    /// Pattern matching reads these directly to skip the per-edge [`Neighbor`]
    /// struct and iterator closures of [`neighbors`], which dominate a
    /// multi-million-node scan. The slices are sorted by `(valid_from, valid_to,
    /// dst)` (the build sort key), so callers may also binary-search the active
    /// range.
    #[inline]
    pub fn edge_slices(&self, src: u64) -> Result<(&[u64], &[i64], &[i64], &[u16])> {
        let (_, dst, vf, vt, et) = self.edge_slices_with_start(src)?;
        Ok((dst, vf, vt, et))
    }

    /// Like [`TemporalCSR::edge_slices`], but also returns the first *global*
    /// slot of `src`'s run in the sorted edge arrays.
    ///
    /// Operators that attach evidence or attribute sidecars keyed by
    /// [`Neighbor::edge_idx`] must add this base to their local loop index.
    /// A slice-local index is only unique inside one source's run and silently
    /// points at the wrong row for any other source.
    pub fn edge_slices_with_start(
        &self,
        src: u64,
    ) -> Result<(usize, &[u64], &[i64], &[i64], &[u16])> {
        let (start, end) = self.edge_range(src)?;
        Ok((
            start,
            &self.dst[start..end],
            &self.valid_from[start..end],
            &self.valid_to[start..end],
            &self.edge_type[start..end],
        ))
    }

    /// First position in `[start, end)` with `valid_from > t` (the run is sorted
    /// by `valid_from`). Everything at or after it is inactive at `t`.
    #[inline]
    fn valid_from_upper_bound(&self, start: usize, end: usize, t: i64) -> usize {
        let mut lo = start;
        let mut hi = end;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.valid_from[mid] <= t {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// Neighbors of `src` active at `valid_at`.
    ///
    /// Uses binary search on `valid_from` plus chunk zone maps on `valid_to`;
    /// low-degree nodes fall back to a linear scan.
    pub fn neighbors(&self, src: u64, valid_at: i64) -> Result<Neighbors<'_>> {
        let (start, end) = self.edge_range(src)?;
        let all_active = self.all_active_at(valid_at);
        let hi = if all_active {
            end
        } else {
            self.valid_from_upper_bound(start, end, valid_at)
        };
        Ok(Neighbors {
            csr: self,
            src: src as usize,
            pos: start,
            hi,
            valid_at,
            all_active,
        })
    }

    /// Like [`neighbors`], also reporting which strategy was selected.
    pub fn neighbors_planned(
        &self,
        src: u64,
        valid_at: i64,
    ) -> Result<(Neighbors<'_>, NeighborStrategy)> {
        let degree = self.degree(src)?;
        let strategy = if degree <= LINEAR_SCAN_MAX_DEGREE {
            NeighborStrategy::LinearScan
        } else {
            NeighborStrategy::BinarySearchZoneMap
        };
        Ok((self.neighbors(src, valid_at)?, strategy))
    }

    /// Fetch neighbors for a batch of source nodes as a `RecordBatch` with the
    /// canonical edge schema.
    pub fn neighbors_record_batch(
        &self,
        src_nodes: &UInt64Array,
        valid_at: i64,
    ) -> Result<RecordBatch> {
        let mut src_out: Vec<u64> = Vec::new();
        let mut dst_out: Vec<u64> = Vec::new();
        let mut et_out: Vec<u16> = Vec::new();
        let mut vf_out: Vec<i64> = Vec::new();
        let mut vt_out: Vec<i64> = Vec::new();

        for &s in src_nodes.values().as_ref() {
            for nb in self.neighbors(s, valid_at)? {
                src_out.push(s);
                dst_out.push(nb.dst);
                et_out.push(nb.edge_type);
                vf_out.push(nb.valid_from);
                vt_out.push(nb.valid_to);
            }
        }

        let batch = RecordBatch::try_new(
            edge_schema(),
            vec![
                Arc::new(UInt64Array::from(src_out)) as ArrayRef,
                Arc::new(UInt64Array::from(dst_out)) as ArrayRef,
                Arc::new(UInt16Array::from(et_out)) as ArrayRef,
                Arc::new(TimestampNanosecondArray::from(vf_out)) as ArrayRef,
                Arc::new(TimestampNanosecondArray::from(vt_out)) as ArrayRef,
            ],
        )?;
        Ok(batch)
    }

    /// k-hop traversal: one frontier per hop (1..=k), each a deduplicated,
    /// sorted array of reached nodes at snapshot time `valid_at`.
    ///
    /// > Resource-bounded traversal (visited bitmap, budgets, cancellation) is
    /// > B1-3 in `prod_p1.md`; this remains the unbounded convenience form.
    pub fn khop(&self, seeds: &UInt64Array, k: usize, valid_at: i64) -> Result<Vec<UInt64Array>> {
        let mut frontiers = Vec::with_capacity(k);
        let mut current: Vec<u64> = seeds.values().as_ref().to_vec();
        for _ in 0..k {
            let mut next: Vec<u64> = Vec::new();
            for &s in &current {
                if s >= self.node_count as u64 {
                    return Err(GtvError::NodeOutOfRange(s));
                }
                for nb in self.neighbors(s, valid_at)? {
                    next.push(nb.dst);
                }
            }
            next.sort_unstable();
            next.dedup();
            frontiers.push(UInt64Array::from(next.clone()));
            current = next;
        }
        Ok(frontiers)
    }

    /// Resource-bounded, push-direction k-hop BFS (B1-3).
    ///
    /// Unlike [`TemporalCSR::khop`], every node is visited at most once via a
    /// global visited bitmap, so the frontier and total work are deterministic
    /// and bounded. Seeds are marked visited but not emitted; each frontier is
    /// sorted ascending.
    ///
    /// * `seeds` — candidate set; must belong to this graph's snapshot;
    /// * `budget` caps hops / nodes / edges / frontier / rows / memory / clock;
    /// * `predicate` filters edges before the frontier grows;
    /// * `cancel` aborts cooperatively from another thread.
    ///
    /// Exhausting `budget` does **not** fail: the partial frontiers come back
    /// with [`KhopResult::truncation`] set. Only cancellation is an error.
    pub fn khop_bounded(
        &self,
        seeds: &Sel,
        k: usize,
        valid_at: i64,
        budget: &TraversalBudget,
        predicate: Option<&dyn EdgePredicate>,
        cancel: Option<&CancelToken>,
    ) -> Result<KhopResult> {
        self.khop_bounded_with_opts(
            seeds,
            k,
            valid_at,
            budget,
            predicate,
            cancel,
            &KhopOpts::default(),
        )
    }

    /// [`TemporalCSR::khop_bounded`] with explicit traversal options.
    ///
    /// With [`KhopOpts::with_parents`] set, the result carries one parent id
    /// per frontier member, in the same order; otherwise the result is
    /// byte-for-byte identical to the plain form.
    #[allow(clippy::too_many_arguments)]
    pub fn khop_bounded_with_opts(
        &self,
        seeds: &Sel,
        k: usize,
        valid_at: i64,
        budget: &TraversalBudget,
        predicate: Option<&dyn EdgePredicate>,
        cancel: Option<&CancelToken>,
        opts: &KhopOpts,
    ) -> Result<KhopResult> {
        self.khop_directed_with_opts(
            seeds,
            k,
            valid_at,
            budget,
            predicate,
            cancel,
            None,
            DirectionMode::Push,
            opts,
        )
    }

    /// Id-array form of [`TemporalCSR::khop_bounded`] for callers that have no
    /// snapshot context yet. The set is built unbound, so no cross-snapshot
    /// check happens; prefer the [`Sel`] form on any real query path.
    pub fn khop_bounded_ids(
        &self,
        seeds: &UInt64Array,
        k: usize,
        valid_at: i64,
        budget: &TraversalBudget,
        predicate: Option<&dyn EdgePredicate>,
        cancel: Option<&CancelToken>,
    ) -> Result<KhopResult> {
        let sel = Sel::from_ids(
            crate::selection::UNBOUND_SNAPSHOT,
            self.node_count as u64,
            seeds.values().iter().copied(),
        )?;
        self.khop_bounded(&sel, k, valid_at, budget, predicate, cancel)
    }

    /// Direction-optimizing k-hop BFS (B1-3).
    ///
    /// With a dense frontier, expanding it edge-by-edge (`push`) touches
    /// `|frontier| × degree` edges. The `pull` step instead scans every
    /// unvisited node and stops at its first in-neighbour that is in the
    /// frontier, which costs `V + E_rev` but is independent of the frontier
    /// size. Provide the [`TemporalCSR::transpose`] as `reverse` to enable it.
    ///
    /// [`DirectionMode::Auto`] picks the cheaper direction per hop. Predicates
    /// are evaluated on the *forward* edge (`src -> dst`) in both directions;
    /// a predicate that reads [`Neighbor::edge_idx`] forces push, because the
    /// transposed graph cannot supply a forward edge slot.
    #[allow(clippy::too_many_arguments)]
    pub fn khop_directed(
        &self,
        seeds: &Sel,
        k: usize,
        valid_at: i64,
        budget: &TraversalBudget,
        predicate: Option<&dyn EdgePredicate>,
        cancel: Option<&CancelToken>,
        reverse: Option<&TemporalCSR>,
        mode: DirectionMode,
    ) -> Result<KhopResult> {
        self.khop_directed_with_opts(
            seeds,
            k,
            valid_at,
            budget,
            predicate,
            cancel,
            reverse,
            mode,
            &KhopOpts::default(),
        )
    }

    /// [`TemporalCSR::khop_directed`] with explicit traversal options.
    ///
    /// Direction choice, budgets and truncation semantics are unchanged. The
    /// only difference is opt-in parent tracking: the returned
    /// [`KhopResult::parents`] layer `i` is positionally aligned with frontier
    /// `i` in both push and pull directions.
    #[allow(clippy::too_many_arguments)]
    pub fn khop_directed_with_opts(
        &self,
        seeds: &Sel,
        k: usize,
        valid_at: i64,
        budget: &TraversalBudget,
        predicate: Option<&dyn EdgePredicate>,
        cancel: Option<&CancelToken>,
        reverse: Option<&TemporalCSR>,
        mode: DirectionMode,
        opts: &KhopOpts,
    ) -> Result<KhopResult> {
        if let Some(id) = self.snapshot_id {
            seeds.check_against(id)?;
        }
        let tracker = BudgetTracker::new(budget.clone(), cancel.cloned());
        if !tracker.check_time()? {
            return Ok(KhopResult {
                frontiers: Vec::new(),
                parents: Vec::new(),
                stats: tracker.stats(0),
                truncation: tracker.truncation(),
                unreachable_reason: None,
            });
        }
        let wants_identity = predicate.map(|p| p.needs_edge_identity()).unwrap_or(false);
        // `max_hops` is a resource cap, so asking for more hops than it allows
        // changes the answer. Remember that: if the walk then stops at the cap
        // with a live frontier, the result is partial and must say so.
        let hop_capped = k > budget.max_hops;
        let k = k.min(budget.max_hops);
        let mut in_frontier = VisitedSet::new(self.node_count);

        let mut current: Vec<u64> = seeds.to_ids();
        for &s in &current {
            if s >= self.node_count as u64 {
                return Err(GtvError::NodeOutOfRange(s));
            }
        }
        current.sort_unstable();
        current.dedup();
        if !tracker.add_nodes(current.len() as u64) {
            return Ok(KhopResult {
                frontiers: Vec::new(),
                parents: Vec::new(),
                stats: tracker.stats(0),
                truncation: tracker.truncation(),
                unreachable_reason: None,
            });
        }
        let mut disc = Discovery::new(self.node_count, &current, opts.cycles);

        let avg_degree = if self.node_count == 0 {
            0.0
        } else {
            self.edge_count() as f64 / self.node_count as f64
        };

        let mut frontiers = Vec::with_capacity(k);
        let mut parents = Vec::with_capacity(k);
        let mut pending_edges = 0u64;
        for hop in 0..k {
            tracker.set_hop(hop + 1);
            if !tracker.check_time()? {
                break;
            }
            if current.is_empty() {
                break;
            }

            if let Some(guard) = budget.max_degree {
                for &s in &current {
                    let deg = self.degree(s)?;
                    if deg > guard && predicate.is_none() {
                        return Err(GtvError::HighDegreeNode {
                            node: s,
                            degree: deg as u64,
                            hint: "add an edge predicate or raise max_degree",
                        });
                    }
                }
            }

            let p = current.len() as f64 / self.node_count.max(1) as f64;
            let use_pull = match mode {
                DirectionMode::Push => false,
                // Edge identity only exists in the forward arrays.
                DirectionMode::Pull => !wants_identity,
                // Direction-optimizing trigger (random-graph model): with a
                // frontier fraction `p`, pull is expected to scan
                // `V(1-p)/p` edges (early exit) vs push's `pV*avg`. Pull wins
                // when `(1-p) < p^2 * avg_degree`.
                DirectionMode::Auto => {
                    !wants_identity && reverse.is_some() && (1.0 - p) < p * p * avg_degree.max(1.0)
                }
            };

            let expanded = if use_pull {
                let rev = reverse.ok_or_else(|| {
                    GtvError::InvalidArgument(
                        "pull traversal requires the transposed graph (reverse)".into(),
                    )
                })?;
                self.pull_frontier(
                    rev,
                    &current,
                    valid_at,
                    predicate,
                    &mut disc,
                    &mut in_frontier,
                    &tracker,
                    &mut pending_edges,
                    hop,
                    opts.with_parents,
                )?
            } else {
                self.push_frontier(
                    &current,
                    valid_at,
                    predicate,
                    &mut disc,
                    &tracker,
                    &mut pending_edges,
                    hop,
                    opts.with_parents,
                )?
            };
            // `None` means a cap tripped mid-expansion: keep what we have and
            // report the truncation instead of discarding the frontiers.
            let Some(expanded) = expanded else { break };

            if !tracker.add_edges(pending_edges) {
                break;
            }
            pending_edges = 0;
            // Children and parents must be reordered together or layer `i`
            // stops describing frontier `i`. A *stable* sort keeps discovery
            // order for equal child ids, so dedup retains the first
            // discoverer's parent instead of an arbitrary later one. The
            // default path stays on the original child-only sort.
            let (next, layer) = if opts.with_parents {
                debug_assert_eq!(expanded.parents.len(), expanded.children.len());
                let mut pairs: Vec<(u64, u64)> = expanded
                    .children
                    .into_iter()
                    .zip(expanded.parents)
                    .collect();
                pairs.sort_by_key(|p: &(u64, u64)| p.0);
                pairs.dedup_by_key(|p: &mut (u64, u64)| p.0);
                let mut children = Vec::with_capacity(pairs.len());
                let mut keepers = Vec::with_capacity(pairs.len());
                for (child, parent) in pairs {
                    children.push(child);
                    keepers.push(parent);
                }
                (children, keepers)
            } else {
                let mut children = expanded.children;
                children.sort_unstable();
                children.dedup();
                (children, Vec::new())
            };
            if next.is_empty() {
                break;
            }
            if !tracker.record_frontier(next.len()) {
                break;
            }
            if !tracker.add_rows(next.len() as u64) {
                break;
            }
            let mem = disc.memory_bytes()
                + in_frontier.memory_bytes()
                + (next.len() as u64 + current.len() as u64) * std::mem::size_of::<u64>() as u64;
            if !tracker.check_memory(mem) {
                break;
            }
            frontiers.push(UInt64Array::from(next.clone()));
            if opts.with_parents {
                parents.push(layer);
            }
            current = next;
        }
        let stats = tracker.stats(frontiers.len());
        // A hop cap that cut the requested depth is also a truncation: the walk
        // reached its limit with nodes still waiting to be expanded, so a larger
        // `k` could have found more.
        let truncation = tracker.truncation().or_else(|| {
            (hop_capped && frontiers.len() == k && !current.is_empty()).then(|| Truncation {
                reason: TruncReason::Hops,
                hop: k,
                frontier_at_stop: current.len(),
                limit: budget.max_hops as u64,
                observed: k as u64 + 1,
            })
        });
        // A walk that stops because the next frontier is empty has *answered*
        // as far as depth goes; what it has not said is why it is empty. When
        // the cycle policy dropped the only continuation, the answer "no path
        // this deep" would be false, so the reason is recorded here — the one
        // place that knows both the depth reached and the policy in force.
        let unreachable_reason = if truncation.is_some() || frontiers.len() >= k {
            None
        } else if disc.cycle_blocked_at() == Some(frontiers.len()) {
            Some(UnreachableReason::CycleExcluded {
                at_hop: frontiers.len() + 1,
            })
        } else {
            Some(UnreachableReason::DepthExhausted {
                at_hop: frontiers.len() + 1,
            })
        };
        Ok(KhopResult {
            frontiers,
            parents,
            stats,
            truncation,
            unreachable_reason,
        })
    }

    /// Id-array form of [`TemporalCSR::khop_directed`]; see
    /// [`TemporalCSR::khop_bounded_ids`] for why this is not the preferred form.
    #[allow(clippy::too_many_arguments)]
    pub fn khop_directed_ids(
        &self,
        seeds: &UInt64Array,
        k: usize,
        valid_at: i64,
        budget: &TraversalBudget,
        predicate: Option<&dyn EdgePredicate>,
        cancel: Option<&CancelToken>,
        reverse: Option<&TemporalCSR>,
        mode: DirectionMode,
    ) -> Result<KhopResult> {
        let sel = Sel::from_ids(
            crate::selection::UNBOUND_SNAPSHOT,
            self.node_count as u64,
            seeds.values().iter().copied(),
        )?;
        self.khop_directed(&sel, k, valid_at, budget, predicate, cancel, reverse, mode)
    }

    /// Push step: expand `current` edge by edge into the next frontier.
    ///
    /// `Ok(None)` means a budget cap tripped; the caller keeps the frontiers it
    /// already has.
    #[allow(clippy::too_many_arguments)]
    fn push_frontier(
        &self,
        current: &[u64],
        valid_at: i64,
        predicate: Option<&dyn EdgePredicate>,
        disc: &mut Discovery,
        tracker: &BudgetTracker,
        pending_edges: &mut u64,
        hop: usize,
        with_parents: bool,
    ) -> Result<Option<Expansion>> {
        let mut next: Vec<u64> = Vec::new();
        let mut parents: Vec<u64> = Vec::new();
        for &s in current {
            for nb in self.neighbors(s, valid_at)? {
                *pending_edges += 1;
                if *pending_edges >= 4096 {
                    if !tracker.add_edges(*pending_edges) {
                        return Ok(None);
                    }
                    *pending_edges = 0;
                    if !tracker.check_time()? {
                        return Ok(None);
                    }
                }
                if let Some(p) = predicate {
                    if !p.keep(&nb) {
                        continue;
                    }
                }
                if disc.accept(nb.dst, hop) {
                    if !tracker.add_nodes(1) {
                        return Ok(None);
                    }
                    next.push(nb.dst);
                    // `s` is the source of the forward edge s -> nb.dst.
                    if with_parents {
                        parents.push(s);
                    }
                }
            }
        }
        Ok(Some(Expansion {
            children: next,
            parents,
        }))
    }

    /// Pull step: scan every unvisited node and stop at its first in-neighbour
    /// that is in `current` (requires the transposed graph).
    #[allow(clippy::too_many_arguments)]
    fn pull_frontier(
        &self,
        reverse: &TemporalCSR,
        current: &[u64],
        valid_at: i64,
        predicate: Option<&dyn EdgePredicate>,
        disc: &mut Discovery,
        in_frontier: &mut VisitedSet,
        tracker: &BudgetTracker,
        pending_edges: &mut u64,
        hop: usize,
        with_parents: bool,
    ) -> Result<Option<Expansion>> {
        in_frontier.reset();
        for &s in current {
            in_frontier.mark(s);
        }
        let mut next: Vec<u64> = Vec::new();
        let mut parents: Vec<u64> = Vec::new();
        for u in 0..self.node_count as u64 {
            if disc.seen(u) {
                continue;
            }
            for nb in reverse.neighbors(u, valid_at)? {
                *pending_edges += 1;
                if *pending_edges >= 4096 {
                    if !tracker.add_edges(*pending_edges) {
                        return Ok(None);
                    }
                    *pending_edges = 0;
                    if !tracker.check_time()? {
                        return Ok(None);
                    }
                }
                // `nb.dst` is the original source; must be in the frontier.
                if !in_frontier.seen(nb.dst) {
                    continue;
                }
                // Evaluate the predicate on the forward edge (src=nb.dst -> dst=u).
                // The forward edge slot is not recoverable from the transpose,
                // so `edge_idx` is `u32::MAX`; `needs_edge_identity` predicates
                // are routed to push instead of ever seeing this edge.
                let edge = Neighbor {
                    dst: u,
                    edge_type: nb.edge_type,
                    valid_from: nb.valid_from,
                    valid_to: nb.valid_to,
                    edge_idx: u32::MAX,
                };
                if let Some(p) = predicate {
                    if !p.keep(&edge) {
                        continue;
                    }
                }
                // Admitting through the policy keeps `CyclePolicy` in one
                // place: the pull scan must not decide visibility itself, or
                // a closed walk would be reachable in one direction only.
                if !disc.accept(u, hop) {
                    break;
                }
                if !tracker.add_nodes(1) {
                    return Ok(None);
                }
                next.push(u);
                // `nb.dst` is the original forward source (see the check
                // above), i.e. the parent of `u`. The forward edge slot is not
                // recoverable from the transpose, so this layer records
                // parent ids only.
                if with_parents {
                    parents.push(nb.dst);
                }
                break;
            }
        }
        Ok(Some(Expansion {
            children: next,
            parents,
        }))
    }

    /// Build the transposed (reverse) CSR: every edge `s -> d` becomes `d -> s`
    /// with the same `valid_from` / `valid_to` / `edge_type`. Used by the pull /
    /// direction-optimizing traversal and as a general reverse-index primitive.
    pub fn transpose(&self) -> Result<TemporalCSR> {
        let n = self.dst.len();
        let mut src = Vec::with_capacity(n);
        let mut dst = Vec::with_capacity(n);
        let mut vf = Vec::with_capacity(n);
        let mut vt = Vec::with_capacity(n);
        let mut et = Vec::with_capacity(n);
        for s in 0..self.node_count {
            let (a, b) = self.edge_range(s as u64)?;
            for e in a..b {
                src.push(self.dst[e]);
                dst.push(s as u64);
                vf.push(self.valid_from[e]);
                vt.push(self.valid_to[e]);
                et.push(self.edge_type[e]);
            }
        }
        let mut rev = TemporalCSR::from_arrays(
            &UInt64Array::from(src),
            &UInt64Array::from(dst),
            &TimestampNanosecondArray::from(vf),
            &TimestampNanosecondArray::from(vt),
            &UInt16Array::from(et),
            self.node_count,
        )?;
        // The transposed arrays are the same edges in a different order, so a
        // slot in `rev` is not an edge id: say so instead of returning a number
        // that merely happens to be in range.
        rev.edge_identity = false;
        // The *snapshot* is the same graph, so a candidate set built for it
        // stays valid.
        rev.snapshot_id = self.snapshot_id;
        Ok(rev)
    }

    /// Like [`transpose`], but also reports which **forward** slot each
    /// transposed slot came from.
    ///
    /// A reverse index is a rebuild, so its slots name nothing in the forward
    /// arrays. Anything keyed by forward `edge_idx` — an attribute sidecar, a
    /// provenance record, a citation — therefore cannot be read with a
    /// transposed slot; doing so cites a real but *wrong* edge, which is worse
    /// than refusing. `rev_slot_to_forward_slot[i]` is the map, and it is exact
    /// because the transpose is built in forward-slot order.
    ///
    /// The reverse index stays `edge_identity == false`: the mapping is for
    /// reading attributes about the edge, not for claiming the edge's identity.
    pub fn transpose_with_permutation(&self) -> Result<(TemporalCSR, Vec<u32>)> {
        let n = self.dst.len();
        let mut src = Vec::with_capacity(n);
        let mut dst = Vec::with_capacity(n);
        let mut vf = Vec::with_capacity(n);
        let mut vt = Vec::with_capacity(n);
        let mut et = Vec::with_capacity(n);
        for s in 0..self.node_count {
            let (a, b) = self.edge_range(s as u64)?;
            for e in a..b {
                src.push(self.dst[e]);
                dst.push(s as u64);
                vf.push(self.valid_from[e]);
                vt.push(self.valid_to[e]);
                et.push(self.edge_type[e]);
            }
        }
        // Built from forward-slot order, so the build permutation *is* the map
        // back to the forward edge.
        let (mut rev, rev_slot_to_forward_slot) =
            TemporalCSR::from_edge_columns_permuted(&src, &dst, &vf, &vt, &et, self.node_count)?;
        rev.edge_identity = false;
        rev.snapshot_id = self.snapshot_id;
        Ok((rev, rev_slot_to_forward_slot))
    }
}

/// Iterator over the neighbors of one source that are active at `valid_at`.
///
/// Yielded in `(valid_from, valid_to, dst)` order (the run's sort order).
pub struct Neighbors<'a> {
    csr: &'a TemporalCSR,
    src: usize,
    pos: usize,
    hi: usize,
    valid_at: i64,
    all_active: bool,
}

impl Iterator for Neighbors<'_> {
    type Item = Neighbor;

    #[inline]
    fn next(&mut self) -> Option<Neighbor> {
        while self.pos < self.hi {
            if !self.all_active {
                let chunk = self.csr.chunk_of(self.src, self.pos);
                if self.csr.chunk_max_valid_to[chunk as usize] <= self.valid_at {
                    self.pos = self.csr.chunk_end(self.src, chunk).min(self.hi);
                    continue;
                }
            }
            let e = self.pos;
            self.pos += 1;
            if self.all_active
                || (self.csr.valid_from[e] <= self.valid_at && self.valid_at < self.csr.valid_to[e])
            {
                return Some(Neighbor {
                    dst: self.csr.dst[e],
                    edge_type: self.csr.edge_type[e],
                    valid_from: self.csr.valid_from[e],
                    valid_to: self.csr.valid_to[e],
                    edge_idx: if self.csr.edge_identity {
                        e as u32
                    } else {
                        u32::MAX
                    },
                });
            }
        }
        None
    }
}

impl TemporalGraphIndex for TemporalCSR {
    fn fetch_temporal_neighbors(
        &self,
        src_nodes: &UInt64Array,
        valid_at: i64,
    ) -> Result<RecordBatch> {
        self.neighbors_record_batch(src_nodes, valid_at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::selection::UNBOUND_SNAPSHOT;
    use crate::traversal::{CyclePolicy, TriState, TruncReason};

    fn sample() -> TemporalCSR {
        TemporalCSR::from_arrays(
            &UInt64Array::from(vec![0u64, 0, 1, 1, 2, 3]),
            &UInt64Array::from(vec![1u64, 2, 3, 4, 5, 5]),
            &TimestampNanosecondArray::from(vec![0i64, 50, 0, 100, 0, 150]),
            &TimestampNanosecondArray::from(vec![100i64, 200, 100, 300, 300, 400]),
            &UInt16Array::from(vec![1u16, 1, 2, 2, 1, 3]),
            6,
        )
        .unwrap()
    }

    #[test]
    fn neighbors_sliced_by_time() {
        let csr = sample();
        let at_t0: Vec<u64> = csr.neighbors(0, 0).unwrap().map(|n| n.dst).collect();
        assert_eq!(at_t0, vec![1]);

        let at_t150: Vec<u64> = csr.neighbors(0, 150).unwrap().map(|n| n.dst).collect();
        assert_eq!(at_t150, vec![2]);
    }

    #[test]
    fn half_open_interval_semantics() {
        let csr = sample();
        // valid_to is exclusive: at exactly valid_to the edge is gone.
        assert_eq!(csr.neighbors(3, 399).unwrap().count(), 1); // 3 -> 5 active
        assert_eq!(csr.neighbors(3, 400).unwrap().count(), 0); // 3 -> 5 expired
                                                               // node 0's first edge (0->1, [0,100)) expires at T=100 while 0->2 persists.
        let nbs: Vec<u64> = csr.neighbors(0, 100).unwrap().map(|n| n.dst).collect();
        assert_eq!(nbs, vec![2]);
    }

    #[test]
    fn khop_frontiers() {
        let csr = sample();
        let f = csr.khop(&UInt64Array::from(vec![0u64]), 2, 0).unwrap();
        assert_eq!(f.len(), 2);
        assert_eq!(f[0].values().as_ref(), &[1u64]);
        assert_eq!(f[1].values().as_ref(), &[3u64]);
    }

    #[test]
    fn node_out_of_range_is_error() {
        let csr = sample();
        assert!(csr.neighbors(99, 0).is_err());
    }

    #[test]
    fn degree_and_strategy() {
        let csr = sample();
        assert_eq!(csr.degree(0).unwrap(), 2);
        assert_eq!(csr.degree(3).unwrap(), 1);
        let (_, strategy) = csr.neighbors_planned(0, 0).unwrap();
        assert_eq!(strategy, NeighborStrategy::LinearScan);
    }

    // ---- Property test: adaptive path == linear-scan oracle ----------------

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn range(&mut self, lo: i64, hi: i64) -> i64 {
            lo + (self.next() % ((hi - lo) as u64)) as i64
        }
    }

    fn random_csr(
        nodes: usize,
        edges: usize,
        seed: u64,
    ) -> (TemporalCSR, Vec<(u64, u64, i64, i64)>) {
        let mut rng = Lcg(seed);
        let mut src = Vec::new();
        let mut dst = Vec::new();
        let mut vf = Vec::new();
        let mut vt = Vec::new();
        let mut rows = Vec::new();
        for _ in 0..edges {
            let s = (rng.next() % nodes as u64) as u64;
            let d = (rng.next() % nodes as u64) as u64;
            let a = rng.range(0, 10_000);
            let b = a + rng.range(1, 5_000);
            src.push(s);
            dst.push(d);
            vf.push(a);
            vt.push(b);
            rows.push((s, d, a, b));
        }
        let csr = TemporalCSR::from_arrays(
            &UInt64Array::from(src),
            &UInt64Array::from(dst),
            &TimestampNanosecondArray::from(vf),
            &TimestampNanosecondArray::from(vt),
            &UInt16Array::from(vec![0u16; edges]),
            nodes,
        )
        .unwrap();
        (csr, rows)
    }

    /// Reference: brute-force filter over the original edge rows.
    fn oracle(rows: &[(u64, u64, i64, i64)], src: u64, t: i64) -> Vec<u64> {
        let mut out: Vec<u64> = rows
            .iter()
            .filter(|(s, _, a, b)| *s == src && *a <= t && t < *b)
            .map(|(_, d, _, _)| *d)
            .collect();
        out.sort_unstable();
        out
    }

    #[test]
    fn adaptive_matches_linear_oracle() {
        let (csr, rows) = random_csr(64, 4_000, 0xC0FFEE);
        // Enough edges on some nodes to exercise binary search + zone maps.
        for src in 0..64u64 {
            for &t in &[-1i64, 0, 1, 1_000, 3_000, 5_000, 9_999, 20_000] {
                let mut got: Vec<u64> = csr.neighbors(src, t).unwrap().map(|n| n.dst).collect();
                got.sort_unstable();
                assert_eq!(got, oracle(&rows, src, t), "src={src} t={t}");
            }
        }
    }

    #[test]
    fn binary_search_used_for_high_degree() {
        // 1000 edges all from node 0 -> degree 1000 > LINEAR_SCAN_MAX_DEGREE.
        let mut src = vec![0u64; 1000];
        src.push(1);
        let mut dst: Vec<u64> = (0..1000).collect();
        dst.push(2);
        let mut vf: Vec<i64> = (0..1000).map(|i| i * 10).collect();
        vf.push(0);
        let mut vt: Vec<i64> = (0..1000).map(|i| i * 10 + 5).collect();
        vt.push(100);
        let csr = TemporalCSR::from_arrays(
            &UInt64Array::from(src),
            &UInt64Array::from(dst),
            &TimestampNanosecondArray::from(vf),
            &TimestampNanosecondArray::from(vt),
            &UInt16Array::from(vec![0u16; 1001]),
            3,
        )
        .unwrap();
        assert_eq!(csr.degree(0).unwrap(), 1000);
        let (nbs, strategy) = csr.neighbors_planned(0, 5004).unwrap();
        assert_eq!(strategy, NeighborStrategy::BinarySearchZoneMap);
        // 5000 <= t < 5005 -> exactly one edge (index 500).
        let got: Vec<u64> = nbs.map(|n| n.dst).collect();
        assert_eq!(got, vec![500]);
    }

    #[test]
    fn zone_map_skips_expired_chunks() {
        let (csr, _) = random_csr(8, 5_000, 7);
        assert!(csr.chunk_count() > 0);
        assert!(csr.stats().max_degree > LINEAR_SCAN_MAX_DEGREE);
    }

    // ---- B1-3: bounded traversal ------------------------------------------

    fn cyclic() -> TemporalCSR {
        // 0->1, 1->2, 2->0, 2->3, all active at T=0.
        TemporalCSR::from_arrays(
            &UInt64Array::from(vec![0u64, 1, 2, 2]),
            &UInt64Array::from(vec![1u64, 2, 0, 3]),
            &TimestampNanosecondArray::from(vec![0i64, 0, 0, 0]),
            &TimestampNanosecondArray::from(vec![100i64, 100, 100, 100]),
            &UInt16Array::from(vec![1u16, 1, 1, 2]),
            4,
        )
        .unwrap()
    }

    #[test]
    fn khop_bounded_visits_once() {
        let csr = cyclic();
        let r = csr
            .khop_bounded_ids(
                &UInt64Array::from(vec![0u64]),
                5,
                0,
                &TraversalBudget::unlimited(),
                None,
                None,
            )
            .unwrap();
        let f: Vec<Vec<u64>> = r.frontiers.iter().map(|a| a.values().to_vec()).collect();
        // 0 is never re-emitted (visited bitmap).
        assert_eq!(f, vec![vec![1], vec![2], vec![3]]);
        assert_eq!(r.stats.rows, 3);
    }

    // ---- Opt-in parent tracking -----------------------------------------

    fn parent_opts() -> KhopOpts {
        KhopOpts {
            with_parents: true,
            ..KhopOpts::default()
        }
    }

    fn cycle_opts(cycles: CyclePolicy) -> KhopOpts {
        KhopOpts {
            with_parents: true,
            cycles,
        }
    }

    /// A pure `n`-cycle: `0 -> 1 -> ... -> n-1 -> 0`. No chords, so the only
    /// path of length `n` from node 0 back to node 0 is the ring itself.
    fn ring(n: u64) -> TemporalCSR {
        let k = n as usize;
        let src: Vec<u64> = (0..n).collect();
        let dst: Vec<u64> = (1..=n).map(|i| i % n).collect();
        TemporalCSR::from_arrays(
            &UInt64Array::from(src),
            &UInt64Array::from(dst),
            &TimestampNanosecondArray::from(vec![0i64; k]),
            &TimestampNanosecondArray::from(vec![100i64; k]),
            &UInt16Array::from(vec![1u16; k]),
            k,
        )
        .unwrap()
    }

    fn walk(csr: &TemporalCSR, seed: u64, k: usize, opts: &KhopOpts, mode: DirectionMode) -> KhopResult {
        let sel = Sel::from_ids(UNBOUND_SNAPSHOT, csr.node_count() as u64, [seed]).unwrap();
        let reverse = if mode == DirectionMode::Push {
            None
        } else {
            Some(csr.transpose().unwrap())
        };
        csr.khop_directed_with_opts(
            &sel,
            k,
            0,
            &TraversalBudget::unlimited(),
            None,
            None,
            reverse.as_ref(),
            mode,
            opts,
        )
        .unwrap()
    }

    #[test]
    fn a_closed_walk_is_reachable_only_when_the_policy_allows_it() {
        // The ring each length: the whole point is that the terminal equals
        // the seed, which `Exclude` cannot express.
        for n in [3u64, 4] {
            let csr = ring(n);
            let k = n as usize;

            let included = walk(&csr, 0, k, &cycle_opts(CyclePolicy::Include), DirectionMode::Push);
            let last = included.frontiers.last().expect("k hops walked").values();
            assert_eq!(
                last.as_ref(),
                &[0u64],
                "ring{n} at k={k} must land back on the seed"
            );
            assert_eq!(included.parents.len(), k, "every layer keeps its parent");
            assert!(included.complete(), "nothing truncated the walk");
            assert_eq!(included.unreachable_reason, None, "the ring was reached");

            let excluded = walk(&csr, 0, k, &cycle_opts(CyclePolicy::Exclude), DirectionMode::Push);
            assert_eq!(excluded.frontiers.len(), k - 1, "the closing hop is dropped");
            assert!(
                excluded.complete(),
                "dropping a cycle is not a truncation: the walk finished"
            );
            assert_eq!(
                excluded.unreachable_reason,
                Some(UnreachableReason::CycleExcluded { at_hop: k }),
                "ring{n}: an empty frontier here is the policy, not the graph"
            );
        }
    }

    #[test]
    fn running_out_of_graph_is_reported_as_depth_exhausted_not_as_a_cycle() {
        let csr = ring(3);
        for mode in [DirectionMode::Push, DirectionMode::Pull, DirectionMode::Auto] {
            let r = walk(&csr, 0, 5, &cycle_opts(CyclePolicy::Include), mode);
            assert!(r.complete(), "{mode:?}");
            assert_eq!(
                r.unreachable_reason,
                Some(UnreachableReason::DepthExhausted { at_hop: 4 }),
                "{mode:?}: hop 4 has nowhere to go, and that is not a cycle"
            );
            assert!(r.reached() > 0, "{mode:?}");
        }
    }

    #[test]
    fn pull_and_push_agree_on_the_cycle_policy() {
        // A policy that only one direction honours would make a ring visible
        // to `DirectionMode::Push` and invisible to `Pull` — a wrong answer
        // that depends on an optimisation flag.
        let csr = ring(3);
        let pushed = walk(&csr, 0, 3, &cycle_opts(CyclePolicy::Include), DirectionMode::Push);
        let pulled = walk(&csr, 0, 3, &cycle_opts(CyclePolicy::Include), DirectionMode::Pull);
        assert_eq!(layers(&pushed), layers(&pulled));
        assert_eq!(pushed.parents, pulled.parents);
    }

    #[test]
    fn the_exclude_default_still_never_re_emits_a_seed() {
        // The historical contract, restated as a test because the policy field
        // is new: a default walk must behave exactly as it did before.
        let csr = ring(3);
        let r = csr
            .khop_bounded_ids(
                &UInt64Array::from(vec![0u64]),
                3,
                0,
                &TraversalBudget::unlimited(),
                None,
                None,
            )
            .unwrap();
        assert_eq!(layers(&r), vec![vec![1], vec![2]]);
        assert_eq!(KhopOpts::default().cycles, CyclePolicy::Exclude);
    }

    #[test]
    fn a_truncated_walk_does_not_claim_an_unreachable_reason() {
        // Truncation already says why the frontiers stop. Reporting both would
        // let a caller "handle" a budget cap as if the graph were empty.
        let csr = ring(6);
        let sel = Sel::from_ids(UNBOUND_SNAPSHOT, 6, [0u64]).unwrap();
        let r = csr
            .khop_directed_with_opts(
                &sel,
                6,
                0,
                &TraversalBudget::unlimited().with_max_edges(4),
                None,
                None,
                None,
                DirectionMode::Push,
                &cycle_opts(CyclePolicy::Include),
            )
            .unwrap();
        assert!(r.truncation.is_some(), "the edge cap tripped");
        assert_eq!(r.unreachable_reason, None);
        assert!(!r.complete());
    }

    fn layers(r: &KhopResult) -> Vec<Vec<u64>> {
        r.frontiers.iter().map(|a| a.values().to_vec()).collect()
    }

    fn assert_aligned(r: &KhopResult) {
        assert_eq!(
            r.parents.len(),
            r.frontiers.len(),
            "exactly one parent layer per frontier"
        );
        for (i, (p, f)) in r.parents.iter().zip(&r.frontiers).enumerate() {
            assert_eq!(p.len(), f.len(), "layer {i} is misaligned");
        }
    }

    /// 0 -> {1,2}; 1 -> {3,9}; 2 -> {4,9}; 3 -> 5; 4 -> 6; 9 -> 7.
    /// Child 9 has two parents in its layer, so dedup must be exercised.
    fn diamond() -> TemporalCSR {
        TemporalCSR::from_arrays(
            &UInt64Array::from(vec![0u64, 0, 1, 1, 2, 2, 3, 4, 9]),
            &UInt64Array::from(vec![2u64, 1, 9, 3, 9, 4, 5, 6, 7]),
            &TimestampNanosecondArray::from(vec![0i64; 9]),
            &TimestampNanosecondArray::from(vec![100i64; 9]),
            &UInt16Array::from(vec![1u16; 9]),
            10,
        )
        .unwrap()
    }

    /// Every reported parent sits in the preceding layer (or the seed set)
    /// and names a real edge into its child -- i.e. no path is broken.
    fn assert_paths(csr: &TemporalCSR, seeds: &[u64], r: &KhopResult) {
        assert_aligned(r);
        for (hop, layer) in r.parents.iter().enumerate() {
            for (j, &parent) in layer.iter().enumerate() {
                let child = r.frontiers[hop].value(j);
                let prior: Vec<u64> = if hop == 0 {
                    seeds.to_vec()
                } else {
                    r.frontiers[hop - 1].values().to_vec()
                };
                assert!(
                    prior.contains(&parent),
                    "hop {hop}: parent {parent} of {child} not in {prior:?}"
                );
                assert!(
                    csr.neighbors(parent, 0).unwrap().any(|nb| nb.dst == child),
                    "hop {hop}: no edge {parent} -> {child}"
                );
            }
        }
    }

    #[test]
    fn khop_parents_reconstruct_three_hop_paths() {
        let csr = diamond();
        let seeds = Sel::from_ids(UNBOUND_SNAPSHOT, csr.node_count() as u64, [0u64]).unwrap();
        let r = csr
            .khop_bounded_with_opts(
                &seeds,
                3,
                0,
                &TraversalBudget::unlimited(),
                None,
                None,
                &parent_opts(),
            )
            .unwrap();

        assert_eq!(layers(&r), vec![vec![1, 2], vec![3, 4, 9], vec![5, 6, 7]]);
        // Child 9 is found from 1 before 2; the first discoverer's parent is
        // the one that survives the sort + dedup of the expansion.
        assert_eq!(r.parents, vec![vec![0, 0], vec![1, 2, 1], vec![3, 4, 9]]);
        assert_paths(&csr, &[0], &r);
    }

    #[test]
    fn khop_parents_push_pull_and_auto_agree() {
        let csr = cyclic();
        let rev = csr.transpose().unwrap();
        let seeds = Sel::from_ids(UNBOUND_SNAPSHOT, csr.node_count() as u64, [0u64]).unwrap();
        let run = |mode| {
            csr.khop_directed_with_opts(
                &seeds,
                3,
                0,
                &TraversalBudget::unlimited(),
                None,
                None,
                Some(&rev),
                mode,
                &parent_opts(),
            )
            .unwrap()
        };
        let push = run(DirectionMode::Push);
        let pull = run(DirectionMode::Pull);
        let auto = run(DirectionMode::Auto);

        for r in [&push, &pull, &auto] {
            assert_paths(&csr, &[0], r);
        }
        // Here every child has a single predecessor in its layer, so all
        // three directions must name exactly the same parent.
        assert_eq!(push.parents, vec![vec![0], vec![1], vec![2]]);
        assert_eq!(pull.parents, push.parents);
        assert_eq!(auto.parents, push.parents);
        assert_eq!(layers(&pull), layers(&push));
        assert_eq!(layers(&auto), layers(&push));

        // With a diamond, push and pull may pick different first discoverers;
        // whichever they pick must still be a genuine predecessor.
        let d = diamond();
        let drev = d.transpose().unwrap();
        for mode in [
            DirectionMode::Push,
            DirectionMode::Pull,
            DirectionMode::Auto,
        ] {
            let r = d
                .khop_directed_with_opts(
                    &seeds,
                    3,
                    0,
                    &TraversalBudget::unlimited(),
                    None,
                    None,
                    Some(&drev),
                    mode,
                    &parent_opts(),
                )
                .unwrap();
            assert_paths(&d, &[0], &r);
        }
    }

    #[test]
    fn khop_parents_opt_out_preserves_legacy_behaviour() {
        let csr = cyclic();
        let seeds = Sel::from_ids(UNBOUND_SNAPSHOT, csr.node_count() as u64, [0u64]).unwrap();
        let plain = csr
            .khop_bounded(&seeds, 3, 0, &TraversalBudget::unlimited(), None, None)
            .unwrap();
        let opted = csr
            .khop_bounded_with_opts(
                &seeds,
                3,
                0,
                &TraversalBudget::unlimited(),
                None,
                None,
                &KhopOpts::default(),
            )
            .unwrap();
        assert!(plain.parents.is_empty());
        assert!(opted.parents.is_empty());
        assert_eq!(layers(&plain), layers(&opted));
        assert_eq!(plain.stats.hops, opted.stats.hops);
        assert_eq!(plain.reached(), opted.reached());
        assert_eq!(plain.tri_state(), opted.tri_state());

        let ids = csr
            .khop_bounded_ids(
                &UInt64Array::from(vec![0u64]),
                3,
                0,
                &TraversalBudget::unlimited(),
                None,
                None,
            )
            .unwrap();
        assert!(ids.parents.is_empty());
        assert_eq!(layers(&ids), layers(&plain));

        let rev = csr.transpose().unwrap();
        let directed = csr
            .khop_directed(
                &seeds,
                3,
                0,
                &TraversalBudget::unlimited(),
                None,
                None,
                Some(&rev),
                DirectionMode::Pull,
            )
            .unwrap();
        assert!(directed.parents.is_empty());
        assert_eq!(layers(&directed), layers(&plain));
    }

    #[test]
    fn khop_parents_boundaries_stay_aligned() {
        let csr = cyclic();
        let opts = parent_opts();

        let empty =
            Sel::from_ids(UNBOUND_SNAPSHOT, csr.node_count() as u64, Vec::<u64>::new()).unwrap();
        let none = csr
            .khop_bounded_with_opts(
                &empty,
                3,
                0,
                &TraversalBudget::unlimited(),
                None,
                None,
                &opts,
            )
            .unwrap();
        assert_aligned(&none);
        assert!(none.frontiers.is_empty());
        assert!(none.parents.is_empty());

        let seeds = Sel::from_ids(UNBOUND_SNAPSHOT, csr.node_count() as u64, [0u64]).unwrap();
        let one = csr
            .khop_bounded_with_opts(
                &seeds,
                1,
                0,
                &TraversalBudget::unlimited(),
                None,
                None,
                &opts,
            )
            .unwrap();
        assert_paths(&csr, &[0], &one);
        assert_eq!(one.parents, vec![vec![0]]);

        let capped = csr
            .khop_bounded_with_opts(
                &seeds,
                3,
                0,
                &TraversalBudget::unlimited().with_max_hops(1),
                None,
                None,
                &opts,
            )
            .unwrap();
        assert_paths(&csr, &[0], &capped);
        assert!(capped.truncation.is_some());
        assert_eq!(capped.tri_state(), TriState::Incomplete);

        // A cap tripping inside the expansion must not leave a dangling layer.
        let src = vec![0u64; 100];
        let dst: Vec<u64> = (1..=100).collect();
        let wide = TemporalCSR::from_arrays(
            &UInt64Array::from(src),
            &UInt64Array::from(dst),
            &TimestampNanosecondArray::from(vec![0i64; 100]),
            &TimestampNanosecondArray::from(vec![100i64; 100]),
            &UInt16Array::from(vec![0u16; 100]),
            101,
        )
        .unwrap();
        let wide_seeds = Sel::from_ids(UNBOUND_SNAPSHOT, 101, [0u64]).unwrap();
        let cut = wide
            .khop_bounded_with_opts(
                &wide_seeds,
                1,
                0,
                &TraversalBudget::unlimited().with_max_edges(5),
                None,
                None,
                &opts,
            )
            .unwrap();
        assert_aligned(&cut);
        assert!(cut.truncation.is_some());
    }

    #[test]
    fn khop_bounded_is_deterministic() {
        let (csr, _) = random_csr(32, 2_000, 99);
        let seeds = UInt64Array::from(vec![0u64, 1, 2, 3]);
        let run = || {
            csr.khop_bounded_ids(&seeds, 4, 5_000, &TraversalBudget::unlimited(), None, None)
                .unwrap()
                .frontiers
                .iter()
                .map(|a| a.values().to_vec())
                .collect::<Vec<_>>()
        };
        let a = run();
        let b = run();
        assert_eq!(a, b);
        // Every frontier is sorted + unique.
        for f in &a {
            let mut s = f.clone();
            s.sort_unstable();
            s.dedup();
            assert_eq!(&s, f);
        }
    }

    #[test]
    fn khop_bounded_enforces_edge_budget() {
        // Node 0 has degree 100; max_edges=5 must trip during the scan.
        let src = vec![0u64; 100];
        let dst: Vec<u64> = (1..=100).collect();
        let csr = TemporalCSR::from_arrays(
            &UInt64Array::from(src),
            &UInt64Array::from(dst),
            &TimestampNanosecondArray::from(vec![0i64; 100]),
            &TimestampNanosecondArray::from(vec![100i64; 100]),
            &UInt16Array::from(vec![0u16; 100]),
            101,
        )
        .unwrap();
        // M1: an exceeded edge budget is reported on the result, not raised.
        // The partial frontiers survive so the caller can tell "no path" from
        // "did not finish".
        let r = csr
            .khop_bounded_ids(
                &UInt64Array::from(vec![0u64]),
                1,
                0,
                &TraversalBudget::unlimited().with_max_edges(5),
                None,
                None,
            )
            .unwrap();
        let tr = r.truncation.as_ref().expect("edge cap must be reported");
        assert_eq!(tr.reason, TruncReason::Edges);
        assert_eq!(tr.hop, 1);
        assert_eq!(tr.limit, 5);
        assert!(r.frontiers.is_empty());
        assert_eq!(r.tri_state(), TriState::Incomplete);
    }

    #[test]
    fn khop_budget_keeps_completed_hops() {
        // Two-hop chain 0->1->2 with a frontier cap that trips on hop 2 only:
        // hop 1 must survive in the result.
        let csr = TemporalCSR::from_arrays(
            &UInt64Array::from(vec![0u64, 1]),
            &UInt64Array::from(vec![1u64, 2]),
            &TimestampNanosecondArray::from(vec![0i64, 0]),
            &TimestampNanosecondArray::from(vec![100i64, 100]),
            &UInt16Array::from(vec![0u16, 0]),
            3,
        )
        .unwrap();
        let r = csr
            .khop_bounded_ids(
                &UInt64Array::from(vec![0u64]),
                2,
                0,
                &TraversalBudget::unlimited().with_max_edges(1),
                None,
                None,
            )
            .unwrap();
        assert_eq!(r.frontiers.len(), 1);
        assert_eq!(r.frontiers[0].values().as_ref(), &[1u64]);
        assert_eq!(
            r.truncation.as_ref().map(|t| t.reason),
            Some(TruncReason::Edges)
        );
        assert_eq!(r.tri_state(), TriState::Incomplete);
    }

    #[test]
    fn khop_bounded_predicate_narrows() {
        let csr = cyclic();
        // Only edge_type == 2 (2 -> 3) may be traversed.
        let pred = |nb: &Neighbor| nb.edge_type == 2;
        let pred: &dyn EdgePredicate = &pred;
        let r = csr
            .khop_bounded_ids(
                &UInt64Array::from(vec![2u64]),
                1,
                0,
                &TraversalBudget::unlimited(),
                Some(pred),
                None,
            )
            .unwrap();
        assert_eq!(r.frontiers[0].values().as_ref(), &[3u64]);
    }

    #[test]
    fn khop_bounded_cancel() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;
        let csr = cyclic();
        let token = Arc::new(AtomicBool::new(true));
        assert!(matches!(
            csr.khop_bounded_ids(
                &UInt64Array::from(vec![0u64]),
                2,
                0,
                &TraversalBudget::unlimited(),
                None,
                Some(&token),
            ),
            Err(GtvError::Cancelled)
        ));
    }

    #[test]
    fn khop_bounded_high_degree_guard() {
        // Node 0 has degree 100.
        let src = vec![0u64; 100];
        let dst: Vec<u64> = (1..=100).collect();
        let vf = vec![0i64; 100];
        let vt = vec![100i64; 100];
        let csr = TemporalCSR::from_arrays(
            &UInt64Array::from(src),
            &UInt64Array::from(dst),
            &TimestampNanosecondArray::from(vf),
            &TimestampNanosecondArray::from(vt),
            &UInt16Array::from(vec![0u16; 100]),
            101,
        )
        .unwrap();
        let err = csr
            .khop_bounded_ids(
                &UInt64Array::from(vec![0u64]),
                1,
                0,
                &TraversalBudget::unlimited().with_max_degree(1),
                None,
                None,
            )
            .unwrap_err();
        assert!(matches!(err, GtvError::HighDegreeNode { .. }));
    }

    // ---- B1-3b: direction-optimizing BFS ----------------------------------

    #[test]
    fn transpose_reverses_edges() {
        let csr = cyclic();
        let rev = csr.transpose().unwrap();
        // 0 -> 1 exists in the forward graph, so 1 -> 0 exists in the reverse.
        let fwd: Vec<u64> = csr.neighbors(0, 0).unwrap().map(|n| n.dst).collect();
        assert_eq!(fwd, vec![1]);
        let back: Vec<u64> = rev.neighbors(1, 0).unwrap().map(|n| n.dst).collect();
        assert_eq!(back, vec![0]);
    }

    #[test]
    fn pull_and_auto_match_push() {
        let (csr, _) = random_csr(64, 4_000, 0xBEEF);
        let rev = csr.transpose().unwrap();
        let seeds = UInt64Array::from(vec![0u64, 1, 2, 3, 4, 5]);
        let budget = TraversalBudget::unlimited();
        let push = csr
            .khop_directed_ids(
                &seeds,
                4,
                5_000,
                &budget,
                None,
                None,
                None,
                DirectionMode::Push,
            )
            .unwrap();
        let pull = csr
            .khop_directed_ids(
                &seeds,
                4,
                5_000,
                &budget,
                None,
                None,
                Some(&rev),
                DirectionMode::Pull,
            )
            .unwrap();
        let auto = csr
            .khop_directed_ids(
                &seeds,
                4,
                5_000,
                &budget,
                None,
                None,
                Some(&rev),
                DirectionMode::Auto,
            )
            .unwrap();
        let fronts = |r: &KhopResult| -> Vec<Vec<u64>> {
            r.frontiers.iter().map(|a| a.values().to_vec()).collect()
        };
        assert_eq!(fronts(&push), fronts(&pull));
        assert_eq!(fronts(&push), fronts(&auto));
    }

    #[test]
    fn pull_honours_predicate_on_forward_edge() {
        // 2 -> 3 has edge_type 2; reverse pull from seed 2 must respect it.
        let csr = cyclic();
        let rev = csr.transpose().unwrap();
        let pred = |nb: &Neighbor| nb.edge_type == 2;
        let pred: &dyn EdgePredicate = &pred;
        let r = csr
            .khop_directed_ids(
                &UInt64Array::from(vec![2u64]),
                1,
                0,
                &TraversalBudget::unlimited(),
                Some(pred),
                None,
                Some(&rev),
                DirectionMode::Pull,
            )
            .unwrap();
        assert_eq!(r.frontiers[0].values().as_ref(), &[3u64]);
    }

    #[test]
    fn pull_requires_reverse() {
        let csr = cyclic();
        let err = csr
            .khop_directed_ids(
                &UInt64Array::from(vec![0u64]),
                2,
                0,
                &TraversalBudget::unlimited(),
                None,
                None,
                None,
                DirectionMode::Pull,
            )
            .unwrap_err();
        assert!(matches!(err, GtvError::InvalidArgument(_)));
    }

    // ---- M1: edge identity on the neighbor path --------------------------

    #[test]
    fn neighbor_edge_idx_addresses_the_same_edge() {
        let csr = sample();
        // 0 has two out-edges: ->1 [0,100), ->2 [50,200). At T=50 both are
        // live, so the check covers a multi-edge run rather than a singleton.
        let nbs: Vec<Neighbor> = csr.neighbors(0, 50).unwrap().collect();
        assert_eq!(nbs.len(), 2);
        let (dst, vf, vt, et) = csr.edge_slices(0).unwrap();
        for nb in &nbs {
            let i = nb.edge_idx().expect("forward iteration always has a slot") as usize;
            assert!(i < dst.len());
            // The slot must name *this* edge, not merely an edge of the same
            // source: every column has to agree.
            assert_eq!(dst[i], nb.dst);
            assert_eq!(vf[i], nb.valid_from);
            assert_eq!(vt[i], nb.valid_to);
            assert_eq!(et[i], nb.edge_type);
        }
        // Slots are strictly increasing in iteration order, which is what makes
        // them usable as a stable sort key for evidence ordering.
        let idx: Vec<u32> = nbs.iter().filter_map(|n| n.edge_idx()).collect();
        assert!(idx.windows(2).all(|w| w[0] < w[1]), "{idx:?}");
    }

    #[test]
    fn pull_path_reports_unknown_edge_idx() {
        let csr = cyclic();
        let rev = csr.transpose().unwrap();
        let nb: Vec<Neighbor> = rev.neighbors(1, 0).unwrap().collect();
        assert_eq!(nb[0].dst, 0);
        // The transpose stores its own slots; the forward slot is not
        // recoverable, so it must report "unknown" instead of a wrong number.
        assert_eq!(nb[0].edge_idx(), None);
    }

    #[test]
    fn hop_cap_that_cuts_the_requested_depth_is_reported() {
        let csr = cyclic();
        let seeds = Sel::from_ids(UNBOUND_SNAPSHOT, csr.node_count() as u64, [0u64]).unwrap();

        // Ask for 3 hops with a 1-hop cap: the walk stops with a live frontier,
        // so the answer is partial and must not look like a complete result.
        let r = csr
            .khop_bounded(
                &seeds,
                3,
                0,
                &TraversalBudget::unlimited().with_max_hops(1),
                None,
                None,
            )
            .unwrap();
        let t = r.truncation.as_ref().expect("hop cap must be reported");
        assert_eq!(t.reason, TruncReason::Hops);
        assert_eq!(r.tri_state(), TriState::Incomplete);

        // Same request without the cap: two frontiers, and complete.
        let full = csr
            .khop_bounded(&seeds, 3, 0, &TraversalBudget::unlimited(), None, None)
            .unwrap();
        assert!(full.is_complete());
        assert!(full.frontiers.len() > r.frontiers.len());
    }

    #[test]
    fn khop_rejects_selection_from_another_snapshot() {
        let csr = cyclic().with_snapshot_id(41);
        let stale = Sel::from_ids(42, csr.node_count() as u64, [0u64]).unwrap();
        let err = csr
            .khop_bounded(&stale, 2, 0, &TraversalBudget::unlimited(), None, None)
            .unwrap_err();
        assert!(matches!(
            err,
            GtvError::SnapshotMismatch {
                expected: 42,
                got: 41
            }
        ));

        // The right snapshot (or an unbound set) goes through.
        let fresh = Sel::from_ids(41, csr.node_count() as u64, [0u64]).unwrap();
        assert!(csr
            .khop_bounded(&fresh, 2, 0, &TraversalBudget::unlimited(), None, None)
            .is_ok());
        let unbound = Sel::from_ids(UNBOUND_SNAPSHOT, csr.node_count() as u64, [0u64]).unwrap();
        assert!(csr
            .khop_bounded(&unbound, 2, 0, &TraversalBudget::unlimited(), None, None)
            .is_ok());
    }

    #[test]
    fn khop_seeds_from_a_selection_skip_non_members() {
        let csr = cyclic();
        let all: Vec<u64> = csr
            .khop_bounded_ids(
                &UInt64Array::from(vec![0u64]),
                3,
                0,
                &TraversalBudget::unlimited(),
                None,
                None,
            )
            .unwrap()
            .frontiers
            .iter()
            .flat_map(|f| f.values().iter().copied().collect::<Vec<_>>())
            .collect();
        // Hop-1 set becomes the seed set: same reachable nodes, one fewer hop.
        let hop1 = Sel::from_ids(UNBOUND_SNAPSHOT, csr.node_count() as u64, all.clone()).unwrap();
        let again = csr
            .khop_bounded(&hop1, 1, 0, &TraversalBudget::unlimited(), None, None)
            .unwrap();
        assert!(!again.frontiers.is_empty());
        assert!(again.is_complete());
    }

    #[test]
    fn provenance_sidecar_roundtrips_and_rejects_bad_length() {
        use crate::receipt::EdgeRef;

        let csr = TemporalCSR::from_edge_columns(
            &[0, 0, 1],
            &[1, 2, 0],
            &[10, 20, 30],
            &[100, 200, 300],
            &[0, 0, 0],
            3,
        )
        .unwrap();
        assert!(!csr.has_origins());
        // Without a sidecar, a graph that owns its rows falls back to
        // (segment 0, slot) — the single-segment identity.
        assert_eq!(csr.origin_of(1), Some(EdgeRef::new(0, 1)));
        assert_eq!(csr.origin_of(99), None);

        let origins = vec![EdgeRef::new(7, 0), EdgeRef::new(7, 1), EdgeRef::UNRESOLVED];
        let with = csr.clone().with_origins(origins.clone()).unwrap();
        assert!(with.has_origins());
        assert_eq!(with.origin_of(0), Some(EdgeRef::new(7, 0)));
        assert_eq!(with.origin_of(1), Some(EdgeRef::new(7, 1)));
        // An unresolved source is refused, not cited at a plausible row.
        assert_eq!(with.origin_of(2), None);

        // A transpose re-sorts slots and has no identity; without a sidecar it
        // must refuse to name a physical row.
        let rev = with.transpose().unwrap();
        assert!(!rev.has_origins());
        assert_eq!(rev.origin_of(0), None);

        // The sidecar length is part of the contract.
        assert!(csr.clone().with_origins(vec![EdgeRef::new(0, 0)]).is_err());
    }

    #[test]
    fn permutation_maps_each_slot_back_to_its_input_row() {
        // Deliberately unsorted input, with a unique amount per row.
        let src = [2u64, 0, 1, 0];
        let dst = [3u64, 5, 4, 1];
        let vf = [70i64, 10, 40, 20];
        let vt = [80i64, 110, 140, 120];
        let et = [0u16, 0, 0, 0];
        let amounts = [20.0f64, 10.0, 40.0, 30.0];

        let (csr, slot_to_input) =
            TemporalCSR::from_edge_columns_permuted(&src, &dst, &vf, &vt, &et, 6).unwrap();

        // A permutation, not a copy: every input row appears exactly once.
        let mut seen = slot_to_input.clone();
        seen.sort_unstable();
        assert_eq!(seen, vec![0, 1, 2, 3]);
        // Sorted by src: rows 1 and 3 (src 0, by valid_from), then 2, then 0.
        assert_eq!(slot_to_input, vec![1, 3, 2, 0]);
        assert_ne!(
            slot_to_input,
            vec![0, 1, 2, 3],
            "aligned-by-position only works by luck; this input proves it"
        );

        // Slot i now holds the row named by slot_to_input[i]. Without this map,
        // a sidecar supplied in input order would attach the wrong amount.
        let cols = csr.columns();
        for (slot, &input) in slot_to_input.iter().enumerate() {
            assert_eq!(cols.dst[slot], dst[input as usize], "dst at slot {slot}");
            assert_eq!(
                cols.valid_from[slot], vf[input as usize],
                "vf at slot {slot}"
            );
            assert_eq!(cols.valid_to[slot], vt[input as usize], "vt at slot {slot}");
        }
        let slot_amounts: Vec<f64> = slot_to_input.iter().map(|&i| amounts[i as usize]).collect();
        assert_eq!(slot_amounts, vec![10.0, 30.0, 40.0, 20.0]);

        // The plain constructor produces the identical index, so the map is a
        // reporting side-channel, not a different build.
        let plain = TemporalCSR::from_edge_columns(&src, &dst, &vf, &vt, &et, 6).unwrap();
        assert_eq!(plain.columns().dst, cols.dst);
        assert_eq!(plain.columns().offsets, cols.offsets);
    }

    #[test]
    fn a_transposed_slot_can_be_traced_back_to_its_forward_edge() {
        // 0->1, 0->2, 1->3. The reverse index of 2 and 3 has one edge each.
        let fwd = TemporalCSR::from_edge_columns(
            &[0, 0, 1],
            &[1, 2, 3],
            &[10, 20, 30],
            &[100, 200, 300],
            &[0, 0, 0],
            4,
        )
        .unwrap();

        let (rev, rev_to_fwd) = fwd.transpose_with_permutation().unwrap();
        assert_eq!(rev_to_fwd.len(), 3);
        let mut seen = rev_to_fwd.clone();
        seen.sort_unstable();
        assert_eq!(seen, vec![0, 1, 2], "every forward edge appears once");

        // A transposed slot is still not an edge identity...
        assert!(!rev.has_origins());
        // ...but it now names the forward edge, so an amount sidecar keyed by
        // `edge_idx` can be read for an incoming edge.
        let fc = fwd.columns();
        let rc = rev.columns();
        for (rev_slot, &fwd_slot) in rev_to_fwd.iter().enumerate() {
            let fi = fwd_slot as usize;
            assert_eq!(rc.dst[rev_slot], run_start(&fwd, fi), "rev dst is fwd src");
            assert_eq!(rc.valid_from[rev_slot], fc.valid_from[fi]);
            assert_eq!(rc.valid_to[rev_slot], fc.valid_to[fi]);
            assert_eq!(rc.edge_type[rev_slot], fc.edge_type[fi]);
        }

        // Plain transpose is the same index, without the map.
        let plain = fwd.transpose().unwrap();
        assert_eq!(plain.columns().dst, rc.dst);
        assert_eq!(plain.columns().offsets, rc.offsets);
    }

    /// The source node owning `slot`, recovered from the offsets (a CSR has no
    /// explicit src column).
    fn run_start(csr: &TemporalCSR, slot: usize) -> u64 {
        let offsets = csr.columns().offsets;
        let (mut lo, mut hi) = (0usize, csr.node_count());
        while lo < hi {
            let mid = (lo + hi) / 2;
            if offsets[mid + 1] as usize <= slot {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo as u64
    }
}
