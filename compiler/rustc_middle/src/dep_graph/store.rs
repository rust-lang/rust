//! Experimental base + delta storage for the dep graph (`-Zincremental-dep-graph-delta`, on top of
//! the push mode `-Zincremental-push-dep-graph`).
//!
//! * `dep-graph.base` holds a complete graph in its in-memory layout, so loading it is an mmap.
//!   It also holds the reverse edges, and is shared by sessions through hard links. It is never
//!   modified: the mapping is private, and the delta is applied on top of it in memory. The
//!   sections that can grow have a sparse tail, so that nodes added by the delta are contiguous
//!   with the nodes of the base.
//! * `dep-graph.bin` holds the nodes that were added or changed since the base was written, and
//!   the indices of the nodes that were dropped.
//!
//! The reference count of a node is the length of its list of dependents. For the base it is
//! implied by the reverse edge offsets; `count_delta` holds the difference caused by the delta.

use std::fs::File;
use std::io::{self, Seek, SeekFrom, Write};
use std::mem::size_of;
use std::ops::Range;
use std::path::{Path, PathBuf};

use rustc_data_structures::fingerprint::PackedFingerprint;
use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_data_structures::memmap::MmapMut;
use rustc_index::IndexSlice;

use super::serialized::{EdgeHeader, SerializedDepGraph, SerializedDepNodeIndex, fingerprint_hash};
use super::{DepKind, DepNode};
use crate::dep_graph::graph::push_dg_enabled;

pub(super) fn delta_enabled() -> bool {
    // The space reserved for the delta is too large for the address space of 32-bit hosts.
    cfg!(target_pointer_width = "64")
        && push_dg_enabled()
        && rustc_data_structures::incr_experiments::dep_graph_delta()
}

/// Where the files of the current session go.
#[derive(Clone)]
pub struct StoreConfig {
    pub dep_graph_path: PathBuf,
    pub base_path: PathBuf,
    /// Length of the header in front of the base id in `dep-graph.bin`.
    pub header_len: usize,
}

const MAGIC: u64 = u64::from_le_bytes(*b"DGBASE02");
const PAGE: usize = 4096;
const INDEX_SLACK: usize = 4 << 20;
const EDGE_SLACK: usize = 512 << 20;
/// Normally a new base is only written when the user asks for it. This keeps the delta below what
/// is reserved for it (`EDGE_SLACK`).
const MAX_DELTA_BYTES: usize = 256 << 20;

const _: () = assert!(size_of::<DepNode>() == 18);
const _: () = assert!(size_of::<EdgeHeader>() == 16);

#[derive(Default)]
pub(super) struct DepGraphStore {
    pub(super) base_id: u64,
    base_len: usize,
    rev_offsets: &'static [u32],
    rev: &'static [u32],
    base_roots: &'static [u32],
    /// Hash tables with open addressing that find the nodes of the base by kind and key: the
    /// index plus one, or zero. `slot_ranges` has the start and the length of each kind.
    slots: &'static [u32],
    slot_ranges: &'static [[u32; 2]],
    /// Dependents added by the delta.
    rev_extra: FxHashMap<u32, Vec<u32>>,
    pub(super) count_delta: FxHashMap<u32, i32>,
    /// Nodes of the base whose edges were replaced by the delta. They may still be listed as
    /// dependents of nodes they no longer depend on.
    replaced: FxHashSet<u32>,
    pub(super) extra_by_kind: Vec<Vec<SerializedDepNodeIndex>>,
    extra_roots: Vec<u32>,
    pub(super) dropped: Vec<u32>,
    pub(super) delta_records: Vec<u8>,
    /// The node and the range in `delta_records` of every record.
    pub(super) records: Vec<(u32, Range<usize>)>,
}

/// The mutable (copy-on-write) sections of a mapped base.
pub(super) struct BaseSections {
    pub(super) nodes: &'static mut [DepNode],
    pub(super) value_fingerprints: &'static mut [rustc_data_structures::fingerprint::Fingerprint],
    pub(super) edge_headers: &'static mut [EdgeHeader],
    pub(super) edge_data: &'static mut [u8],
    pub(super) edge_data_len: usize,
    pub(super) nodes_by_kind: &'static [Option<SerializedDepNodeIndex>],
    pub(super) kinds: &'static [[u32; 2]],
    pub(super) node_count: usize,
}

/// Where the search for a key starts in a hash table of this length.
#[inline]
fn first_slot(key: PackedFingerprint, len: usize) -> usize {
    // The sum of the halves of some fingerprints is not random in the high bits.
    let hash = fingerprint_hash(key).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    ((u128::from(hash) * len as u128) >> 64) as usize
}

fn build_slots(
    nodes: &IndexSlice<SerializedDepNodeIndex, DepNode>,
    nodes_by_kind: &[Option<SerializedDepNodeIndex>],
    kinds: &[[u32; 2]],
) -> (Vec<u32>, Vec<[u32; 2]>) {
    let slot_count = |len: u32| if len == 0 { 0 } else { len + len / 2 + 1 };
    let mut start = 0;
    let ranges: Vec<[u32; 2]> = kinds
        .iter()
        .map(|&[_, len]| {
            let range = [start, slot_count(len)];
            start += range[1];
            range
        })
        .collect();
    let mut slots = vec![0u32; start as usize];
    for (&[first, len], &[start, slot_count]) in kinds.iter().zip(&ranges) {
        let slots = &mut slots[start as usize..][..slot_count as usize];
        for index in nodes_by_kind[first as usize..][..len as usize].iter().flatten() {
            let mut slot = first_slot(nodes[*index].key_fingerprint, slots.len());
            while slots[slot] != 0 {
                slot = if slot + 1 == slots.len() { 0 } else { slot + 1 };
            }
            slots[slot] = index.as_u32() + 1;
        }
    }
    (slots, ranges)
}

impl DepGraphStore {
    /// Finds a node of the base.
    #[inline]
    pub(super) fn find(
        &self,
        nodes: &IndexSlice<SerializedDepNodeIndex, DepNode>,
        node: &DepNode,
    ) -> Option<SerializedDepNodeIndex> {
        let &[start, len] = self.slot_ranges.get(node.kind.as_usize())?;
        if len == 0 {
            return None;
        }
        let slots = &self.slots[start as usize..][..len as usize];
        let mut slot = first_slot(node.key_fingerprint, slots.len());
        while slots[slot] != 0 {
            let index = SerializedDepNodeIndex::from_u32(slots[slot] - 1);
            // The delta can drop nodes.
            if nodes[index] == *node {
                return Some(index);
            }
            slot = if slot + 1 == slots.len() { 0 } else { slot + 1 };
        }
        None
    }

    pub(super) fn needs_compaction(&self, index_space_len: usize) -> bool {
        self.delta_records.len() > MAX_DELTA_BYTES
            || index_space_len > self.base_len + INDEX_SLACK / 2
            || crate::query::on_disk_cache::compaction_requested("graph")
    }

    #[inline]
    pub(super) fn ref_count(&self, i: u32) -> i32 {
        self.base_count(i) + self.count_delta.get(&i).copied().unwrap_or(0)
    }

    #[inline]
    fn base_count(&self, i: u32) -> i32 {
        let i = i as usize;
        if i < self.base_len { (self.rev_offsets[i + 1] - self.rev_offsets[i]) as i32 } else { 0 }
    }

    /// Nodes for which `skip` is true are left out. This is checked before looking at their edges,
    /// of which there may be many.
    pub(super) fn for_each_dependent(
        &self,
        graph: &SerializedDepGraph,
        i: u32,
        skip: impl Fn(usize) -> bool,
        mut f: impl FnMut(usize),
    ) {
        let iu = i as usize;
        if iu < self.base_len {
            let target = SerializedDepNodeIndex::from_u32(i);
            let range = self.rev_offsets[iu] as usize..self.rev_offsets[iu + 1] as usize;
            for &d in &self.rev[range] {
                if skip(d as usize) {
                    continue;
                }
                let di = SerializedDepNodeIndex::from_u32(d);
                if graph.index_to_node(di).kind == DepKind::Null
                    || (self.replaced.contains(&d)
                        && !graph.edge_targets_from(di).any(|t| t == target))
                {
                    continue;
                }
                f(d as usize);
            }
        }
        if let Some(extra) = self.rev_extra.get(&i) {
            for &d in extra.iter().filter(|&&d| !skip(d as usize)) {
                let di = SerializedDepNodeIndex::from_u32(d);
                if graph.index_to_node(di).kind != DepKind::Null {
                    f(d as usize);
                }
            }
        }
    }

    pub(super) fn is_in_base(&self, i: u32) -> bool {
        (i as usize) < self.base_len
    }

    /// Nodes that nothing depends on.
    pub(super) fn roots(&self) -> impl Iterator<Item = u32> {
        self.base_roots.iter().chain(&self.extra_roots).copied().filter(|&i| self.ref_count(i) == 0)
    }

    /// Records that the edges of `node` changed from `old` to `new` (both are sorted here).
    pub(super) fn replace_edges(&mut self, node: u32, old: &mut [u32], new: &mut [u32]) {
        old.sort_unstable();
        new.sort_unstable();
        diff_sorted(old, new, |t| *self.count_delta.entry(t).or_default() -= 1, |_| {});
        let (count_delta, rev_extra) = (&mut self.count_delta, &mut self.rev_extra);
        diff_sorted(
            old,
            new,
            |_| {},
            |t| {
                *count_delta.entry(t).or_default() += 1;
                rev_extra.entry(t).or_default().push(node);
            },
        );
        if (node as usize) < self.base_len {
            self.replaced.insert(node);
        }
    }

    /// Called once the delta has been applied.
    #[allow(rustc::potential_query_instability)] // sorted
    pub(super) fn compute_extra_roots(
        &mut self,
        index_space_len: usize,
        exists: impl Fn(u32) -> bool,
    ) {
        let mut roots: Vec<u32> = (self.base_len..index_space_len)
            .map(|i| i as u32)
            .filter(|&i| exists(i) && self.ref_count(i) == 0)
            .collect();
        roots.extend(self.count_delta.keys().copied().filter(|&i| {
            (i as usize) < self.base_len && self.base_count(i) != 0 && self.ref_count(i) == 0
        }));
        roots.sort_unstable();
        self.extra_roots = roots;
    }
}

/// Calls `removed` for elements only in `old`, `added` for elements only in `new`.
pub(super) fn diff_sorted(
    old: &[u32],
    new: &[u32],
    mut removed: impl FnMut(u32),
    mut added: impl FnMut(u32),
) {
    let (mut i, mut j) = (0, 0);
    while i < old.len() || j < new.len() {
        if j == new.len() || (i < old.len() && old[i] < new[j]) {
            removed(old[i]);
            i += 1;
        } else if i == old.len() || new[j] < old[i] {
            added(new[j]);
            j += 1;
        } else {
            i += 1;
            j += 1;
        }
    }
}

fn bytes_of<T>(s: &[T]) -> &[u8] {
    // SAFETY: only used for the plain data types of the sections, which have no padding.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast(), std::mem::size_of_val(s)) }
}

/// Writes `graph` as a new base file.
pub(super) fn write_base(graph: &SerializedDepGraph, path: &Path, base_id: u64) -> io::Result<u64> {
    let n = graph.index_space_len();
    let idx = SerializedDepNodeIndex::from_usize;

    let mut offsets = vec![0u32; n + 1];
    for i in 0..n {
        for t in graph.edge_targets_from(idx(i)) {
            offsets[t.as_usize() + 1] += 1;
        }
    }
    for i in 0..n {
        offsets[i + 1] += offsets[i];
    }
    let mut fill = offsets.clone();
    let mut rev = vec![0u32; offsets[n] as usize];
    for i in 0..n {
        for t in graph.edge_targets_from(idx(i)) {
            let slot = &mut fill[t.as_usize()];
            rev[*slot as usize] = i as u32;
            *slot += 1;
        }
    }
    let roots: Vec<u32> = (0..n)
        .filter(|&i| {
            offsets[i] == offsets[i + 1] && graph.index_to_node(idx(i)).kind != DepKind::Null
        })
        .map(|i| i as u32)
        .collect();
    let (nodes_by_kind, kinds) = graph.kind_index();
    let (slots, slot_ranges) = build_slots(&graph.nodes, nodes_by_kind, &kinds);
    let cap = n + INDEX_SLACK;
    let edge_bytes = graph.edge_list_data.len();

    let sections: [(&[u8], usize); 11] = [
        (bytes_of(&graph.nodes.raw), cap * size_of::<DepNode>()),
        (bytes_of(&graph.value_fingerprints.raw), cap * 16),
        (bytes_of(&graph.edge_list_indices.raw), cap * size_of::<EdgeHeader>()),
        (&graph.edge_list_data, edge_bytes + EDGE_SLACK),
        (bytes_of(nodes_by_kind), size_of_val(nodes_by_kind)),
        (bytes_of(&kinds), size_of_val(&kinds[..])),
        (bytes_of(&offsets), size_of_val(&offsets[..])),
        (bytes_of(&rev), size_of_val(&rev[..])),
        (bytes_of(&roots), size_of_val(&roots[..])),
        (bytes_of(&slots), size_of_val(&slots[..])),
        (bytes_of(&slot_ranges), size_of_val(&slot_ranges[..])),
    ];
    let mut header = vec![MAGIC, base_id, n as u64, cap as u64, edge_bytes as u64];
    header.push(graph.live_node_count() as u64);
    let mut pos = PAGE;
    for (data, reserved) in &sections {
        header.push(pos as u64);
        header.push(data.len() as u64);
        pos = (pos + reserved).next_multiple_of(PAGE);
    }
    let mut file = File::create_new(path)?;
    file.set_len(pos as u64)?;
    file.write_all(bytes_of(&header))?;
    for (k, (data, _)) in sections.iter().enumerate() {
        file.seek(SeekFrom::Start(header[6 + 2 * k]))?;
        file.write_all(data)?;
    }
    Ok(pos as u64)
}

/// Maps a base file. The mapping is leaked: the previous graph lives as long as the session.
pub(super) fn map_base(path: &Path, base_id: u64) -> io::Result<(DepGraphStore, BaseSections)> {
    let file = File::open(path)?;
    // SAFETY: base files are never modified after they were written.
    let mmap: &'static mut MmapMut = Box::leak(Box::new(unsafe { MmapMut::map_copy(file)? }));
    let total = mmap.len();
    let ptr = mmap.as_mut_ptr();
    let word = |i: usize| -> u64 {
        assert!((i + 1) * 8 <= total);
        // SAFETY: in bounds, and the mapping is page aligned.
        unsafe { ptr.cast::<u64>().add(i).read() }
    };
    if total < PAGE || word(0) != MAGIC || word(1) != base_id {
        return Err(io::Error::other("dep graph base does not match the delta"));
    }
    let (n, cap, edge_bytes, node_count) =
        (word(2) as usize, word(3) as usize, word(4) as usize, word(5) as usize);

    // SAFETY (all uses): the sections are disjoint, in bounds (checked), page aligned, and were
    // written by `write_base` of the same compiler from values of the same types. The zeroed
    // tails are valid values of these types too (`DepKind::Null` is the first variant).
    unsafe fn section<T>(ptr: *mut u8, total: usize, pos: u64, len: usize) -> &'static mut [T] {
        let pos = pos as usize;
        assert!(pos % PAGE == 0 && pos + len * size_of::<T>() <= total);
        unsafe { std::slice::from_raw_parts_mut(ptr.add(pos).cast(), len) }
    }
    let at = |k: usize| (word(6 + 2 * k), word(7 + 2 * k) as usize);
    unsafe {
        let store = DepGraphStore {
            base_id,
            base_len: n,
            rev_offsets: section(ptr, total, at(6).0, at(6).1 / 4),
            rev: section(ptr, total, at(7).0, at(7).1 / 4),
            base_roots: section(ptr, total, at(8).0, at(8).1 / 4),
            slots: section(ptr, total, at(9).0, at(9).1 / 4),
            slot_ranges: section(ptr, total, at(10).0, at(10).1 / 8),
            extra_by_kind: vec![Vec::new(); DepKind::NUM_VARIANTS],
            ..Default::default()
        };
        let sections = BaseSections {
            nodes: section(ptr, total, at(0).0, cap),
            value_fingerprints: section(ptr, total, at(1).0, cap),
            edge_headers: section(ptr, total, at(2).0, cap),
            edge_data: section(ptr, total, at(3).0, edge_bytes + EDGE_SLACK),
            edge_data_len: edge_bytes,
            nodes_by_kind: section(ptr, total, at(4).0, at(4).1 / 4),
            kinds: section(ptr, total, at(5).0, at(5).1 / 8),
            node_count,
        };
        Ok((store, sections))
    }
}
