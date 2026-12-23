//! The data that we will serialize and deserialize.
//!
//! Notionally, the dep-graph is a sequence of NodeInfo with the dependencies
//! specified inline. The total number of nodes and edges are stored as the last
//! 16 bytes of the file, so we can find them easily at decoding time.
//!
//! The serialisation is performed on-demand when each node is emitted. Using this
//! scheme, we do not need to keep the current graph in memory.
//!
//! The deserialization is performed manually, in order to convert from the stored
//! sequence of NodeInfos to the different arrays in SerializedDepGraph. Since the
//! node and edge count are stored at the end of the file, all the arrays can be
//! pre-allocated with the right length.
//!
//! The encoding of the dep-graph is generally designed around the fact that fixed-size
//! reads of encoded data are generally faster than variable-sized reads. Ergo we adopt
//! essentially the same varint encoding scheme used in the rmeta format; the edge lists
//! for each node on the graph store a 2-bit integer which is the number of bytes per edge
//! index in that node's edge list. We effectively ignore that an edge index of 0 could be
//! encoded with 0 bytes in order to not require 3 bits to store the byte width of the edges.
//! The overhead of calculating the correct byte width for each edge is mitigated by
//! computing the max of the edge list once per node instead of per edge.
//!
//! When we decode this data, we do not immediately create [`SerializedDepNodeIndex`] and
//! instead keep the data in its denser serialized form which lets us turn our on-disk size
//! efficiency directly into a peak memory reduction. When we convert these encoded-in-memory
//! values into their fully-deserialized type, we use a fixed-size read of the encoded array
//! then mask off any errant bytes we read. The array of edge index bytes is padded to permit this.
//!
//! We also encode and decode the entire rest of each node using [`SerializedNodeHeader`]
//! to let this encoding and decoding be done in one fixed-size operation. These headers contain
//! two [`Fingerprint`]s along with the serialized [`DepKind`], and the number of edge indices
//! in the node and the number of bytes used to encode the edge indices for this node. The
//! [`DepKind`], number of edges, and bytes per edge are all bit-packed together, if they fit.
//! If the number of edges in this node does not fit in the bits available in the header, we
//! store it directly after the header with leb128.
//!
//! Dep-graph indices are bulk allocated to threads inside `LocalEncoderState`. Having threads
//! own these indices helps avoid races when they are conditionally used when marking nodes green.
//! It also reduces congestion on the shared index count.

use std::cell::RefCell;
use std::cmp::max;
use std::hash::{BuildHasher, BuildHasherDefault};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};
use std::{iter, mem};

#[cfg(test)]
mod tests;

use rustc_data_structures::fingerprint::{Fingerprint, PackedFingerprint};
use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_data_structures::hash_table::{Entry, HashTable};
use rustc_data_structures::outline;
use rustc_data_structures::profiling::SelfProfilerRef;
use rustc_data_structures::sync::{AtomicU64, Lock, WorkerLocal, broadcast};
use rustc_data_structures::unhash::Unhasher;
use rustc_index::{IndexSlice, IndexVec};
use rustc_serialize::opaque::mem_encoder::MemEncoder;
use rustc_serialize::opaque::{FileEncodeResult, FileEncoder, IntEncodedWithFixedSize, MemDecoder};
use rustc_serialize::{Decodable, Decoder, Encodable, Encoder};
use rustc_session::Session;
use tracing::{debug, instrument};

use super::graph::{
    CurrentDepGraph, DepNodeColorMap, DesiredColor, TrySetColorResult, push_dg_enabled,
};
use super::retained::RetainedDepGraph;
use super::store::{self, DepGraphStore, StoreConfig};
use super::{DepKind, DepNode, DepNodeIndex};

// The maximum value of `SerializedDepNodeIndex` leaves the upper two bits
// unused so that we can store multiple index types in `CompressedHybridIndex`,
// and use those bits to encode which index type it contains.
rustc_index::newtype_index! {
    #[encodable]
    #[max = 0x7FFF_FFFF]
    pub struct SerializedDepNodeIndex {}
}

impl SerializedDepNodeIndex {
    /// Converts a current-session dep node index to a "serialized" index,
    /// for the purpose of serializing data to be loaded by future sessions.
    #[inline(always)]
    pub fn from_curr_for_serialization(index: DepNodeIndex) -> Self {
        SerializedDepNodeIndex::from_u32(index.as_u32())
    }
}

const DEP_NODE_SIZE: usize = size_of::<SerializedDepNodeIndex>();
/// Amount of padding we need to add to the edge list data so that we can retrieve every
/// SerializedDepNodeIndex with a fixed-size read then mask.
const DEP_NODE_PAD: usize = DEP_NODE_SIZE - 1;
/// Number of bits we need to store the number of used bytes in a SerializedDepNodeIndex.
/// Note that wherever we encode byte widths like this we actually store the number of bytes used
/// minus 1; for a 4-byte value we technically would have 5 widths to store, but using one byte to
/// store zeroes (which are relatively rare) is a decent tradeoff to save a bit in our bitfields.
const DEP_NODE_WIDTH_BITS: usize = DEP_NODE_SIZE / 2;

/// Data for use when recompiling the **current crate**.
///
/// There may be unused indices with DepKind::Null in this graph due to batch allocation of
/// indices to threads.
#[derive(Default)]
pub struct SerializedDepGraph {
    /// The set of all DepNodes in the graph
    pub(super) nodes: &'static IndexSlice<SerializedDepNodeIndex, DepNode>,
    /// A value fingerprint associated with each [`DepNode`] in [`Self::nodes`],
    /// typically a hash of the value returned by the node's query in the
    /// previous incremental-compilation session.
    ///
    /// Some nodes don't have a meaningful value hash (e.g. queries with `no_hash`),
    /// so they store a dummy value here instead (e.g. [`Fingerprint::ZERO`]).
    pub(super) value_fingerprints: &'static IndexSlice<SerializedDepNodeIndex, Fingerprint>,
    /// For each DepNode, stores the list of edges originating from that
    /// DepNode. Encoded as a [start, end) pair indexing into edge_list_data,
    /// which holds the actual DepNodeIndices of the target nodes.
    pub(super) edge_list_indices: &'static IndexSlice<SerializedDepNodeIndex, EdgeHeader>,
    /// A flattened list of all edge targets in the graph, stored in the same
    /// varint encoding that we use on disk. Edge sources are implicit in edge_list_indices.
    pub(super) edge_list_data: &'static [u8],
    /// The lazily-built inverse of `nodes`: maps a [`DepNode`] back to its
    /// [`SerializedDepNodeIndex`] via the node's key fingerprint. See
    /// [`LazyNodeIndex`].
    reverse_index: LazyNodeIndex,
    /// The number of nodes actually encoded, which is below [`Self::index_space_len`]
    /// whenever a thread left part of its batch of indices unused.
    live_node_count: usize,
    /// The number of previous compilation sessions. This is used to generate
    /// unique anon dep nodes per session.
    session_count: u64,
    /// Used to time the lazy per-`DepKind` reverse-index build. `None` only for
    /// the empty default graph, which is never looked up.
    profiler: Option<SelfProfilerRef>,
    /// Present if this graph was loaded from a base file and a delta.
    pub(super) store: Option<DepGraphStore>,
}

// `SelfProfilerRef` is not `Debug`, so we can't derive this.
impl std::fmt::Debug for SerializedDepGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SerializedDepGraph")
            .field("nodes", &self.nodes)
            .field("value_fingerprints", &self.value_fingerprints)
            .field("edge_list_indices", &self.edge_list_indices)
            .field("edge_list_data", &self.edge_list_data)
            .field("reverse_index", &self.reverse_index)
            .field("live_node_count", &self.live_node_count)
            .field("session_count", &self.session_count)
            .finish_non_exhaustive()
    }
}

/// The inverse of [`SerializedDepGraph::nodes`], built lazily per [`DepKind`].
///
/// Only few nodes are ever looked up here, and those cluster into a handful of
/// `DepKind`s. Building a map for every kind up front would be wasted work.
#[derive(Debug, Default)]
struct LazyNodeIndex {
    /// All (non-`Null`) node indices, grouped into contiguous per-`DepKind`
    /// ranges described by `kinds`. For any non-`Null` `DepKind` `k`, all values in
    /// `nodes_by_kind[kinds[k].start..][..kinds[k].len]`
    /// must be `Some` and have kind `k`.
    nodes_by_kind: &'static [Option<SerializedDepNodeIndex>],
    /// For each `DepKind`, the range of `nodes_by_kind` holding its node indices
    /// and the lazily-built fingerprint map over that range.
    kinds: Vec<LazyKindIndex>,
}

#[derive(Debug, Default)]
struct LazyKindIndex {
    /// Offset into `LazyNodeIndex::nodes_by_kind` of this kind's first node.
    start: u32,
    /// Number of nodes of this kind.
    len: u32,
    /// `key_fingerprint -> node index`, built from this kind's range on first
    /// lookup. Keys are read from the immutable node array rather than duplicated
    /// in each table entry. Kinds never looked up never build a map.
    map: OnceLock<HashTable<SerializedDepNodeIndex>>,
}

#[inline]
pub(super) fn fingerprint_hash(fingerprint: PackedFingerprint) -> u64 {
    BuildHasherDefault::<Unhasher>::default().hash_one(fingerprint)
}

impl LazyKindIndex {
    /// Returns this kind's `key_fingerprint -> node index` map.
    fn fingerprint_map(
        &self,
        kind: DepKind,
        nodes: &IndexSlice<SerializedDepNodeIndex, DepNode>,
        nodes_by_kind: Option<&[Option<SerializedDepNodeIndex>]>,
        extra: &[SerializedDepNodeIndex],
        profiler: &Option<SelfProfilerRef>,
    ) -> &HashTable<SerializedDepNodeIndex> {
        self.map.get_or_init(|| {
            let _prof_timer = profiler
                .as_ref()
                .map(|p| p.generic_activity("incr_comp_load_dep_graph_reverse_index"));
            let base = nodes_by_kind
                .map_or(&[][..], |nodes| &nodes[self.start as usize..][..self.len as usize]);
            let mut map =
                HashTable::<SerializedDepNodeIndex>::with_capacity(base.len() + extra.len());
            let base = base
                .iter()
                .map(|idx| idx.expect("counting sort fills every slot of a kind's range"));
            for idx in base.chain(extra.iter().copied()) {
                let node = nodes[idx];
                if node.kind == DepKind::Null {
                    // Dropped by the delta.
                    continue;
                }
                debug_assert_eq!(node.kind, kind);
                let entry = map.entry(
                    fingerprint_hash(node.key_fingerprint),
                    |&index| nodes[index].key_fingerprint == node.key_fingerprint,
                    |&index| fingerprint_hash(nodes[index].key_fingerprint),
                );
                if matches!(&entry, Entry::Occupied(_))
                    // Side effect nodes can legitimately share a fingerprint.
                    && node.kind != DepKind::SideEffect
                {
                    panic!(
                        "Error: A dep graph node ({kind:?}) does not have an unique index. \
                         Running a clean build on a nightly compiler with \
                         `-Z incremental-verify-ich` can help narrow down the issue for reporting. \
                         A clean build may also work around the issue.\n
                         DepNode: {node:?}"
                    )
                }
                entry.insert(idx);
            }
            map
        })
    }
}

impl SerializedDepGraph {
    #[inline]
    pub fn edge_targets_from(
        &self,
        source: SerializedDepNodeIndex,
    ) -> impl Iterator<Item = SerializedDepNodeIndex> + Clone {
        let header = self.edge_list_indices[source];
        let mut raw = &self.edge_list_data[header.start()..];

        let bytes_per_index = header.bytes_per_index();

        // LLVM doesn't hoist EdgeHeader::mask so we do it ourselves.
        let mask = header.mask();
        (0..header.num_edges).map(move |_| {
            // Doing this slicing in this order ensures that the first bounds check suffices for
            // all the others.
            let index = &raw[..DEP_NODE_SIZE];
            raw = &raw[bytes_per_index..];
            let index = u32::from_le_bytes(index.try_into().unwrap()) & mask;
            SerializedDepNodeIndex::from_u32(index)
        })
    }

    #[inline]
    pub fn index_to_node(&self, dep_node_index: SerializedDepNodeIndex) -> &DepNode {
        &self.nodes[dep_node_index]
    }

    #[inline]
    pub fn node_to_index_opt(&self, dep_node: &DepNode) -> Option<SerializedDepNodeIndex> {
        let kind = self.reverse_index.kinds.get(dep_node.kind.as_usize())?;
        let (nodes_by_kind, extra) = match &self.store {
            Some(store) => {
                // The base has hash tables, so a map is only needed for what the delta added.
                let extra = &store.extra_by_kind[dep_node.kind.as_usize()][..];
                let index = store.find(self.nodes, dep_node);
                if index.is_some() || extra.is_empty() {
                    return index;
                }
                (None, extra)
            }
            None => (Some(self.reverse_index.nodes_by_kind), &[][..]),
        };
        let map =
            kind.fingerprint_map(dep_node.kind, self.nodes, nodes_by_kind, extra, &self.profiler);
        map.find(fingerprint_hash(dep_node.key_fingerprint), |&index| {
            self.nodes[index].key_fingerprint == dep_node.key_fingerprint
        })
        .copied()
    }

    #[inline]
    pub fn value_fingerprint_for_index(
        &self,
        dep_node_index: SerializedDepNodeIndex,
    ) -> Fingerprint {
        self.value_fingerprints[dep_node_index]
    }

    /// The number of dep-node indices, counting those that hold no node.
    #[inline]
    pub fn index_space_len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn live_node_count(&self) -> usize {
        self.live_node_count
    }

    /// All nodes of the given kind.
    pub(super) fn nodes_of_kind(
        &self,
        kind: DepKind,
    ) -> impl Iterator<Item = SerializedDepNodeIndex> {
        let base: &[Option<SerializedDepNodeIndex>] =
            self.reverse_index.kinds.get(kind.as_usize()).map_or(&[], |k| {
                &self.reverse_index.nodes_by_kind[k.start as usize..][..k.len as usize]
            });
        let extra: &[SerializedDepNodeIndex] =
            self.store.as_ref().map_or(&[], |s| &s.extra_by_kind[kind.as_usize()]);
        base.iter()
            .map(|i| i.unwrap())
            .chain(extra.iter().copied())
            .filter(|&i| self.nodes[i].kind != DepKind::Null)
    }

    /// The nodes sorted by kind, and the start and length of each kind.
    pub(super) fn kind_index(&self) -> (&'static [Option<SerializedDepNodeIndex>], Vec<[u32; 2]>) {
        let index = &self.reverse_index;
        (index.nodes_by_kind, index.kinds.iter().map(|k| [k.start, k.len]).collect())
    }

    #[inline]
    pub fn session_count(&self) -> u64 {
        self.session_count
    }
}

/// A packed representation of an edge's start index and byte width.
///
/// This is packed by stealing 2 bits from the start index, which means we only accommodate edge
/// data arrays up to a quarter of our address space. Which seems fine.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(super) struct EdgeHeader {
    repr: u64,
    num_edges: u32,
    _pad: u32,
}

impl EdgeHeader {
    #[inline]
    fn start(self) -> usize {
        (self.repr >> DEP_NODE_WIDTH_BITS) as usize
    }

    #[inline]
    fn bytes_per_index(self) -> usize {
        (self.repr as usize & mask(DEP_NODE_WIDTH_BITS)) + 1
    }

    #[inline]
    fn mask(self) -> u32 {
        mask(self.bytes_per_index() * 8) as u32
    }
}

#[inline]
fn mask(bits: usize) -> usize {
    usize::MAX >> ((size_of::<usize>() * 8) - bits)
}

impl SerializedDepGraph {
    #[instrument(level = "debug", skip(d, profiler))]
    pub fn decode(d: &mut MemDecoder<'_>, profiler: &SelfProfilerRef) -> Arc<SerializedDepGraph> {
        // The last 16 bytes are the node count and edge count.
        debug!("position: {:?}", d.position());

        // `node_max` is the number of indices including empty nodes while `node_count`
        // is the number of actually encoded nodes.
        let (node_max, node_count, edge_count) =
            d.with_position(d.len() - 3 * IntEncodedWithFixedSize::ENCODED_SIZE, |d| {
                debug!("position: {:?}", d.position());
                let node_max = IntEncodedWithFixedSize::decode(d).0 as usize;
                let node_count = IntEncodedWithFixedSize::decode(d).0 as usize;
                let edge_count = IntEncodedWithFixedSize::decode(d).0 as usize;
                (node_max, node_count, edge_count)
            });
        debug!("position: {:?}", d.position());

        debug!(?node_count, ?edge_count);

        let graph_bytes = d.len() - (3 * IntEncodedWithFixedSize::ENCODED_SIZE) - d.position();

        let mut nodes = IndexVec::from_elem_n(
            DepNode {
                kind: DepKind::Null,
                key_fingerprint: PackedFingerprint::from(Fingerprint::ZERO),
            },
            node_max,
        );
        let mut value_fingerprints = IndexVec::from_elem_n(Fingerprint::ZERO, node_max);
        let mut edge_list_indices =
            IndexVec::from_elem_n(EdgeHeader { repr: 0, num_edges: 0, _pad: 0 }, node_max);

        // This estimation assumes that all of the encoded bytes are for the edge lists or for the
        // fixed-size node headers. But that's not necessarily true; if any edge list has a length
        // that spills out of the size we can bit-pack into SerializedNodeHeader then some of the
        // total serialized size is also used by leb128-encoded edge list lengths. Neglecting that
        // contribution to graph_bytes means our estimation of the bytes needed for edge_list_data
        // slightly overshoots. But it cannot overshoot by much; consider that the worse case is
        // for a node with length 64, which means the spilled 1-byte leb128 length is 1 byte of at
        // least (34 byte header + 1 byte len + 64 bytes edge data), which is ~1%. A 2-byte leb128
        // length is about the same fractional overhead and it amortizes for yet greater lengths.
        let mut edge_list_data =
            Vec::with_capacity(graph_bytes - node_count * size_of::<SerializedNodeHeader>());

        for _ in 0..node_count {
            // Decode the header for this edge; the header packs together as many of the fixed-size
            // fields as possible to limit the number of times we update decoder state.
            let node_header = SerializedNodeHeader { bytes: d.read_array() };

            let index = node_header.index();

            let node = &mut nodes[index];
            // Make sure there's no duplicate indices in the dep graph.
            assert!(node_header.node().kind != DepKind::Null && node.kind == DepKind::Null);
            *node = node_header.node();

            value_fingerprints[index] = node_header.value_fingerprint();

            // If the length of this node's edge list is small, the length is stored in the header.
            // If it is not, we fall back to another decoder call.
            let num_edges = node_header.len().unwrap_or_else(|| d.read_u32());

            // The edges index list uses the same varint strategy as rmeta tables; we select the
            // number of byte elements per-array not per-element. This lets us read the whole edge
            // list for a node with one decoder call and also use the on-disk format in memory.
            let edges_len_bytes = node_header.bytes_per_index() * (num_edges as usize);
            // The in-memory structure for the edges list stores the byte width of the edges on
            // this node with the offset into the global edge data array.
            let edges_header = node_header.edges_header(edge_list_data.len(), num_edges);

            edge_list_data.extend(d.read_raw_bytes(edges_len_bytes));

            edge_list_indices[index] = edges_header;
        }

        // When we access the edge list data, we do a fixed-size read from the edge list data then
        // mask off the bytes that aren't for that edge index, so the last read may dangle off the
        // end of the array. This padding ensure it doesn't.
        edge_list_data.extend(&[0u8; DEP_NODE_PAD]);

        // Read the number of nodes of each dep kind, and perform
        // counting sort for `LazyNodeIndex`.
        let mut kinds = Vec::with_capacity(DepKind::NUM_VARIANTS);
        let mut offset = 0u32;
        for _ in 0..(DepKind::NUM_VARIANTS) {
            let len = d.read_u32();
            kinds.push(LazyKindIndex { start: offset, len, map: OnceLock::new() });
            offset += len;
        }
        debug_assert_eq!(offset as usize, node_count);

        let session_count = d.read_u64();

        // Counting sort: place each node index into its kind's range. `fill[k]`
        // points at the next free slot in kind `k`'s range, so a kind's nodes end
        // up contiguous. Slots start as `None` and are each filled exactly once
        // (the counts sum to the number of non-`Null` nodes).
        let mut nodes_by_kind = vec![None; node_count];
        let mut fill: Vec<u32> = kinds.iter().map(|k| k.start).collect();
        for (idx, node) in nodes.iter_enumerated() {
            // Unused indices from batch allocation stay `Null`; they carry no
            // encoded node and are never looked up by fingerprint, so skip them.
            if node.kind == DepKind::Null {
                continue;
            }
            let k = node.kind.as_usize();
            nodes_by_kind[fill[k] as usize] = Some(idx);
            fill[k] += 1;
        }
        // Each kind's range was filled exactly to its end.
        debug_assert!(kinds.iter().zip(&fill).all(|(k, &f)| f == k.start + k.len));
        let reverse_index = LazyNodeIndex { nodes_by_kind: nodes_by_kind.leak(), kinds };

        Arc::new(SerializedDepGraph {
            nodes: IndexSlice::from_raw(nodes.raw.leak()),
            value_fingerprints: IndexSlice::from_raw(value_fingerprints.raw.leak()),
            edge_list_indices: IndexSlice::from_raw(edge_list_indices.raw.leak()),
            edge_list_data: edge_list_data.leak(),
            reverse_index,
            store: None,
            live_node_count: node_count,
            session_count,
            profiler: Some(profiler.clone()),
        })
    }
}

impl SerializedDepGraph {
    /// Loads a graph that is stored as a base file plus the delta in `d`.
    pub fn decode_delta(
        d: &mut MemDecoder<'_>,
        base_path: &Path,
        base_id: u64,
        profiler: &SelfProfilerRef,
    ) -> std::io::Result<Arc<SerializedDepGraph>> {
        let (mut store, base) = store::map_base(base_path, base_id)?;
        let (node_max, record_count) =
            d.with_position(d.len() - 3 * IntEncodedWithFixedSize::ENCODED_SIZE, |d| {
                let node_max = IntEncodedWithFixedSize::decode(d).0 as usize;
                let record_count = IntEncodedWithFixedSize::decode(d).0 as usize;
                (node_max, record_count)
            });
        if node_max > base.nodes.len() {
            return Err(std::io::Error::other("dep graph delta is too large"));
        }

        let mut data_len = base.edge_data_len;
        let records_start = d.position();
        let mut records = Vec::with_capacity(record_count);
        let (mut old, mut new) = (Vec::new(), Vec::new());
        let read_edges = |data: &[u8], header: EdgeHeader, out: &mut Vec<u32>| {
            out.clear();
            let (width, mask) = (header.bytes_per_index(), header.mask());
            for i in 0..header.num_edges as usize {
                let at = header.start() + i * width;
                let raw = u32::from_le_bytes(data[at..at + DEP_NODE_SIZE].try_into().unwrap());
                out.push(raw & mask);
            }
        };
        // There is at most one record per node, so their order does not matter.
        for _ in 0..record_count {
            let record_start = d.position();
            let node_header = SerializedNodeHeader { bytes: d.read_array() };
            let index = node_header.index();
            let i = index.as_usize();
            let num_edges = node_header.len().unwrap_or_else(|| d.read_u32());
            let bytes = d.read_raw_bytes(node_header.bytes_per_index() * num_edges as usize);

            let header = node_header.edges_header(data_len, num_edges);
            base.edge_data[data_len..][..bytes.len()].copy_from_slice(bytes);
            data_len += bytes.len();
            let record_end = d.position();
            records
                .push((index.as_u32(), record_start - records_start..record_end - records_start));

            if base.nodes[i].kind == DepKind::Null {
                old.clear();
                store.extra_by_kind[node_header.node().kind.as_usize()].push(index);
            } else {
                read_edges(base.edge_data, base.edge_headers[i], &mut old);
            }
            read_edges(base.edge_data, header, &mut new);
            store.replace_edges(index.as_u32(), &mut old, &mut new);

            base.nodes[i] = node_header.node();
            base.value_fingerprints[i] = node_header.value_fingerprint();
            base.edge_headers[i] = header;
        }
        let records_end = d.position();
        store.delta_records = d.with_position(records_start, |d| {
            d.read_raw_bytes(records_end - records_start).to_vec()
        });
        store.records = records;

        let dropped = d.read_u32();
        for _ in 0..dropped {
            let i = d.read_u32();
            read_edges(base.edge_data, base.edge_headers[i as usize], &mut old);
            store.replace_edges(i, &mut old, &mut []);
            base.nodes[i as usize].kind = DepKind::Null;
            store.dropped.push(i);
        }
        let session_count = d.read_u64();
        store.compute_extra_roots(node_max, |i| base.nodes[i as usize].kind != DepKind::Null);

        let kinds = base
            .kinds
            .iter()
            .map(|&[start, len]| LazyKindIndex { start, len, map: OnceLock::new() })
            .collect();
        Ok(Arc::new(SerializedDepGraph {
            nodes: IndexSlice::from_raw(&base.nodes[..node_max]),
            value_fingerprints: IndexSlice::from_raw(&base.value_fingerprints[..node_max]),
            edge_list_indices: IndexSlice::from_raw(&base.edge_headers[..node_max]),
            edge_list_data: base.edge_data,
            reverse_index: LazyNodeIndex { nodes_by_kind: base.nodes_by_kind, kinds },
            live_node_count: base.node_count,
            session_count,
            profiler: Some(profiler.clone()),
            store: Some(store),
        }))
    }

    /// The base this graph was loaded from, if this session should only write a delta to it.
    pub fn delta_base_id(&self) -> Option<u64> {
        let store = self.store.as_ref()?;
        (store::delta_enabled() && !store.needs_compaction(self.index_space_len()))
            .then_some(store.base_id)
    }
}

/// A packed representation of all the fixed-size fields in a `NodeInfo`.
///
/// This stores in one byte array:
/// * The value `Fingerprint` in the `NodeInfo`
/// * The key `Fingerprint` in `DepNode` that is in this `NodeInfo`
/// * The `DepKind`'s discriminant (a u16, but not all bits are used...)
/// * The byte width of the encoded edges for this node
/// * In whatever bits remain, the length of the edge list for this node, if it fits
struct SerializedNodeHeader {
    // 2 bytes for the DepNode
    // 4 bytes for the index
    // 16 for Fingerprint in DepNode
    // 16 for Fingerprint in NodeInfo
    bytes: [u8; 38],
}

// The fields of a `SerializedNodeHeader`, this struct is an implementation detail and exists only
// to make the implementation of `SerializedNodeHeader` simpler.
struct Unpacked {
    len: Option<u32>,
    bytes_per_index: usize,
    kind: DepKind,
    index: SerializedDepNodeIndex,
    key_fingerprint: PackedFingerprint,
    value_fingerprint: Fingerprint,
}

// Bit fields, where
// M: bits used to store the length of a node's edge list
// N: bits used to store the byte width of elements of the edge list
// are
// 0..M    length of the edge
// M..M+N  bytes per index
// M+N..16 kind
impl SerializedNodeHeader {
    const TOTAL_BITS: usize = size_of::<DepKind>() * 8;
    const LEN_BITS: usize = Self::TOTAL_BITS - Self::KIND_BITS - Self::WIDTH_BITS;
    const WIDTH_BITS: usize = DEP_NODE_WIDTH_BITS;
    const KIND_BITS: usize = Self::TOTAL_BITS - DepKind::MAX.leading_zeros() as usize;
    const MAX_INLINE_LEN: usize = (u16::MAX as usize >> (Self::TOTAL_BITS - Self::LEN_BITS)) - 1;

    #[inline]
    fn new(
        node: &DepNode,
        index: DepNodeIndex,
        value_fingerprint: Fingerprint,
        edge_max_index: u32,
        edge_count: usize,
    ) -> Self {
        debug_assert_eq!(Self::TOTAL_BITS, Self::LEN_BITS + Self::WIDTH_BITS + Self::KIND_BITS);

        let mut head = node.kind.as_u16();

        let free_bytes = edge_max_index.leading_zeros() as usize / 8;
        let bytes_per_index = (DEP_NODE_SIZE - free_bytes).saturating_sub(1);
        head |= (bytes_per_index as u16) << Self::KIND_BITS;

        // Encode number of edges + 1 so that we can reserve 0 to indicate that the len doesn't fit
        // in this bitfield.
        if edge_count <= Self::MAX_INLINE_LEN {
            head |= (edge_count as u16 + 1) << (Self::KIND_BITS + Self::WIDTH_BITS);
        }

        let hash: Fingerprint = node.key_fingerprint.into();

        // Using half-open ranges ensures an unconditional panic if we get the magic numbers wrong.
        let mut bytes = [0u8; 38];
        bytes[..2].copy_from_slice(&head.to_le_bytes());
        bytes[2..6].copy_from_slice(&index.as_u32().to_le_bytes());
        bytes[6..22].copy_from_slice(&hash.to_le_bytes());
        bytes[22..].copy_from_slice(&value_fingerprint.to_le_bytes());

        #[cfg(debug_assertions)]
        {
            let res = Self { bytes };
            assert_eq!(value_fingerprint, res.value_fingerprint());
            assert_eq!(*node, res.node());
            if let Some(len) = res.len() {
                assert_eq!(edge_count, len as usize);
            }
        }
        Self { bytes }
    }

    #[inline]
    fn unpack(&self) -> Unpacked {
        let head = u16::from_le_bytes(self.bytes[..2].try_into().unwrap());
        let index = u32::from_le_bytes(self.bytes[2..6].try_into().unwrap());
        let key_fingerprint = self.bytes[6..22].try_into().unwrap();
        let value_fingerprint = self.bytes[22..].try_into().unwrap();

        let kind = head & mask(Self::KIND_BITS) as u16;
        let bytes_per_index = (head >> Self::KIND_BITS) & mask(Self::WIDTH_BITS) as u16;
        let len = (head as u32) >> (Self::WIDTH_BITS + Self::KIND_BITS);

        Unpacked {
            len: len.checked_sub(1),
            bytes_per_index: bytes_per_index as usize + 1,
            kind: DepKind::from_u16(kind),
            index: SerializedDepNodeIndex::from_u32(index),
            key_fingerprint: Fingerprint::from_le_bytes(key_fingerprint).into(),
            value_fingerprint: Fingerprint::from_le_bytes(value_fingerprint),
        }
    }

    #[inline]
    fn len(&self) -> Option<u32> {
        self.unpack().len
    }

    #[inline]
    fn bytes_per_index(&self) -> usize {
        self.unpack().bytes_per_index
    }

    #[inline]
    fn index(&self) -> SerializedDepNodeIndex {
        self.unpack().index
    }

    #[inline]
    fn value_fingerprint(&self) -> Fingerprint {
        self.unpack().value_fingerprint
    }

    #[inline]
    fn node(&self) -> DepNode {
        let Unpacked { kind, key_fingerprint, .. } = self.unpack();
        DepNode { kind, key_fingerprint }
    }

    #[inline]
    fn edges_header(&self, edge_list_len: usize, num_edges: u32) -> EdgeHeader {
        EdgeHeader {
            repr: ((edge_list_len as u64) << DEP_NODE_WIDTH_BITS)
                | (self.bytes_per_index() - 1) as u64,
            num_edges,
            _pad: 0,
        }
    }
}

#[derive(Debug)]
struct NodeInfo<'a> {
    node: DepNode,
    value_fingerprint: Fingerprint,
    edges: &'a [DepNodeIndex],
}

impl NodeInfo<'_> {
    fn encode(&self, e: &mut MemEncoder, index: DepNodeIndex) {
        let NodeInfo { ref node, value_fingerprint, edges } = *self;
        // The largest index picks the byte width of the edge list.
        let edge_max = edges.iter().map(|e| e.as_u32()).max().unwrap_or(0);
        let header =
            SerializedNodeHeader::new(node, index, value_fingerprint, edge_max, edges.len());
        e.write_array(header.bytes);

        if header.len().is_none() {
            // The edges are all unique and the number of unique indices is less than u32::MAX.
            e.emit_u32(edges.len().try_into().unwrap());
        }

        let bytes_per_index = header.bytes_per_index();
        for node_index in edges.iter() {
            e.write_with(|dest| {
                *dest = node_index.as_u32().to_le_bytes();
                bytes_per_index
            });
        }
    }
}

struct Stat {
    kind: DepKind,
    node_counter: u64,
    edge_counter: u64,
}

struct LocalEncoderState {
    next_node_index: u32,
    remaining_node_index: u32,
    encoder: MemEncoder,
    node_count: usize,
    edge_count: usize,

    /// Stores the number of times we've encoded each dep kind.
    kind_stats: Vec<u32>,
}

struct LocalEncoderResult {
    node_max: u32,
    node_count: usize,
    edge_count: usize,

    /// Stores the number of times we've encoded each dep kind.
    kind_stats: Vec<u32>,
}

#[derive(Default)]
pub(super) struct Changes {
    /// Index and number of edges.
    pub(super) nodes: Vec<(u32, u32)>,
    pub(super) edges: Vec<u32>,
}

struct EncoderState {
    next_node_index: AtomicU64,
    /// Experimental push mode (`-Zincremental-push-dep-graph`): nodes from the previous session
    /// keep their index, so new nodes are allocated from the end of the previous index space. Zero
    /// when disabled.
    identity_base: u32,
    /// Push mode: which previous-session indices have already been encoded in this session
    /// (re-executed nodes, reserved nodes, replayed side effects). Everything else that is
    /// live is carried over at the end of the session.
    encoded_prev: IndexVec<SerializedDepNodeIndex, std::sync::atomic::AtomicBool>,
    previous: Arc<SerializedDepGraph>,
    /// Only added and changed nodes are written, as a delta to the base of `previous`.
    delta: bool,
    store_config: Option<StoreConfig>,
    /// Delta mode: the nodes written in this session with their edges, flattened.
    changes: Lock<Changes>,
    /// Delta mode: the previous-session nodes that were written in this session. A node that was
    /// executed again with the same result and edges is not.
    rewritten: Lock<FxHashSet<u32>>,
    /// Push mode: previous-session nodes that were colored red.
    red_log: Lock<Vec<u32>>,
    /// Delta mode: the nodes dropped in this session.
    drops: Lock<Vec<u32>>,
    file: Lock<Option<FileEncoder>>,
    local: WorkerLocal<RefCell<LocalEncoderState>>,
    stats: Option<Lock<FxHashMap<DepKind, Stat>>>,
}

impl EncoderState {
    fn new(
        encoder: FileEncoder,
        record_stats: bool,
        previous: Arc<SerializedDepGraph>,
        identity: bool,
        store_config: Option<StoreConfig>,
    ) -> Self {
        let identity_base = if identity { previous.index_space_len() as u32 } else { 0 };
        let encoded_prev = if identity {
            (0..previous.index_space_len())
                .map(|_| std::sync::atomic::AtomicBool::new(false))
                .collect()
        } else {
            IndexVec::new()
        };
        Self {
            delta: identity && previous.delta_base_id().is_some(),
            store_config,
            changes: Default::default(),
            rewritten: Default::default(),
            red_log: Default::default(),
            drops: Default::default(),
            previous,
            identity_base,
            encoded_prev,
            next_node_index: AtomicU64::new(identity_base as u64),
            stats: record_stats.then(|| Lock::new(FxHashMap::default())),
            file: Lock::new(Some(encoder)),
            local: WorkerLocal::new(|_| {
                RefCell::new(LocalEncoderState {
                    next_node_index: 0,
                    remaining_node_index: 0,
                    edge_count: 0,
                    node_count: 0,
                    encoder: MemEncoder::new(),
                    kind_stats: iter::repeat_n(0, DepKind::NUM_VARIANTS).collect(),
                })
            }),
        }
    }

    #[inline]
    fn next_index(&self, local: &mut LocalEncoderState) -> DepNodeIndex {
        if local.remaining_node_index == 0 {
            const COUNT: u32 = 256;

            // We assume that there won't be enough active threads to overflow `u64` from `u32::MAX` here.
            // This can exceed u32::MAX by at most `N` * `COUNT` where `N` is the thread pool count since
            // `try_into().unwrap()` will make threads panic when `self.next_node_index` exceeds u32::MAX.
            local.next_node_index =
                self.next_node_index.fetch_add(COUNT as u64, Ordering::Relaxed).try_into().unwrap();

            // Check that we'll stay within `u32`
            local.next_node_index.checked_add(COUNT).unwrap();

            local.remaining_node_index = COUNT;
        }

        DepNodeIndex::from_u32(local.next_node_index)
    }

    /// Marks the index previously returned by `next_index` as used.
    #[inline]
    fn bump_index(&self, local: &mut LocalEncoderState) {
        local.remaining_node_index -= 1;
        local.next_node_index += 1;
        local.node_count += 1;
    }

    #[inline]
    fn record(
        &self,
        node: &DepNode,
        index: DepNodeIndex,
        edge_count: usize,
        edges: &[DepNodeIndex],
        retained_graph: &Option<Lock<RetainedDepGraph>>,
        local: &mut LocalEncoderState,
    ) {
        local.kind_stats[node.kind.as_usize()] += 1;
        local.edge_count += edge_count;

        if let Some(retained_graph) = &retained_graph {
            // Outline the build of the full dep graph as it's typically disabled and cold.
            outline(move || {
                // Block on the lock rather than using `try_lock`: under the parallel frontend
                // several threads record nodes concurrently, and dropping a node on lock
                // contention would make the retained graph nondeterministic. Readers take a
                // clone of the graph (`retained_dep_graph`) rather than holding the lock, so
                // this never deadlocks against a reentrant `record`.
                retained_graph.lock().push(index, *node, edges);
            });
        }

        if let Some(stats) = &self.stats {
            let kind = node.kind;

            // Outline the stats code as it's typically disabled and cold.
            outline(move || {
                let mut stats = stats.lock();
                let stat =
                    stats.entry(kind).or_insert(Stat { kind, node_counter: 0, edge_counter: 0 });
                stat.node_counter += 1;
                stat.edge_counter += edge_count as u64;
            });
        }
    }

    #[inline]
    fn flush_mem_encoder(&self, local: &mut LocalEncoderState) {
        let data = &mut local.encoder.data;
        if data.len() > 64 * 1024 {
            self.file.lock().as_mut().unwrap().emit_raw_bytes(&data[..]);
            data.clear();
        }
    }

    /// Delta mode: remembers the edges of a node that is written to the delta.
    fn log_change(&self, index: DepNodeIndex, edges: &[DepNodeIndex]) {
        if index.as_u32() < self.identity_base {
            self.rewritten.lock().insert(index.as_u32());
        }
        let mut changes = self.changes.lock();
        changes.nodes.push((index.as_u32(), edges.len() as u32));
        changes.edges.extend(edges.iter().map(|e| e.as_u32()));
    }

    /// Encodes a node to the current graph.
    fn encode_node(
        &self,
        index: DepNodeIndex,
        node: &NodeInfo<'_>,
        retained_graph: &Option<Lock<RetainedDepGraph>>,
        local: &mut LocalEncoderState,
    ) {
        node.encode(&mut local.encoder, index);
        self.flush_mem_encoder(&mut *local);

        self.record(&node.node, index, node.edges.len(), node.edges, retained_graph, &mut *local);
    }

    /// Encodes a node that was promoted from the previous graph, reading the node and its
    /// fingerprint directly from the previous dep graph. It expects all edges to already
    /// have a new dep node index assigned.
    #[inline]
    fn encode_promoted_node(
        &self,
        index: DepNodeIndex,
        prev_index: SerializedDepNodeIndex,
        retained_graph: &Option<Lock<RetainedDepGraph>>,
        local: &mut LocalEncoderState,
        edges: &[DepNodeIndex],
    ) {
        let node = NodeInfo {
            node: *self.previous.index_to_node(prev_index),
            value_fingerprint: self.previous.value_fingerprint_for_index(prev_index),
            edges,
        };
        self.encode_node(index, &node, retained_graph, local);
    }

    fn finish(&self, profiler: &SelfProfilerRef, current: &CurrentDepGraph) -> FileEncodeResult {
        // Prevent more indices from being allocated.
        self.next_node_index.store(u32::MAX as u64 + 1, Ordering::SeqCst);

        let results = broadcast(|_| {
            let mut local = self.local.borrow_mut();

            // Prevent more indices from being allocated on this thread.
            local.remaining_node_index = 0;

            let data = mem::take(&mut local.encoder.data);
            self.file.lock().as_mut().unwrap().emit_raw_bytes(&data);

            LocalEncoderResult {
                kind_stats: mem::take(&mut local.kind_stats),
                node_max: local.next_node_index,
                node_count: local.node_count,
                edge_count: local.edge_count,
            }
        });

        let mut encoder = self.file.lock().take().unwrap();

        let mut kind_stats: Vec<u32> = iter::repeat_n(0, DepKind::NUM_VARIANTS).collect();

        let mut node_max = self.identity_base;
        let mut node_count = 0;
        let mut edge_count = 0;

        for result in results {
            node_max = max(node_max, result.node_max);
            node_count += result.node_count;
            edge_count += result.edge_count;
            for (i, stat) in result.kind_stats.iter().enumerate() {
                kind_stats[i] += stat;
            }
        }

        if self.delta {
            let store = self.previous.store.as_ref().unwrap();
            let drops = self.drops.lock();
            // The records of the previous delta that are still valid. Those of nodes that were
            // written again or that do not exist anymore would otherwise pile up.
            let rewritten = self.rewritten.lock();
            let is_kept = |i: u32| !rewritten.contains(&i) && drops.binary_search(&i).is_err();
            for (_, range) in store.records.iter().filter(|(i, _)| is_kept(*i)) {
                encoder.emit_raw_bytes(&store.delta_records[range.clone()]);
                node_count += 1;
            }
            // A node that was added by a delta is gone without its record.
            let dropped: Vec<u32> = store
                .dropped
                .iter()
                .chain(drops.iter())
                .copied()
                .filter(|&i| store.is_in_base(i))
                .collect();
            (dropped.len() as u32).encode(&mut encoder);
            for i in dropped {
                i.encode(&mut encoder);
            }
        } else {
            // Encode the number of each dep kind encountered
            for count in kind_stats.iter() {
                count.encode(&mut encoder);
            }
        }

        self.previous.session_count.checked_add(1).unwrap().encode(&mut encoder);

        debug!(?node_max, ?node_count, ?edge_count);
        debug!("position: {:?}", encoder.position());
        IntEncodedWithFixedSize(node_max.try_into().unwrap()).encode(&mut encoder);
        IntEncodedWithFixedSize(node_count.try_into().unwrap()).encode(&mut encoder);
        IntEncodedWithFixedSize(edge_count.try_into().unwrap()).encode(&mut encoder);
        debug!("position: {:?}", encoder.position());
        // Drop the encoder so that nothing is written after the counts.
        let result = encoder.finish();
        if let Ok(position) = result {
            // FIXME(rylev): we hardcode the dep graph file name so we
            // don't need a dependency on rustc_incremental just for that.
            profiler.artifact_size("dep_graph", "dep-graph.bin", position as u64);
        }

        self.print_incremental_info(current, node_count, edge_count);

        if !self.delta
            && store::delta_enabled()
            && result.is_ok()
            && let Some(config) = &self.store_config
            && config.dep_graph_path.exists()
        {
            // Done by `convert_pending_base` once the global context is gone, so that its memory is
            // reused instead of adding to the peak.
            *PENDING_BASE.lock().unwrap() = Some((config.clone(), profiler.clone()));
        }

        result
    }

    /// Turns the complete graph that was just written into a new base with an empty delta.
    #[inline(never)]
    fn convert_to_base(config: &StoreConfig, profiler: &SelfProfilerRef) {
        let start = std::time::Instant::now();
        let convert = || -> std::io::Result<u64> {
            let bytes = std::fs::read(&config.dep_graph_path)?;
            let mut decoder = MemDecoder::new(&bytes, config.header_len + 8)
                .map_err(|()| std::io::Error::other("corrupt dep graph"))?;
            let graph = SerializedDepGraph::decode(&mut decoder, profiler);
            // Any value that differs between bases of the same crate will do; 0 means "no base".
            let base_id = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(1, |d| d.as_nanos() as u64 | 1);
            let _ = std::fs::remove_file(&config.base_path);
            let size = store::write_base(&graph, &config.base_path, base_id)?;

            std::fs::remove_file(&config.dep_graph_path)?;
            let mut encoder = FileEncoder::new(&config.dep_graph_path)?;
            encoder.emit_raw_bytes(&bytes[..config.header_len]);
            encoder.emit_raw_bytes(&base_id.to_le_bytes());
            0u32.encode(&mut encoder);
            graph.session_count.encode(&mut encoder);
            IntEncodedWithFixedSize(graph.index_space_len() as u64).encode(&mut encoder);
            IntEncodedWithFixedSize(0).encode(&mut encoder);
            IntEncodedWithFixedSize(0).encode(&mut encoder);
            encoder.finish().map_err(|(_, e)| e)?;
            Ok(size)
        };
        let size = convert().unwrap_or_else(|e| panic!("writing the dep graph base failed: {e}"));
        if rustc_data_structures::incr_experiments::stats() {
            eprintln!("DG-DELTA wrote base: {} MB in {:?}", size >> 20, start.elapsed());
        }
    }

    fn print_incremental_info(
        &self,
        current: &CurrentDepGraph,
        total_node_count: usize,
        total_edge_count: usize,
    ) {
        if let Some(record_stats) = &self.stats {
            let record_stats = record_stats.lock();
            // `stats` is sorted below so we can allow this lint here.
            #[allow(rustc::potential_query_instability)]
            let mut stats: Vec<_> = record_stats.values().collect();
            stats.sort_by_key(|s| -(s.node_counter as i64));

            const SEPARATOR: &str = "[incremental] --------------------------------\
                                     ----------------------------------------------\
                                     ------------";

            eprintln!("[incremental]");
            eprintln!("[incremental] DepGraph Statistics");
            eprintln!("{SEPARATOR}");
            eprintln!("[incremental]");
            eprintln!("[incremental] Total Node Count: {}", total_node_count);
            eprintln!("[incremental] Total Edge Count: {}", total_edge_count);

            if cfg!(debug_assertions) {
                let total_read_count = current.total_read_count.load(Ordering::Relaxed);
                let total_duplicate_read_count =
                    current.total_duplicate_read_count.load(Ordering::Relaxed);
                eprintln!("[incremental] Total Edge Reads: {total_read_count}");
                eprintln!("[incremental] Total Duplicate Edge Reads: {total_duplicate_read_count}");
            }

            eprintln!("[incremental]");
            eprintln!(
                "[incremental]  {:<36}| {:<17}| {:<12}| {:<17}|",
                "Node Kind", "Node Frequency", "Node Count", "Avg. Edge Count"
            );
            eprintln!("{SEPARATOR}");

            for stat in stats {
                let node_kind_ratio =
                    (100.0 * (stat.node_counter as f64)) / (total_node_count as f64);
                let node_kind_avg_edges = (stat.edge_counter as f64) / (stat.node_counter as f64);

                eprintln!(
                    "[incremental]  {:<36}|{:>16.1}% |{:>12} |{:>17.1} |",
                    format!("{:?}", stat.kind),
                    node_kind_ratio,
                    stat.node_counter,
                    node_kind_avg_edges,
                );
            }

            eprintln!("{SEPARATOR}");
            eprintln!("[incremental]");
        }
    }
}

/// The base that `finish_encoding` left to convert, see `convert_pending_base`.
static PENDING_BASE: std::sync::Mutex<Option<(StoreConfig, SelfProfilerRef)>> =
    std::sync::Mutex::new(None);

/// Whether `convert_pending_base` has work to do, so the global context has to be freed first.
pub fn base_conversion_pending() -> bool {
    PENDING_BASE.lock().unwrap().is_some()
}

/// Turns the complete graph that the first session wrote into a new base with an empty delta.
/// Called after the global context was freed.
pub fn convert_pending_base() {
    if let Some((config, profiler)) = PENDING_BASE.lock().unwrap().take() {
        // The freed context stays resident as free heap chunks, which the large buffers of the
        // conversion don't reuse: give them back first.
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        {
            unsafe extern "C" {
                fn malloc_trim(pad: usize) -> std::ffi::c_int;
            }
            // SAFETY: only releases free memory.
            unsafe { malloc_trim(0) };
        }
        EncoderState::convert_to_base(&config, &profiler);
    }
}

pub(crate) struct GraphEncoder {
    profiler: SelfProfilerRef,
    status: EncoderState,
    /// In-memory copy of the dep graph; only present if `-Zquery-dep-graph` is set.
    retained_graph: Option<Lock<RetainedDepGraph>>,
}

impl GraphEncoder {
    pub(crate) fn new(
        sess: &Session,
        encoder: FileEncoder,
        prev_index_space_len: usize,
        previous: Arc<SerializedDepGraph>,
        store_config: Option<StoreConfig>,
    ) -> Self {
        let retained_graph = sess
            .opts
            .unstable_opts
            .query_dep_graph
            .then(|| Lock::new(RetainedDepGraph::new(prev_index_space_len)));
        // The two reserved nodes must sit at the start of the previous graph, as they always do.
        let identity = push_dg_enabled()
            && prev_index_space_len > 2
            && previous.index_to_node(SerializedDepNodeIndex::from_u32(0)).kind
                == DepKind::AnonZeroDeps
            && previous.index_to_node(SerializedDepNodeIndex::from_u32(1)).kind == DepKind::Red;
        let status = EncoderState::new(
            encoder,
            sess.opts.unstable_opts.incremental_info,
            previous,
            identity,
            store_config,
        );
        GraphEncoder { status, retained_graph, profiler: sess.prof.clone() }
    }

    pub(crate) fn retained_dep_graph(&self) -> Option<RetainedDepGraph> {
        self.retained_graph.as_ref().map(|retained_graph| retained_graph.lock().clone())
    }

    /// Encodes a node that does not exists in the previous graph.
    pub(crate) fn send_new(
        &self,
        node: DepNode,
        value_fingerprint: Fingerprint,
        edges: &[DepNodeIndex],
    ) -> DepNodeIndex {
        let _prof_timer = self.profiler.generic_activity("incr_comp_encode_dep_graph");
        let node = NodeInfo { node, value_fingerprint, edges };
        let mut local = self.status.local.borrow_mut();
        let index = self.status.next_index(&mut *local);
        self.status.bump_index(&mut *local);
        self.status.encode_node(index, &node, &self.retained_graph, &mut *local);
        if self.status.delta {
            self.status.log_change(index, edges);
        }
        index
    }

    /// Encodes a node that exists in the previous graph, but was re-executed.
    ///
    /// This will also ensure the dep node is colored either red or green.
    pub(crate) fn send_and_color(
        &self,
        prev_index: SerializedDepNodeIndex,
        colors: &DepNodeColorMap,
        node: DepNode,
        value_fingerprint: Fingerprint,
        edges: &[DepNodeIndex],
        is_green: bool,
    ) -> DepNodeIndex {
        let _prof_timer = self.profiler.generic_activity("incr_comp_encode_dep_graph");
        let node = NodeInfo { node, value_fingerprint, edges };

        let mut local = self.status.local.borrow_mut();

        if self.identity() {
            // Push mode: a previous-session node keeps its index.
            let index = DepNodeIndex::from_u32(prev_index.as_u32());
            let color = if is_green { DesiredColor::Green { index } } else { DesiredColor::Red };
            match colors.try_set_color(prev_index, color) {
                TrySetColorResult::Success => {}
                TrySetColorResult::AlreadyRed => {
                    panic!("dep node {prev_index:?} is unexpectedly red")
                }
                TrySetColorResult::AlreadyGreen { index } => return index,
            }
            self.status.encoded_prev[prev_index].store(true, Ordering::Relaxed);
            if !is_green {
                self.status.red_log.lock().push(prev_index.as_u32());
            }
            if self.status.delta {
                let previous = &self.status.previous;
                let header = previous.edge_list_indices[prev_index];
                if header.num_edges as usize == edges.len()
                    && previous.value_fingerprint_for_index(prev_index) == value_fingerprint
                    && previous
                        .edge_targets_from(prev_index)
                        .zip(edges)
                        .all(|(a, b)| a.as_u32() == b.as_u32())
                {
                    // Same record as in the previous session.
                    return index;
                }
                self.status.log_change(index, edges);
            }
            local.node_count += 1;
            self.status.encode_node(index, &node, &self.retained_graph, &mut *local);
            return index;
        }

        let index = self.status.next_index(&mut *local);
        let color = if is_green { DesiredColor::Green { index } } else { DesiredColor::Red };

        // Use `try_set_color` to avoid racing when `send_promoted` is called concurrently
        // on the same index.
        match colors.try_set_color(prev_index, color) {
            TrySetColorResult::Success => {}
            TrySetColorResult::AlreadyRed => panic!("dep node {prev_index:?} is unexpectedly red"),
            TrySetColorResult::AlreadyGreen { index } => return index,
        }

        self.status.bump_index(&mut *local);
        self.status.encode_node(index, &node, &self.retained_graph, &mut *local);
        index
    }

    /// Encodes a node that was promoted from the previous graph. It reads the information directly
    /// from the previous dep graph and expects all edges to already have a new dep node index
    /// assigned.
    ///
    /// Tries to mark the dep node green, and returns Some if it is now green,
    /// or None if had already been concurrently marked red.
    #[inline]
    pub(crate) fn send_promoted(
        &self,
        prev_index: SerializedDepNodeIndex,
        colors: &DepNodeColorMap,
        edges: &[DepNodeIndex],
    ) -> Option<DepNodeIndex> {
        let _prof_timer = self.profiler.generic_activity("incr_comp_encode_dep_graph");

        if self.identity() {
            // Push mode: only color the node; it is encoded with its previous edges (which are
            // exactly `edges`, as indices do not change) when it is carried over at the end.
            let index = DepNodeIndex::from_u32(prev_index.as_u32());
            debug_assert!(
                edges.iter().copied().eq(self
                    .status
                    .previous
                    .edge_targets_from(prev_index)
                    .map(|e| DepNodeIndex::from_u32(e.as_u32())))
            );
            return match colors.try_set_color(prev_index, DesiredColor::Green { index }) {
                TrySetColorResult::Success => Some(index),
                TrySetColorResult::AlreadyRed => None,
                TrySetColorResult::AlreadyGreen { index } => Some(index),
            };
        }

        let mut local = self.status.local.borrow_mut();
        let index = self.status.next_index(&mut *local);

        // Use `try_set_color` to avoid racing when `send_promoted` or `send_and_color`
        // is called concurrently on the same index.
        match colors.try_set_color(prev_index, DesiredColor::Green { index }) {
            TrySetColorResult::Success => {
                self.status.bump_index(&mut *local);
                self.status.encode_promoted_node(
                    index,
                    prev_index,
                    &self.retained_graph,
                    &mut *local,
                    edges,
                );
                Some(index)
            }
            TrySetColorResult::AlreadyRed => None,
            TrySetColorResult::AlreadyGreen { index } => Some(index),
        }
    }

    /// Push mode is active: previous-session nodes keep their index.
    #[inline]
    pub(crate) fn identity(&self) -> bool {
        self.status.identity_base > 0
    }

    /// Only a delta to the previous graph is written.
    #[inline]
    pub(crate) fn delta(&self) -> bool {
        self.status.delta
    }

    pub(super) fn take_red_log(&self) -> Vec<u32> {
        mem::take(&mut *self.status.red_log.lock())
    }

    pub(super) fn take_changes(&self) -> Changes {
        mem::take(&mut *self.status.changes.lock())
    }

    pub(super) fn set_drops(&self, drops: Vec<u32>) {
        *self.status.drops.lock() = drops;
    }

    /// Push mode: encodes a node at a fixed index (the reserved singleton nodes).
    pub(crate) fn send_new_at(
        &self,
        index: DepNodeIndex,
        node: DepNode,
        value_fingerprint: Fingerprint,
        edges: &[DepNodeIndex],
    ) {
        if self.status.delta {
            return;
        }
        let node = NodeInfo { node, value_fingerprint, edges };
        let mut local = self.status.local.borrow_mut();
        self.status.encoded_prev[SerializedDepNodeIndex::from_u32(index.as_u32())]
            .store(true, Ordering::Relaxed);
        local.node_count += 1;
        self.status.encode_node(index, &node, &self.retained_graph, &mut *local);
    }

    /// Push mode: was this previous-session node already encoded in this session?
    #[inline]
    pub(crate) fn is_prev_encoded(&self, prev_index: SerializedDepNodeIndex) -> bool {
        self.status.encoded_prev[prev_index].load(Ordering::Relaxed)
    }

    /// Push mode: encodes a previous-session node unchanged (same index, same edges).
    pub(crate) fn send_carried(
        &self,
        prev_index: SerializedDepNodeIndex,
        edge_buf: &mut Vec<DepNodeIndex>,
    ) {
        edge_buf.clear();
        edge_buf.extend(
            self.status
                .previous
                .edge_targets_from(prev_index)
                .map(|e| DepNodeIndex::from_u32(e.as_u32())),
        );
        let mut local = self.status.local.borrow_mut();
        local.node_count += 1;
        self.status.encoded_prev[prev_index].store(true, Ordering::Relaxed);
        self.status.encode_promoted_node(
            DepNodeIndex::from_u32(prev_index.as_u32()),
            prev_index,
            &self.retained_graph,
            &mut *local,
            edge_buf,
        );
    }

    pub(crate) fn finish(&self, current: &CurrentDepGraph) -> FileEncodeResult {
        let _prof_timer = self.profiler.generic_activity("incr_comp_encode_dep_graph_finish");

        self.status.finish(&self.profiler, current)
    }
}
