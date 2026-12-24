use std::cell::RefCell;
use std::collections::hash_map::Entry;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::{fmt, mem};

use rustc_data_structures::fx::{FxHashMap, FxHashSet, FxIndexSet};
use rustc_data_structures::memmap::Mmap;
use rustc_data_structures::sync::{HashMapExt, Lock, RwLock};
use rustc_data_structures::unhash::UnhashMap;
use rustc_data_structures::unord::{UnordMap, UnordSet};
use rustc_hir::def_id::{CrateNum, DefId, DefIndex, LOCAL_CRATE, LocalDefId, StableCrateId};
use rustc_hir::definitions::DefPathHash;
use rustc_index::IndexVec;
use rustc_macros::{Decodable, Encodable};
use rustc_serialize::opaque::{FileEncodeResult, FileEncoder, IntEncodedWithFixedSize, MemDecoder};
use rustc_serialize::{ContextOrd, Decodable, Decoder, Encodable, Encoder};
use rustc_session::Session;
use rustc_span::hygiene::{
    ExpnId, HygieneDecodeContext, HygieneEncodeContext, SyntaxContext, SyntaxContextKey,
};
use rustc_span::{
    BlobDecoder, BytePos, ByteSymbol, CachingSourceMapView, ExpnData, ExpnHash, RelativeBytePos,
    SourceFile, Span, SpanData, SpanDecoder, SpanEncoder, SpanParent, Spanned, StableSourceFileId,
    Symbol, bug,
};

use crate::dep_graph::{DepKind, DepNode, DepNodeIndex, QuerySideEffect, SerializedDepNodeIndex};
use crate::ich::SourceSpanCache;
use crate::mir::interpret::{AllocDecodingSession, AllocDecodingState};
use crate::mir::{self, interpret};
use crate::mono::MonoItem;
use crate::ty::codec::{RefDecodable, TyDecoder, TyEncoder, forward_all_decoder_methods_to};
use crate::ty::{self, Ty, TyCtxt};

const TAG_FILE_FOOTER: u128 = 0xC0FFEE_C0FFEE_C0FFEE_C0FFEE_C0FFEE;

// A normal span encoded with both location information and a `SyntaxContext`
const TAG_FULL_SPAN: u8 = 0;
// A partial span with no location information, encoded only with a `SyntaxContext`
const TAG_PARTIAL_SPAN: u8 = 1;
const TAG_RELATIVE_SPAN: u8 = 2;

const TAG_SYNTAX_CONTEXT: u8 = 0;
const TAG_EXPN_DATA: u8 = 1;

// Tags for encoding Symbols and ByteSymbols
const SYMBOL_STR: u8 = 0;
const SYMBOL_OFFSET: u8 = 1;
const SYMBOL_PREDEFINED: u8 = 2;

const DEF_ID_FULL: u8 = 0;
const DEF_ID_OFFSET: u8 = 1;

/// Provides an interface to incremental compilation data cached from the
/// previous compilation session. This data will eventually include the results
/// of a few selected queries (like `typeck` and `mir_optimized`) and
/// any side effects that have been emitted during a query.
pub struct OnDiskCache {
    // The complete cache data in serialized form.
    serialized_data: RwLock<Option<Mmap>>,

    file_index_to_stable_id: FxHashMap<SourceFileIndex, EncodedSourceFileId>,

    // Caches that are populated lazily during decoding.
    file_index_to_file: Lock<FxHashMap<SourceFileIndex, Arc<SourceFile>>>,

    /// For query dep nodes that have a disk-cached return value, maps the node
    /// index to the position of its serialized value in `serialized_data`.
    query_values_index: FxHashMap<SerializedDepNodeIndex, AbsoluteBytePos>,

    /// For `DepKind::SideEffect` dep nodes, maps the node index to the position
    /// of its serialized [`QuerySideEffect`] in `serialized_data`.
    side_effects_index: FxHashMap<SerializedDepNodeIndex, AbsoluteBytePos>,

    alloc_decoding_state: AllocDecodingState,

    // A map from syntax context ids to the position of their associated
    // `SyntaxContextData`. We use a `u32` instead of a `SyntaxContext`
    // to represent the fact that we are storing *encoded* ids. When we decode
    // a `SyntaxContext`, a new id will be allocated from the global `HygieneData`,
    // which will almost certainly be different than the serialized id.
    syntax_contexts: FxHashMap<u32, AbsoluteBytePos>,
    // A map from the `DefPathHash` of an `ExpnId` to the position
    // of their associated `ExpnData`. Ideally, we would store a `DefId`,
    // but we need to decode this before we've constructed a `TyCtxt` (which
    // makes it difficult to decode a `DefId`).

    // Note that these `DefPathHashes` correspond to both local and foreign
    // `ExpnData` (e.g `ExpnData.krate` may not be `LOCAL_CRATE`). Alternatively,
    // we could look up the `ExpnData` from the metadata of foreign crates,
    // but it seemed easier to have `OnDiskCache` be independent of the `CStore`.
    expn_data: UnhashMap<ExpnHash, AbsoluteBytePos>,
    // Additional information used when decoding hygiene data.
    hygiene_context: HygieneDecodeContext,
    // Maps `ExpnHash`es to their raw value from the *previous*
    // compilation session. This is used as an initial 'guess' when
    // we try to map an `ExpnHash` to its value in the current
    // compilation session.
    foreign_expn_data: UnhashMap<ExpnHash, u32>,

    /// Where the footer starts.
    footer_pos: usize,
    /// See `Footer::depth`.
    footer_depth: u32,
    /// The end of the data when the file was last written from scratch.
    base_len: usize,

    /// The mono item graph of this session has to be written.
    write_mono_graph: AtomicBool,

    /// See [`Self::keep_old_value`].
    kept: Lock<FxHashSet<SerializedDepNodeIndex>>,
}

/// Experimental (`-Zincremental-cache-delta`, needs `-Zincremental-push-dep-graph`): the cache file
/// of the previous session is copied, and only new and changed values are appended to it.
/// Everything in the file is addressed by absolute position, so the old data stays valid. Values
/// that are no longer needed are only removed from the index, until the file is written from
/// scratch again.
pub fn cache_delta_enabled(tcx: TyCtxt<'_>) -> bool {
    rustc_data_structures::incr_experiments::cache_delta() && tcx.dep_graph.keeps_prev_indices()
}

// This type is used only for serialization and deserialization.
#[derive(Encodable, Decodable)]
struct Footer {
    file_index_to_stable_id: FxHashMap<SourceFileIndex, EncodedSourceFileId>,
    query_values_index: Vec<(SerializedDepNodeIndex, AbsoluteBytePos)>,
    side_effects_index: Vec<(SerializedDepNodeIndex, AbsoluteBytePos)>,
    // The location of all allocations.
    // Most uses only need values up to u32::MAX, but benchmarking indicates that we can use a u64
    // without measurable overhead. This permits larger const allocations without ICEing.
    interpret_alloc_index: Vec<u64>,
    // See `OnDiskCache.syntax_contexts`
    syntax_contexts: FxHashMap<u32, AbsoluteBytePos>,
    // See `OnDiskCache.expn_data`
    expn_data: UnhashMap<ExpnHash, AbsoluteBytePos>,
    foreign_expn_data: UnhashMap<ExpnHash, u32>,
    // See `OnDiskCache.base_len`
    base_len: u64,
    /// If not zero, this footer only has what changed since the footer at this position: the
    /// values that it removes from the index of that footer, and new entries in every table.
    previous_footer: u64,
    /// The number of footers before this one that it builds on.
    depth: u32,
    removed_values: Vec<SerializedDepNodeIndex>,
    removed_side_effects: Vec<SerializedDepNodeIndex>,
}

/// After this many footers that only have what changed, a complete one is written, so that loading
/// does not have to go through too many of them.
const MAX_FOOTER_DEPTH: u32 = 16;

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug, Encodable, Decodable)]
struct SourceFileIndex(u32);

// this is never used by the on disk cache, since it is not required to be deterministic
impl<E> ContextOrd<E> for SourceFileIndex {}

#[derive(Copy, Clone, Debug, Hash, Eq, PartialEq, Encodable, Decodable)]
struct AbsoluteBytePos(u64);

impl AbsoluteBytePos {
    #[inline]
    fn new(pos: usize) -> AbsoluteBytePos {
        AbsoluteBytePos(pos.try_into().expect("Incremental cache file size overflowed u64."))
    }

    #[inline]
    fn to_usize(self) -> usize {
        self.0 as usize
    }
}

#[derive(Encodable, Decodable, Clone, Debug, PartialEq, Eq, Hash)]
struct EncodedSourceFileId {
    stable_source_file_id: StableSourceFileId,
    stable_crate_id: StableCrateId,
}

impl EncodedSourceFileId {
    #[inline]
    fn new(tcx: TyCtxt<'_>, file: &SourceFile) -> EncodedSourceFileId {
        EncodedSourceFileId {
            stable_source_file_id: file.stable_id,
            stable_crate_id: tcx.stable_crate_id(file.cnum),
        }
    }
}

/// The cache file is only written from scratch when the user asks for it, or when it is larger than
/// this.
const MAX_APPENDED_LEN: usize = 2 << 30;

/// Whether the user asked for the incremental files to be written from scratch, without what is no
/// longer used: `-Zincremental-compact=all`, or only one of them with `cache` or `graph`.
pub(crate) fn compaction_requested(file: &str) -> bool {
    match file {
        "cache" => rustc_data_structures::incr_experiments::compact_cache(),
        "graph" => rustc_data_structures::incr_experiments::compact_graph(),
        _ => false,
    }
}

impl OnDiskCache {
    /// Creates a new `OnDiskCache` instance from the serialized data in `data`.
    ///
    /// The serialized cache has some basic integrity checks, if those checks indicate that the
    /// on-disk data is corrupt, an error is returned.
    #[allow(rustc::potential_query_instability)] // only fills maps
    pub fn new(sess: &Session, data: Mmap, start_pos: usize) -> Result<Self, ()> {
        assert!(sess.opts.incremental.is_some());

        let mut decoder = MemDecoder::new(&data, start_pos)?;

        // Decode the *position* of the footer, which can be found in the
        // last 8 bytes of the file.
        let footer_pos = decoder
            .with_position(decoder.len() - IntEncodedWithFixedSize::ENCODED_SIZE, |decoder| {
                IntEncodedWithFixedSize::decode(decoder).0 as usize
            });
        // Decode the file footer, which contains all the lookup tables, etc., and the footers that
        // it builds on.
        let mut footers: Vec<Footer> = vec![
            decoder.with_position(footer_pos, |decoder| decode_tagged(decoder, TAG_FILE_FOOTER)),
        ];
        while let pos @ 1.. = footers.last().unwrap().previous_footer {
            footers
                .push(decoder.with_position(pos as usize, |decoder| {
                    decode_tagged(decoder, TAG_FILE_FOOTER)
                }));
        }
        let footer_depth = footers[0].depth;
        let mut layers = footers.into_iter().rev();
        let base = layers.next().unwrap();
        let mut file_index_to_stable_id = base.file_index_to_stable_id;
        let mut query_values_index: FxHashMap<_, _> = base.query_values_index.into_iter().collect();
        let mut side_effects_index: FxHashMap<_, _> = base.side_effects_index.into_iter().collect();
        let mut interpret_alloc_index = base.interpret_alloc_index;
        let mut syntax_contexts = base.syntax_contexts;
        let mut expn_data = base.expn_data;
        let mut foreign_expn_data = base.foreign_expn_data;
        let mut base_len = base.base_len;
        for layer in layers {
            for i in &layer.removed_values {
                query_values_index.remove(i);
            }
            for i in &layer.removed_side_effects {
                side_effects_index.remove(i);
            }
            query_values_index.extend(layer.query_values_index);
            side_effects_index.extend(layer.side_effects_index);
            file_index_to_stable_id.extend(layer.file_index_to_stable_id);
            interpret_alloc_index.extend(layer.interpret_alloc_index);
            syntax_contexts.extend(layer.syntax_contexts);
            expn_data.extend(layer.expn_data);
            foreign_expn_data.extend(layer.foreign_expn_data);
            base_len = layer.base_len;
        }

        Ok(Self {
            serialized_data: RwLock::new(Some(data)),
            file_index_to_stable_id,
            file_index_to_file: Default::default(),
            query_values_index,
            side_effects_index,
            alloc_decoding_state: AllocDecodingState::new(interpret_alloc_index),
            syntax_contexts,
            expn_data,
            foreign_expn_data,
            footer_pos,
            footer_depth,
            base_len: base_len as usize,
            write_mono_graph: AtomicBool::new(false),
            kept: Default::default(),
            hygiene_context: Default::default(),
        })
    }

    pub fn new_empty() -> Self {
        Self {
            serialized_data: RwLock::new(None),
            file_index_to_stable_id: Default::default(),
            file_index_to_file: Default::default(),
            query_values_index: Default::default(),
            side_effects_index: Default::default(),
            alloc_decoding_state: AllocDecodingState::new(Vec::new()),
            syntax_contexts: FxHashMap::default(),
            expn_data: UnhashMap::default(),
            foreign_expn_data: UnhashMap::default(),
            footer_pos: 0,
            footer_depth: 0,
            base_len: 0,
            write_mono_graph: AtomicBool::new(false),
            kept: Default::default(),
            hygiene_context: Default::default(),
        }
    }

    /// Release the serialized backing `Mmap`.
    pub fn close_serialized_data_mmap(&self) {
        // Obtain a write lock, and replace the mmap with None to drop it.
        *self.serialized_data.write() = None;
    }

    /// The position to append at, if this session should only append to the previous cache file:
    /// its end, so that its footers stay valid for the footer of this session to build on.
    pub fn append_position(&self, tcx: TyCtxt<'_>) -> Option<usize> {
        let len = self.serialized_data.read().as_ref()?.len();
        (cache_delta_enabled(tcx) && len <= MAX_APPENDED_LEN && !compaction_requested("cache"))
            .then_some(len)
    }

    pub fn set_write_mono_graph(&self) {
        self.write_mono_graph.store(true, Ordering::Relaxed);
    }

    /// Decodes something that the previous session wrote outside of a query value.
    pub(crate) fn decode_at<'tcx, T>(&self, tcx: TyCtxt<'tcx>, pos: u64) -> T
    where
        T: for<'a> Decodable<CacheDecoder<'a, 'tcx>>,
    {
        assert_ne!(pos, 0);
        self.with_decoder(tcx, AbsoluteBytePos(pos), |decoder| T::decode(decoder))
    }

    /// Like `decode_at`, for `len` values that were written one after another.
    pub(crate) fn decode_many_at<'tcx, T>(
        &self,
        tcx: TyCtxt<'tcx>,
        pos: u64,
        len: usize,
        mut f: impl FnMut(T),
    ) where
        T: for<'a> Decodable<CacheDecoder<'a, 'tcx>>,
    {
        assert_ne!(pos, 0);
        self.with_decoder(tcx, AbsoluteBytePos(pos), |decoder| {
            for _ in 0..len {
                f(T::decode(decoder));
            }
        })
    }

    /// The query was executed again, but the stored value is still the same. Only has an effect if
    /// this session appends to the old cache file.
    pub fn keep_old_value(&self, index: SerializedDepNodeIndex) {
        self.kept.lock().insert(index);
    }

    fn is_valid(&self, tcx: TyCtxt<'_>, index: SerializedDepNodeIndex) -> bool {
        tcx.dep_graph.prev_value_is_valid(index) || self.kept.lock().contains(&index)
    }

    /// Checks that the values that a footer that only has what changed removes from the index are
    /// those that `is_valid` rejects.
    #[allow(rustc::potential_query_instability)] // sorted
    fn verify_removed(
        &self,
        tcx: TyCtxt<'_>,
        removed_values: &[SerializedDepNodeIndex],
        removed_side_effects: &[SerializedDepNodeIndex],
    ) {
        for (index, removed) in [
            (&self.query_values_index, removed_values),
            (&self.side_effects_index, removed_side_effects),
        ] {
            let mut expected: Vec<_> =
                index.keys().copied().filter(|&i| !self.is_valid(tcx, i)).collect();
            expected.sort_unstable_by_key(|i| i.as_u32());
            assert_eq!(expected, removed, "removed cache entries");
        }
    }

    pub(crate) fn has_query_value(&self, index: SerializedDepNodeIndex) -> bool {
        self.query_values_index.contains_key(&index)
    }

    /// Serialize the current-session data that will be loaded by [`OnDiskCache`]
    /// in a subsequent incremental compilation session.
    ///
    /// With `append`, `encoder` continues a copy of the previous cache file.
    #[allow(rustc::potential_query_instability)] // the order of the index does not matter
    pub fn serialize(tcx: TyCtxt<'_>, encoder: FileEncoder, append: bool) -> FileEncodeResult {
        // Serializing the `DepGraph` should not modify it.
        tcx.dep_graph.with_ignore(|| {
            let start = std::time::Instant::now();
            let start_pos = encoder.position();
            let old = tcx.query_system.on_disk_cache.as_ref().filter(|_| append);
            // Ids of the appended data start after those of the old data.
            let file_base = old
                .and_then(|o| o.file_index_to_stable_id.keys().map(|i| i.0 + 1).max())
                .unwrap_or(0);
            let ctxt_base =
                old.map(|o| o.syntax_contexts.keys().copied().max().unwrap_or(0) + 1);
            let alloc_base = old.map_or(0, |o| o.alloc_decoding_state.data_offsets().len());

            // Allocate `SourceFileIndex`es.
            let (file_to_file_index, mut file_index_to_stable_id) = {
                let files = tcx.sess.source_map().files();
                let mut file_to_file_index =
                    FxHashMap::with_capacity_and_hasher(files.len(), Default::default());
                let mut file_index_to_stable_id =
                    FxHashMap::with_capacity_and_hasher(files.len(), Default::default());

                // Files that the old data refers to keep their index, so that the table does not
                // grow with every session.
                let old_indices: FxHashMap<_, _> = old
                    .iter()
                    .flat_map(|o| o.file_index_to_stable_id.iter().map(|(&i, id)| (id, i)))
                    .collect();

                for (index, file) in files.iter().enumerate() {
                    let source_file_id = EncodedSourceFileId::new(tcx, file);
                    let index = old_indices
                        .get(&source_file_id)
                        .copied()
                        .unwrap_or(SourceFileIndex(file_base + index as u32));
                    let file_ptr: *const SourceFile = &raw const **file;
                    file_to_file_index.insert(file_ptr, index);
                    file_index_to_stable_id.insert(index, source_file_id);
                }

                (file_to_file_index, file_index_to_stable_id)
            };

            let mut encoder = CacheEncoder {
                tcx,
                append,
                alloc_base,
                next_ctxt: ctxt_base,
                ctxt_ids: Default::default(),
                encoder,
                type_shorthands: Default::default(),
                predicate_shorthands: Default::default(),
                def_id_shorthands: Default::default(),
                interpret_allocs: Default::default(),
                caching_source_map_view: CachingSourceMapView::new(tcx.sess.source_map()),
                next_file_index: file_base + file_to_file_index.len() as u32,
                late_files: Vec::new(),
                file_to_file_index,
                hygiene_context: Default::default(),
                symbol_index_table: Default::default(),
                source_span_cache: Default::default(),
                query_values_index: Default::default(),
                side_effects_index: Default::default(),
            };

            // The parts of the mono item graph are stored outside of it, so that those that did not
            // change can be kept. Writing the whole file needs the old graph as well.
            if let Some(cache) = &tcx.query_system.on_disk_cache
                && (cache.write_mono_graph.load(Ordering::Relaxed)
                    || !append
                        && tcx
                            .dep_graph
                            .prev_index_of(&DepNode::new_no_params(tcx, DepKind::mono_item_graph))
                            .is_some_and(|i| cache.has_query_value(i) && cache.is_valid(tcx, i)))
            {
                tcx.mono_item_graph(()).encode_parts(&mut encoder);
            }

            // Encode query return values.
            tcx.sess.time("encode_query_values", || {
                tcx.encode_query_values(&mut encoder);
            });

            // Encode side effects.
            for (&dep_node_index, side_effect) in tcx.query_system.side_effects.borrow().iter() {
                encoder.encode_side_effect(dep_node_index, side_effect);
            }

            let mut interpret_alloc_index = {
                let mut interpret_alloc_index = Vec::new();
                let mut n = 0;
                loop {
                    let new_n = encoder.interpret_allocs.len();
                    // If we have found new IDs, serialize those too.
                    if n == new_n {
                        // Otherwise, abort.
                        break;
                    }
                    interpret_alloc_index.reserve(new_n - n);
                    for idx in n..new_n {
                        let id = encoder.interpret_allocs[idx];
                        let pos: u64 = encoder.position().try_into().unwrap();
                        interpret_alloc_index.push(pos);
                        interpret::specialized_encode_alloc_id(&mut encoder, tcx, id);
                    }
                    n = new_n;
                }
                interpret_alloc_index
            };

            let mut syntax_contexts = FxHashMap::default();
            let mut expn_data = UnhashMap::default();
            let mut foreign_expn_data = UnhashMap::default();

            // Encode all hygiene data (`SyntaxContextData` and `ExpnData`) from the current
            // session.

            HygieneEncodeContext::encode(
                &Rc::clone(&encoder.hygiene_context),
                &mut encoder,
                |encoder, ctxt, ctxt_data| {
                    let pos = AbsoluteBytePos::new(encoder.position());
                    encoder.encode_tagged(TAG_SYNTAX_CONTEXT, ctxt_data);
                    let id = encoder.syntax_context_id(ctxt);
                    syntax_contexts.insert(id, pos);
                },
                |encoder, expn_id, data, hash| {
                    if expn_id.krate == LOCAL_CRATE {
                        let pos = AbsoluteBytePos::new(encoder.position());
                        encoder.encode_tagged(TAG_EXPN_DATA, data.expect("local expn"));
                        expn_data.insert(hash, pos);
                    } else {
                        foreign_expn_data.insert(hash, expn_id.local_id.as_u32());
                    }
                },
            );

            // Encode the file footer.
            let footer_pos = encoder.position() as u64;
            let mut query_values_index = mem::take(&mut encoder.query_values_index);
            let mut side_effects_index = mem::take(&mut encoder.side_effects_index);
            file_index_to_stable_id.extend(mem::take(&mut encoder.late_files));
            let (new_values, new_effects) = (query_values_index.len(), side_effects_index.len());
            // Only write what changed, if the old footers are not too many, and if it is known
            // which old values are no longer valid without checking each of them.
            let layer = old.filter(|old| old.footer_depth < MAX_FOOTER_DEPTH).and_then(|old| {
                tcx.dep_graph.prev_nodes_with_invalid_values().map(|invalid| (old, invalid))
            });
            let (mut removed_values, mut removed_side_effects) = (Vec::new(), Vec::new());
            if let Some((old, invalid)) = &layer {
                let kept = old.kept.lock();
                for &i in invalid {
                    if kept.contains(&i) {
                        continue;
                    }
                    if old.query_values_index.contains_key(&i) {
                        removed_values.push(i);
                    }
                    if old.side_effects_index.contains_key(&i) {
                        removed_side_effects.push(i);
                    }
                }
                drop(kept);
                removed_values.sort_unstable_by_key(|i| i.as_u32());
                removed_side_effects.sort_unstable_by_key(|i| i.as_u32());
                if cfg!(debug_assertions) || rustc_data_structures::incr_experiments::verify() {
                    old.verify_removed(tcx, &removed_values, &removed_side_effects);
                }
            } else if let Some(old) = old {
                // Keep what is still valid. Values that were encoded again are not (see
                // `CacheEncoder::is_kept`), so there are no duplicates.
                let keep = |&(i, _): &(SerializedDepNodeIndex, AbsoluteBytePos)| {
                    old.is_valid(tcx, i)
                };
                query_values_index
                    .extend(old.query_values_index.iter().map(|(&i, &pos)| (i, pos)).filter(keep));
                side_effects_index
                    .extend(old.side_effects_index.iter().map(|(&i, &pos)| (i, pos)).filter(keep));
                for (i, id) in &old.file_index_to_stable_id {
                    file_index_to_stable_id.insert(*i, id.clone());
                }
                let mut allocs = old.alloc_decoding_state.data_offsets().to_vec();
                allocs.append(&mut interpret_alloc_index);
                interpret_alloc_index = allocs;
                syntax_contexts.extend(old.syntax_contexts.iter().map(|(&k, &v)| (k, v)));
                for (&hash, &pos) in &old.expn_data {
                    expn_data.entry(hash).or_insert(pos);
                }
                for (&hash, &id) in &old.foreign_expn_data {
                    foreign_expn_data.entry(hash).or_insert(id);
                }
            }
            let total_values = query_values_index.len();
            let removed = removed_values.len() + removed_side_effects.len();
            let base_len = old.map_or(footer_pos, |o| o.base_len as u64);
            let previous_footer = layer.as_ref().map_or(0, |(old, _)| old.footer_pos as u64);
            let depth = layer.as_ref().map_or(0, |(old, _)| old.footer_depth + 1);
            encoder.encode_tagged(
                TAG_FILE_FOOTER,
                &Footer {
                    file_index_to_stable_id,
                    query_values_index,
                    side_effects_index,
                    interpret_alloc_index,
                    syntax_contexts,
                    expn_data,
                    foreign_expn_data,
                    base_len,
                    previous_footer,
                    depth,
                    removed_values,
                    removed_side_effects,
                },
            );
            if rustc_data_structures::incr_experiments::stats() {
                eprintln!(
                    "CACHE-DELTA {}: {new_values} values and {new_effects} side effects written, {} KB; \
                     {total_values} values in the index, footer {} KB (depth {depth}, {removed} \
                     removed); data {} KB, base {} KB; {:?}",
                    if append { "append" } else { "full" },
                    (footer_pos as usize - start_pos) >> 10,
                    (encoder.position() - footer_pos as usize) >> 10,
                    footer_pos >> 10,
                    base_len >> 10,
                    start.elapsed(),
                );
            }

            // Encode the position of the footer as the last 8 bytes of the
            // file so we know where to look for it.
            IntEncodedWithFixedSize(footer_pos).encode(&mut encoder.encoder);

            // DO NOT WRITE ANYTHING TO THE ENCODER AFTER THIS POINT! The address
            // of the footer must be the last thing in the data stream.

            encoder.finish()
        })
    }

    /// Loads a `QuerySideEffect` created during the previous compilation session.
    pub(crate) fn load_side_effect(
        &self,
        tcx: TyCtxt<'_>,
        dep_node_index: SerializedDepNodeIndex,
    ) -> Option<QuerySideEffect> {
        let side_effect: Option<QuerySideEffect> =
            self.load_indexed(tcx, dep_node_index, &self.side_effects_index);
        side_effect
    }

    /// Returns the disk-cached query return value for the given node, if there is one.
    pub fn try_load_query_value<'tcx, T>(
        &self,
        tcx: TyCtxt<'tcx>,
        dep_node_index: SerializedDepNodeIndex,
    ) -> Option<T>
    where
        T: for<'a> Decodable<CacheDecoder<'a, 'tcx>>,
    {
        self.load_indexed(tcx, dep_node_index, &self.query_values_index)
    }

    fn load_indexed<'tcx, T>(
        &self,
        tcx: TyCtxt<'tcx>,
        dep_node_index: SerializedDepNodeIndex,
        index: &FxHashMap<SerializedDepNodeIndex, AbsoluteBytePos>,
    ) -> Option<T>
    where
        T: for<'a> Decodable<CacheDecoder<'a, 'tcx>>,
    {
        let pos = index.get(&dep_node_index).copied()?;
        let value = self.with_decoder(tcx, pos, |decoder| decode_tagged(decoder, dep_node_index));
        Some(value)
    }

    fn with_decoder<'a, 'tcx, T, F: for<'s> FnOnce(&mut CacheDecoder<'s, 'tcx>) -> T>(
        &self,
        tcx: TyCtxt<'tcx>,
        pos: AbsoluteBytePos,
        f: F,
    ) -> T
    where
        T: Decodable<CacheDecoder<'a, 'tcx>>,
    {
        let serialized_data = self.serialized_data.read();
        let mut decoder = CacheDecoder {
            tcx,
            opaque: MemDecoder::new(serialized_data.as_deref().unwrap_or(&[]), pos.to_usize())
                .unwrap(),
            file_index_to_file: &self.file_index_to_file,
            file_index_to_stable_id: &self.file_index_to_stable_id,
            alloc_decoding_session: self.alloc_decoding_state.new_decoding_session(),
            syntax_contexts: &self.syntax_contexts,
            expn_data: &self.expn_data,
            foreign_expn_data: &self.foreign_expn_data,
            hygiene_context: &self.hygiene_context,
            source_span_cache: SourceSpanCache::default(),
        };
        f(&mut decoder)
    }
}

//- DECODING -------------------------------------------------------------------

/// A decoder that can read from the incremental compilation cache. It is similar to the one
/// we use for crate metadata decoding in that it can rebase spans and eventually
/// will also handle things that contain `Ty` instances.
pub struct CacheDecoder<'a, 'tcx> {
    tcx: TyCtxt<'tcx>,
    opaque: MemDecoder<'a>,
    file_index_to_file: &'a Lock<FxHashMap<SourceFileIndex, Arc<SourceFile>>>,
    file_index_to_stable_id: &'a FxHashMap<SourceFileIndex, EncodedSourceFileId>,
    alloc_decoding_session: AllocDecodingSession<'a>,
    syntax_contexts: &'a FxHashMap<u32, AbsoluteBytePos>,
    expn_data: &'a UnhashMap<ExpnHash, AbsoluteBytePos>,
    foreign_expn_data: &'a UnhashMap<ExpnHash, u32>,
    hygiene_context: &'a HygieneDecodeContext,
    source_span_cache: SourceSpanCache,
}

impl<'a, 'tcx> CacheDecoder<'a, 'tcx> {
    #[inline]
    fn file_index_to_file(&self, index: SourceFileIndex) -> Arc<SourceFile> {
        let CacheDecoder { tcx, file_index_to_file, file_index_to_stable_id, .. } = *self;

        Arc::clone(file_index_to_file.borrow_mut().entry(index).or_insert_with(|| {
            let source_file_id = &file_index_to_stable_id[&index];
            let source_file_cnum = tcx.stable_crate_id_to_crate_num(source_file_id.stable_crate_id);

            // If this `SourceFile` is from a foreign crate, then make sure
            // that we've imported all of the source files from that crate.
            // This has usually already been done during macro invocation.
            // However, when encoding query results like `TypeckResults`,
            // we might encode an `AdtDef` for a foreign type (because it
            // was referenced in the body of the function). There is no guarantee
            // that we will load the source files from that crate during macro
            // expansion, so we use `import_source_files` to ensure that the foreign
            // source files are actually imported before we call `source_file_by_stable_id`.
            if source_file_cnum != LOCAL_CRATE {
                self.tcx.import_source_files(source_file_cnum);
            }

            tcx.sess
                .source_map()
                .source_file_by_stable_id(source_file_id.stable_source_file_id)
                .expect("failed to lookup `SourceFile` in new context")
        }))
    }

    // copy&paste impl from rustc_metadata
    #[inline]
    fn decode_symbol_or_byte_symbol<S>(
        &mut self,
        new_from_index: impl Fn(u32) -> S,
        read_and_intern_str_or_byte_str_this: impl Fn(&mut Self) -> S,
        read_and_intern_str_or_byte_str_opaque: impl Fn(&mut MemDecoder<'a>) -> S,
    ) -> S {
        let tag = self.read_u8();

        match tag {
            SYMBOL_STR => read_and_intern_str_or_byte_str_this(self),
            SYMBOL_OFFSET => {
                // read str offset
                let pos = self.read_usize();

                // move to str offset and read
                self.opaque.with_position(pos, |d| read_and_intern_str_or_byte_str_opaque(d))
            }
            SYMBOL_PREDEFINED => new_from_index(self.read_u32()),
            _ => unreachable!(),
        }
    }
}

// Decodes something that was encoded with `encode_tagged()` and verify that the
// tag matches and the correct amount of bytes was read.
fn decode_tagged<D, T, V>(decoder: &mut D, expected_tag: T) -> V
where
    T: Decodable<D> + Eq + fmt::Debug,
    V: Decodable<D>,
    D: Decoder,
{
    let start_pos = decoder.position();

    let actual_tag = T::decode(decoder);
    assert_eq!(actual_tag, expected_tag);
    let value = V::decode(decoder);
    let end_pos = decoder.position();

    let expected_len: u64 = Decodable::decode(decoder);
    assert_eq!((end_pos - start_pos) as u64, expected_len);

    value
}

impl<'a, 'tcx> TyDecoder for CacheDecoder<'a, 'tcx> {
    const CLEAR_CROSS_CRATE: bool = false;

    fn cached_ty_for_shorthand<F>(&mut self, shorthand: usize, or_insert_with: F) -> Ty<'tcx>
    where
        F: FnOnce(&mut Self) -> Ty<'tcx>,
    {
        let tcx = self.tcx;

        let cache_key = ty::CReaderCacheKey { cnum: None, pos: shorthand };

        if let Some(&ty) = tcx.caches.ty_rcache.borrow().get(&cache_key) {
            return ty;
        }

        let ty = or_insert_with(self);
        // This may overwrite the entry, but it should overwrite with the same value.
        tcx.caches.ty_rcache.borrow_mut().insert_same(cache_key, ty);
        ty
    }

    fn with_position<F, R>(&mut self, pos: usize, f: F) -> R
    where
        F: FnOnce(&mut Self) -> R,
    {
        debug_assert!(pos < self.opaque.len());

        let new_opaque = self.opaque.split_at(pos);
        let old_opaque = mem::replace(&mut self.opaque, new_opaque);
        let r = f(self);
        self.opaque = old_opaque;
        r
    }

    fn decode_alloc_id(&mut self) -> interpret::AllocId {
        let alloc_decoding_session = self.alloc_decoding_session;
        alloc_decoding_session.decode_alloc_id(self)
    }
}

impl<'a, 'tcx> rustc_type_ir::InternerDecoder for CacheDecoder<'a, 'tcx> {
    type Interner = TyCtxt<'tcx>;

    #[inline]
    fn interner(&self) -> Self::Interner {
        self.tcx
    }
}

impl<'a, 'tcx> Decoder for CacheDecoder<'a, 'tcx> {
    forward_all_decoder_methods_to!(|self| self.opaque);
}

// This ensures that the `Decodable<opaque::Decoder>::decode` specialization for `Vec<u8>` is used
// when a `CacheDecoder` is passed to `Decodable::decode`. Unfortunately, we have to manually opt
// into specializations this way, given how `CacheDecoder` and the decoding traits currently work.
impl<'a, 'tcx> Decodable<CacheDecoder<'a, 'tcx>> for Vec<u8> {
    fn decode(d: &mut CacheDecoder<'a, 'tcx>) -> Self {
        Decodable::decode(&mut d.opaque)
    }
}

impl<'a, 'tcx> SpanDecoder for CacheDecoder<'a, 'tcx> {
    fn decode_syntax_context(&mut self) -> SyntaxContext {
        let syntax_contexts = self.syntax_contexts;
        rustc_span::hygiene::decode_syntax_context(
            self,
            self.hygiene_context,
            |this, external_ctxt| {
                // This closure is invoked if we haven't already decoded the data for the `SyntaxContext` we are deserializing.
                // We look up the position of the associated `SyntaxData` and decode it.
                let pos = syntax_contexts.get(&external_ctxt.as_u32()).unwrap();
                this.with_position(pos.to_usize(), |decoder| {
                    let data: SyntaxContextKey = decode_tagged(decoder, TAG_SYNTAX_CONTEXT);
                    data
                })
            },
        )
    }

    fn decode_expn_id(&mut self) -> ExpnId {
        let hash = ExpnHash::decode(self);
        if hash.is_root() {
            return ExpnId::root();
        }

        if let Some(expn_id) = ExpnId::from_hash(hash) {
            return expn_id;
        }

        let krate = self.tcx.stable_crate_id_to_crate_num(hash.stable_crate_id());

        let expn_id = if krate == LOCAL_CRATE {
            // We look up the position of the associated `ExpnData` and decode it.
            let pos = self
                .expn_data
                .get(&hash)
                .unwrap_or_else(|| panic!("Bad hash {:?} (map {:?})", hash, self.expn_data));

            let data: ExpnData =
                self.with_position(pos.to_usize(), |decoder| decode_tagged(decoder, TAG_EXPN_DATA));
            let expn_id = rustc_span::hygiene::register_local_expn_id(data, hash);

            #[cfg(debug_assertions)]
            {
                use rustc_data_structures::stable_hash::{StableHash, StableHasher};
                let local_hash = self.tcx.with_stable_hashing_context(|mut hcx| {
                    let mut hasher = StableHasher::new();
                    expn_id.expn_data().stable_hash(&mut hcx, &mut hasher);
                    hasher.finish()
                });
                debug_assert_eq!(hash.local_hash(), local_hash);
            }

            expn_id
        } else {
            let index_guess = self.foreign_expn_data[&hash];
            self.tcx.expn_hash_to_expn_id(krate, index_guess, hash)
        };

        debug_assert_eq!(expn_id.krate, krate);
        expn_id
    }

    fn decode_span(&mut self) -> Span {
        let ctxt = SyntaxContext::decode(self);
        let (parent, foreign_lo) = match Option::<DefId>::decode(self) {
            None => (None, None),
            Some(def_id) => match def_id.as_local() {
                Some(def_id) => (Some(SpanParent::local(def_id)), None),
                None => {
                    let (parent, lo) = foreign_span_parent(self.tcx, def_id);
                    (Some(parent), Some(lo))
                }
            },
        };
        let tag: u8 = Decodable::decode(self);

        let (lo, hi) = match tag {
            TAG_PARTIAL_SPAN => (BytePos(0), BytePos(0)),
            TAG_RELATIVE_SPAN => {
                let dlo = u32::decode(self);
                let dto = u32::decode(self);

                let enclosing_lo = foreign_lo.unwrap_or_else(|| {
                    let parent = parent.unwrap().as_local().unwrap();
                    self.source_span_cache.lookup(parent, &self.tcx.untracked().source_span).lo
                });
                (
                    BytePos(enclosing_lo.0.wrapping_add(dlo)),
                    BytePos(enclosing_lo.0.wrapping_add(dto)),
                )
            }
            TAG_FULL_SPAN => {
                let file_lo_index = SourceFileIndex::decode(self);
                let line_lo = usize::decode(self);
                let col_lo = RelativeBytePos::decode(self);
                let len = BytePos::decode(self);

                let file_lo = self.file_index_to_file(file_lo_index);
                let lo = file_lo.lines()[line_lo - 1] + col_lo;
                let lo = file_lo.absolute_position(lo);
                let hi = lo + len;
                (lo, hi)
            }
            _ => unreachable!(),
        };

        Span::new(lo, hi, ctxt, parent)
    }

    fn decode_crate_num(&mut self) -> CrateNum {
        let stable_id = StableCrateId::decode(self);
        let cnum = self.tcx.stable_crate_id_to_crate_num(stable_id);
        cnum
    }

    // Both the `CrateNum` and the `DefIndex` of a `DefId` can change in between two
    // compilation sessions. We use the `DefPathHash`, which is stable across
    // sessions, to map the old `DefId` to the new one.
    fn decode_def_id(&mut self) -> DefId {
        // Load the `DefPathHash` which is was we encoded the `DefId` as.
        let def_path_hash = match self.read_u8() {
            DEF_ID_FULL => DefPathHash::decode(self),
            DEF_ID_OFFSET => {
                let pos = self.read_usize();
                self.opaque.with_position(pos, |decoder| DefPathHash::decode(decoder))
            }
            _ => unreachable!(),
        };

        // Using the `DefPathHash`, we can lookup the new `DefId`.
        // Subtle: We only encode a `DefId` as part of a query result.
        // If we get to this point, then all of the query inputs were green,
        // which means that the definition with this hash is guaranteed to
        // still exist in the current compilation session.
        match self.tcx.def_path_hash_to_def_id(def_path_hash) {
            Some(r) => r,
            None => panic!("Failed to convert DefPathHash {def_path_hash:?}"),
        }
    }

    fn decode_attr_id(&mut self) -> rustc_span::AttrId {
        panic!("cannot decode `AttrId` with `CacheDecoder`");
    }
}

impl<'a, 'tcx> BlobDecoder for CacheDecoder<'a, 'tcx> {
    fn decode_symbol(&mut self) -> Symbol {
        self.decode_symbol_or_byte_symbol(
            Symbol::new,
            |this| Symbol::intern(this.read_str()),
            |opaque| Symbol::intern(opaque.read_str()),
        )
    }

    fn decode_byte_symbol(&mut self) -> ByteSymbol {
        self.decode_symbol_or_byte_symbol(
            ByteSymbol::new,
            |this| ByteSymbol::intern(this.read_byte_str()),
            |opaque| ByteSymbol::intern(opaque.read_byte_str()),
        )
    }

    // This impl makes sure that we get a runtime error when we try decode a
    // `DefIndex` that is not contained in a `DefId`. Such a case would be problematic
    // because we would not know how to transform the `DefIndex` to the current
    // context.
    fn decode_def_index(&mut self) -> DefIndex {
        panic!("trying to decode `DefIndex` outside the context of a `DefId`")
    }

    fn decode_local_def_id(&mut self) -> LocalDefId {
        self.decode_def_id().expect_local()
    }
}

/// Implements [`Decodable`] for `&'tcx T`, where [`T: RefDecodable`](RefDecodable).
///
/// Due to orphan-rule restrictions, these foreign impls cannot use a blanket
/// [`D: TyDecoder`](TyDecoder), and must instead specify a specific decoder.
///
/// For impls on types defined in `rustc_middle`, see
/// `impl_decodable_via_ref_decodable_for_local_type!` instead.
macro_rules! impl_decodable_via_ref_decodable_for_foreign_types {
    (
        $(
            &'tcx $T:ty,
        )*
    ) => {
        $(
            impl<'tcx> Decodable<CacheDecoder<'_, 'tcx>> for &'tcx $T {
                fn decode(decoder: &mut CacheDecoder<'_, 'tcx>) -> Self {
                    RefDecodable::decode(decoder)
                }
            }
        )*
    }
}

impl_decodable_via_ref_decodable_for_foreign_types! {
    // tidy-alphabetical-start
    &'tcx IndexVec<mir::Promoted, mir::Body<'tcx>>,
    &'tcx UnordMap<DefId, ty::EarlyBinder<'tcx, Ty<'tcx>>>,
    &'tcx UnordSet<LocalDefId>,
    &'tcx [(Symbol, usize)],
    &'tcx [(
        rustc_middle::middle::exported_symbols::ExportedSymbol<'tcx>,
        rustc_middle::middle::exported_symbols::SymbolExportInfo,
    )],
    &'tcx [(rustc_middle::middle::item_refs::InterfacePart, LocalDefId)],
    &'tcx [(ty::Clause<'tcx>, Span)],
    &'tcx [DefId],
    &'tcx [Spanned<MonoItem<'tcx>>],
    &'tcx [Symbol],
    &'tcx [rustc_middle::middle::item_refs::DeadCodeRef],
    &'tcx [rustc_middle::middle::item_refs::ReachableRef],
    &'tcx [ty::Variance],
    &'tcx rustc_ast::tokenstream::TokenStream,
    &'tcx rustc_middle::middle::privacy::EffectiveVisibilities,
    // tidy-alphabetical-end
}

//- ENCODING -------------------------------------------------------------------

/// An encoder that can write to the incremental compilation cache.
pub struct CacheEncoder<'tcx> {
    tcx: TyCtxt<'tcx>,
    /// The data is appended to the previous cache file.
    append: bool,
    /// Number of interpreter allocations in the data that is appended to.
    alloc_base: usize,
    /// When appending, encoded syntax contexts are renumbered to not clash with the old ones.
    next_ctxt: Option<u32>,
    ctxt_ids: FxHashMap<SyntaxContext, u32>,
    encoder: FileEncoder,
    type_shorthands: FxHashMap<Ty<'tcx>, usize>,
    predicate_shorthands: FxHashMap<ty::PredicateKind<'tcx>, usize>,
    def_id_shorthands: FxHashMap<DefId, usize>,
    interpret_allocs: FxIndexSet<interpret::AllocId>,
    caching_source_map_view: CachingSourceMapView<'tcx>,
    file_to_file_index: FxHashMap<*const SourceFile, SourceFileIndex>,
    next_file_index: u32,
    late_files: Vec<(SourceFileIndex, EncodedSourceFileId)>,
    hygiene_context: Rc<RefCell<HygieneEncodeContext>>,
    // Used for both `Symbol`s and `ByteSymbol`s.
    symbol_index_table: FxHashMap<u32, usize>,
    source_span_cache: SourceSpanCache,

    query_values_index: Vec<(SerializedDepNodeIndex, AbsoluteBytePos)>,
    side_effects_index: Vec<(SerializedDepNodeIndex, AbsoluteBytePos)>,
}

impl<'tcx> fmt::Debug for CacheEncoder<'tcx> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Add more details here if/when necessary.
        f.write_str("CacheEncoder")
    }
}

impl<'tcx> CacheEncoder<'tcx> {
    #[inline]
    fn source_file_index(&mut self, source_file: Arc<SourceFile>) -> SourceFileIndex {
        if let Some(&index) = self.file_to_file_index.get(&(&raw const *source_file)) {
            return index;
        }
        // Decoding an old value while rewriting the cache can import more source files.
        let index = SourceFileIndex(self.next_file_index);
        self.next_file_index += 1;
        self.late_files.push((index, EncodedSourceFileId::new(self.tcx, &source_file)));
        // The source map keeps the file alive, so the address stays unique.
        self.file_to_file_index.insert(&raw const *source_file, index);
        index
    }

    /// Encode something with additional information that allows to do some
    /// sanity checks when decoding the data again. This method will first
    /// encode the specified tag, then the given value, then the number of
    /// bytes taken up by tag and value. On decoding, we can then verify that
    /// we get the expected tag and read the expected number of bytes.
    fn encode_tagged<T: Encodable<Self>, V: Encodable<Self>>(&mut self, tag: T, value: &V) {
        let start_pos = self.position();

        tag.encode(self);
        value.encode(self);

        let end_pos = self.position();
        ((end_pos - start_pos) as u64).encode(self);
    }

    fn syntax_context_id(&mut self, ctxt: SyntaxContext) -> u32 {
        match &mut self.next_ctxt {
            Some(next) if !ctxt.is_root() => *self.ctxt_ids.entry(ctxt).or_insert_with(|| {
                *next += 1;
                *next - 1
            }),
            _ => ctxt.as_u32(),
        }
    }

    /// The old cache file, which is being appended to, has a valid value for this node.
    fn is_kept(&self, index: SerializedDepNodeIndex, side_effect: bool) -> bool {
        self.append
            && self.tcx.query_system.on_disk_cache.as_ref().is_some_and(|old| {
                let map =
                    if side_effect { &old.side_effects_index } else { &old.query_values_index };
                map.contains_key(&index) && old.is_valid(self.tcx, index)
            })
    }

    pub(crate) fn is_append(&self) -> bool {
        self.append
    }

    /// Whether the whole cache is rewritten without loading the old values into memory first.
    pub fn recodes_old_values(&self) -> bool {
        !self.append && cache_delta_enabled(self.tcx)
    }

    /// The previous-session nodes of a kind that have a valid value in the old cache file.
    pub fn old_values_of_kind(&self, kind: DepKind) -> Vec<SerializedDepNodeIndex> {
        let Some(old) = &self.tcx.query_system.on_disk_cache else { return Vec::new() };
        self.tcx.dep_graph.valid_prev_nodes_of_kind(kind, |i| old.has_query_value(i))
    }

    pub fn encode_query_value<V: Encodable<Self>>(&mut self, index: DepNodeIndex, value: &V) {
        let index = SerializedDepNodeIndex::from_curr_for_serialization(index);

        if self.is_kept(index, false) {
            return;
        }
        self.query_values_index.push((index, AbsoluteBytePos::new(self.position())));
        self.encode_tagged(index, value);
    }

    fn encode_side_effect(&mut self, index: DepNodeIndex, side_effect: &QuerySideEffect) {
        let index = SerializedDepNodeIndex::from_curr_for_serialization(index);

        if self.is_kept(index, true) {
            return;
        }
        self.side_effects_index.push((index, AbsoluteBytePos::new(self.position())));
        self.encode_tagged(index, side_effect);
    }

    // copy&paste impl from rustc_metadata
    fn encode_symbol_or_byte_symbol(
        &mut self,
        index: u32,
        emit_str_or_byte_str: impl Fn(&mut Self),
    ) {
        // if symbol/byte symbol is predefined, emit tag and symbol index
        if Symbol::is_predefined(index) {
            self.encoder.emit_u8(SYMBOL_PREDEFINED);
            self.encoder.emit_u32(index);
        } else {
            // otherwise write it as string or as offset to it
            match self.symbol_index_table.entry(index) {
                Entry::Vacant(o) => {
                    self.encoder.emit_u8(SYMBOL_STR);
                    let pos = self.encoder.position();
                    o.insert(pos);
                    emit_str_or_byte_str(self);
                }
                Entry::Occupied(o) => {
                    let x = *o.get();
                    self.emit_u8(SYMBOL_OFFSET);
                    self.emit_usize(x);
                }
            }
        }
    }

    #[inline]
    fn finish(mut self) -> FileEncodeResult {
        self.encoder.finish()
    }
}

/// A definition of another crate as the parent of spans, and where it starts. This does not record
/// a dependency: like for local parents, reading the position of the span does.
fn foreign_span_parent(tcx: TyCtxt<'_>, def_id: DefId) -> (SpanParent, BytePos) {
    SpanParent::find_foreign(def_id).unwrap_or_else(|| {
        let span = tcx.dep_graph.with_ignore(|| tcx.foreign_span_parent(def_id));
        let lo = span.map_or(BytePos(0), |span| span.data_untracked().lo);
        (SpanParent::new_foreign(def_id, lo), lo)
    })
}

impl<'tcx> CacheEncoder<'tcx> {
    /// A span relative to a definition of another crate, which is always in the same file.
    #[cold]
    #[inline(never)]
    fn encode_foreign_relative_span(&mut self, span_data: SpanData, parent: SpanParent) {
        let (def_id, parent_lo) = parent.foreign();
        Some(def_id).encode(self);
        if span_data.is_dummy() {
            return TAG_PARTIAL_SPAN.encode(self);
        }
        TAG_RELATIVE_SPAN.encode(self);
        (span_data.lo.0.wrapping_sub(parent_lo.0)).encode(self);
        (span_data.hi.0.wrapping_sub(parent_lo.0)).encode(self);
    }
}

impl<'tcx> SpanEncoder for CacheEncoder<'tcx> {
    fn encode_syntax_context(&mut self, syntax_context: SyntaxContext) {
        self.hygiene_context.borrow_mut().enqueue_syntax_context_for_encoding(syntax_context);
        let id = self.syntax_context_id(syntax_context);
        self.emit_u32(id);
    }

    fn encode_expn_id(&mut self, expn_id: ExpnId) {
        self.hygiene_context.borrow_mut().schedule_expn_data_for_encoding(expn_id);
        expn_id.expn_hash().encode(self);
    }

    fn encode_span(&mut self, span: Span) {
        let span_data = span.data_untracked();
        span_data.ctxt.encode(self);
        let parent = match span_data.parent {
            None => None,
            Some(parent) => match parent.as_local() {
                Some(parent) => Some(parent),
                None => return self.encode_foreign_relative_span(span_data, parent),
            },
        };
        // The same as an `Option<DefId>`.
        parent.encode(self);

        if span_data.is_dummy() {
            return TAG_PARTIAL_SPAN.encode(self);
        }

        let parent = parent
            .map(|parent| self.source_span_cache.lookup(parent, &self.tcx.untracked().source_span));
        if let Some(parent) = parent
            && parent.contains(span_data)
        {
            TAG_RELATIVE_SPAN.encode(self);
            (span_data.lo.0.wrapping_sub(parent.lo.0)).encode(self);
            (span_data.hi.0.wrapping_sub(parent.lo.0)).encode(self);
            return;
        }

        let Some((file_lo, line_lo, col_lo)) =
            self.caching_source_map_view.byte_pos_to_line_and_col(span_data.lo)
        else {
            return TAG_PARTIAL_SPAN.encode(self);
        };

        if let Some(parent) = parent
            && file_lo.contains(parent.lo)
        {
            TAG_RELATIVE_SPAN.encode(self);
            (span_data.lo.0.wrapping_sub(parent.lo.0)).encode(self);
            (span_data.hi.0.wrapping_sub(parent.lo.0)).encode(self);
            return;
        }

        let len = span_data.hi - span_data.lo;
        let source_file_index = self.source_file_index(file_lo);

        TAG_FULL_SPAN.encode(self);
        source_file_index.encode(self);
        line_lo.encode(self);
        col_lo.encode(self);
        len.encode(self);
    }

    fn encode_symbol(&mut self, sym: Symbol) {
        self.encode_symbol_or_byte_symbol(sym.as_u32(), |this| this.emit_str(sym.as_str()));
    }

    fn encode_byte_symbol(&mut self, byte_sym: ByteSymbol) {
        self.encode_symbol_or_byte_symbol(byte_sym.as_u32(), |this| {
            this.emit_byte_str(byte_sym.as_byte_str())
        });
    }

    fn encode_crate_num(&mut self, crate_num: CrateNum) {
        self.tcx.stable_crate_id(crate_num).encode(self);
    }

    fn encode_def_id(&mut self, def_id: DefId) {
        match self.def_id_shorthands.entry(def_id) {
            Entry::Vacant(entry) => {
                self.encoder.emit_u8(DEF_ID_FULL);
                let pos = self.encoder.position();
                entry.insert(pos);
                self.tcx.def_path_hash(def_id).encode(self);
            }
            Entry::Occupied(entry) => {
                let pos = *entry.get();
                self.emit_u8(DEF_ID_OFFSET);
                self.emit_usize(pos);
            }
        }
    }

    fn encode_def_index(&mut self, _def_index: DefIndex) {
        bug!("encoding `DefIndex` without context");
    }
}

impl<'tcx> TyEncoder for CacheEncoder<'tcx> {
    type Interner = TyCtxt<'tcx>;

    const CLEAR_CROSS_CRATE: bool = false;

    #[inline]
    fn position(&self) -> usize {
        self.encoder.position()
    }
    #[inline]
    fn type_shorthands(&mut self) -> &mut FxHashMap<Ty<'tcx>, usize> {
        &mut self.type_shorthands
    }
    #[inline]
    fn predicate_shorthands(&mut self) -> &mut FxHashMap<ty::PredicateKind<'tcx>, usize> {
        &mut self.predicate_shorthands
    }
    #[inline]
    fn encode_alloc_id(&mut self, alloc_id: &interpret::AllocId) {
        let (index, _) = self.interpret_allocs.insert_full(*alloc_id);

        (self.alloc_base + index).encode(self);
    }
}

macro_rules! encoder_methods {
    ($($name:ident($ty:ty);)*) => {
        $(
            #[inline]
            fn $name(&mut self, value: $ty) {
                self.encoder.$name(value)
            }
        )*
    }
}

impl<'tcx> Encoder for CacheEncoder<'tcx> {
    encoder_methods! {
        emit_usize(usize);
        emit_u128(u128);
        emit_u64(u64);
        emit_u32(u32);
        emit_u16(u16);
        emit_u8(u8);

        emit_isize(isize);
        emit_i128(i128);
        emit_i64(i64);
        emit_i32(i32);
        emit_i16(i16);

        emit_raw_bytes(&[u8]);
    }
}

// This ensures that the `Encodable<opaque::FileEncoder>::encode` specialization for byte slices
// is used when a `CacheEncoder` having an `opaque::FileEncoder` is passed to `Encodable::encode`.
// Unfortunately, we have to manually opt into specializations this way, given how `CacheEncoder`
// and the encoding traits currently work.
impl<'tcx> Encodable<CacheEncoder<'tcx>> for [u8] {
    fn encode(&self, e: &mut CacheEncoder<'tcx>) {
        self.encode(&mut e.encoder);
    }
}
