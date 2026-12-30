use std::borrow::Borrow;
use std::cell::RefCell;
use std::collections::hash_map::Entry;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use rustc_attr_ir::{AttributeKind, EncodeCrossCrate, find_attr};
use rustc_data_structures::fingerprint::Fingerprint;
use rustc_data_structures::fx::{FxIndexMap, FxIndexSet};
use rustc_data_structures::memmap::{Mmap, MmapMut};
use rustc_data_structures::owned_slice::slice_owned;
use rustc_data_structures::stable_hash::{StableHash, StableHasher};
use rustc_data_structures::sync::{par_for_each_in, par_join};
use rustc_data_structures::thousands::usize_with_underscores;
use rustc_hir as hir;
use rustc_hir::def_id::{CRATE_DEF_ID, LOCAL_CRATE, LocalDefId};
use rustc_hir::definitions::DefPathData;
use rustc_hir_pretty::id_to_string;
use rustc_index::IndexVec;
use rustc_middle::dep_graph::{Phases, WorkProduct, WorkProductId};
use rustc_middle::hir::map::compute_hir_hash;
use rustc_middle::middle::dependency_format::Linkage;
use rustc_middle::mir::interpret;
use rustc_middle::query::Providers;
use rustc_middle::traits::specialization_graph;
use rustc_middle::ty::AssocContainer;
use rustc_middle::ty::codec::TyEncoder;
use rustc_middle::ty::fast_reject::{self, TreatParams};
use rustc_serialize::opaque::FileEncoder;
use rustc_serialize::{Decodable, Decoder, Encodable, Encoder};
use rustc_session::config::mitigation_coverage::DeniedPartialMitigation;
use rustc_session::config::{OptLevel, TargetModifier};
use rustc_session::output::OutputType;
use rustc_span::def_id::CRATE_MOD_ID;
use rustc_span::hygiene::{
    HygieneEncodeContext, HygieneRemapper, HygieneRemappingResults, LocalExpnIdRemapper,
    SyntaxContextRemapper,
};
use rustc_span::{
    ByteSymbol, ExternalSource, FileName, LocalExpnId, SourceFile, SpanData, SpanEncoder,
    StableSourceFileId, Symbol, SyntaxContext, bug, span_bug, sym,
};
use rustc_structures::CrateType;
use tempfile::TempDir;
use tracing::{debug, instrument, trace};
use twox_hash::XxHash3_128;

use crate::diagnostics::{FailCreateFileEncoder, FailWriteFile};
use crate::eii::EiiMapEncodedKeyValue;
use crate::rmeta::remapped_def_id::RemappedRawDefId;
use crate::rmeta::*;

pub(super) struct EncodeContext<'tcx> {
    pub(super) opaque: FileEncoder,
    metadata_hasher: Arc<Mutex<XxHash3_128>>,
    pub(super) tcx: TyCtxt<'tcx>,
    feat: &'tcx rustc_feature::Features,
    pub(super) tables: TableBuilders,

    lazy_state: LazyState,
    span_shorthands: FxHashMap<Span, usize>,
    type_shorthands: FxHashMap<Ty<'tcx>, usize>,
    predicate_shorthands: FxHashMap<ty::PredicateKind<'tcx>, usize>,

    interpret_allocs: FxIndexSet<interpret::AllocId>,

    // This is used to speed up Span encoding.
    // The `usize` is an index into the `MonotonicVec`
    // that stores the `SourceFile`
    pub(super) source_file_cache: (Arc<SourceFile>, usize),
    // The indices (into the `SourceMap`'s `MonotonicVec`)
    // of all of the `SourceFiles` that we need to serialize.
    // When we serialize a `Span`, we insert the index of its
    // `SourceFile` into the `FxIndexSet`.
    // The order inside the `FxIndexSet` is used as on-disk
    // order of `SourceFiles`, and encoded inside `Span`s.
    pub(super) required_source_files: Option<FxIndexSet<usize>>,
    /// File and start of the definitions that spans are relative to, by index. The file is
    /// `u32::MAX` for the others.
    pub(super) span_parents: Vec<(u32, u32)>,
    pub(super) is_proc_macro: bool,
    pub(super) hygiene_ctxt: Rc<RefCell<HygieneEncodeContext>>,
    // Used for both `Symbol`s and `ByteSymbol`s.
    symbol_index_table: FxHashMap<u32, usize>,
    pub(super) local_defs_remapping: LocalDefsRemapping,
    pub(super) syntax_context_remapping:
        HygieneRemappingResults<SyntaxContext, RemappedSyntaxContext>,
    local_expn_id_remapping: HygieneRemappingResults<LocalExpnId, RemappedLocalExpnIndex>,
    /// Set in linked mode, until the tables are written.
    pub(super) links: Option<link::Links<'tcx>>,
    link_pos: usize,
    /// Contents of the file that is needed to reuse linked metadata.
    pub(super) side_file: Option<link::SideBuilder>,
}

/// If the current crate is a proc-macro, returns early with `LazyArray::default()`.
/// This is useful for skipping the encoding of things that aren't needed
/// for proc-macro crates.
macro_rules! empty_proc_macro {
    ($self:ident) => {
        if $self.is_proc_macro {
            return LazyArray::default();
        }
    };
}

macro_rules! encoder_methods {
    ($($name:ident($ty:ty);)*) => {
        $(fn $name(&mut self, value: $ty) {
            self.opaque.$name(value)
        })*
    }
}

impl<'tcx> Encoder for EncodeContext<'tcx> {
    const DETERMINISTIC_HASH_MAP_ENCODE: bool = true;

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

impl<'tcx, T> Encodable<EncodeContext<'tcx>> for LazyValue<T> {
    fn encode(&self, e: &mut EncodeContext<'tcx>) {
        e.emit_lazy_distance(self.position);
    }
}

impl<'tcx, T> Encodable<EncodeContext<'tcx>> for LazyArray<T> {
    fn encode(&self, e: &mut EncodeContext<'tcx>) {
        e.emit_usize(self.num_elems);
        if self.num_elems > 0 {
            e.emit_lazy_distance(self.position)
        }
    }
}

impl<'tcx, Ie, Id, T> Encodable<EncodeContext<'tcx>> for LazyTable<Ie, Id, T> {
    fn encode(&self, e: &mut EncodeContext<'tcx>) {
        e.emit_usize(self.width_and_sparse);
        e.emit_usize(self.len);
        e.emit_lazy_distance(self.position);
    }
}

impl<'tcx> Encodable<EncodeContext<'tcx>> for ExpnIndex {
    fn encode(&self, s: &mut EncodeContext<'tcx>) {
        s.emit_u32(self.as_u32());
    }
}

impl<'tcx> SpanEncoder for EncodeContext<'tcx> {
    fn def_path_hasher(&self) -> impl Fn(DefId) -> DefPathHash {
        self.tcx.prelocked_def_path_hasher()
    }

    fn encode_crate_num(&mut self, crate_num: CrateNum) {
        if crate_num != LOCAL_CRATE && self.is_proc_macro {
            panic!("Attempted to encode non-local CrateNum {crate_num:?} for proc-macro crate");
        }
        self.emit_u32(crate_num.as_u32());
    }

    /// This function panics as we need to remap only local def indices, however
    /// we can not determine if the def index is local given only def index.
    /// In metadata `LocalDefId` is used instead of `DefIndex` as with this wrapper
    /// around def index we certainly know that it came from local crate.
    fn encode_def_index(&mut self, _: DefIndex) {
        panic!("use LocalDefId or DefId or encode DefIndex manually")
    }

    fn encode_def_id(&mut self, def_id: DefId) {
        let def_id = self.local_defs_remapping.map_def_id(def_id);

        def_id.krate.encode(self);
        if def_id.is_local() {
            self.emit_def_index(def_id.index);
        } else if self.links.is_some() {
            // The position of a definition in another crate changes when definitions are added or
            // removed there, its hash does not: then blocks that refer to it can be reused. The
            // crate is already known, so only the local part of the hash is needed. It is written
            // as is, LEB128 would make it longer.
            let hash = self.tcx.def_path_hash(def_id).local_hash().as_u64();
            self.opaque.write_array(hash.to_le_bytes());
        } else {
            self.emit_u32(def_id.index.as_u32());
        }
    }

    fn encode_syntax_context(&mut self, syntax_context: SyntaxContext) {
        if self.links.is_some() {
            return self.link_context(syntax_context);
        }
        self.hygiene_ctxt.borrow_mut().enqueue_syntax_context_for_encoding(syntax_context);
        self.emit_u32(self.syntax_context_remapping.map_id(syntax_context).as_u32());
    }

    fn encode_expn_id(&mut self, expn_id: ExpnId) {
        if self.links.is_some() && expn_id.krate == LOCAL_CRATE {
            expn_id.krate.encode(self);
            return self.link_expansion(expn_id);
        }
        if self.links.is_some() {
            // Like definitions of other crates (see `encode_def_id`): the hash, as the position
            // changes when expansions are added or removed there.
            expn_id.krate.encode(self);
            let hash = expn_id.expn_hash().local_hash().as_u64();
            return self.opaque.write_array(hash.to_le_bytes());
        }
        if expn_id.krate == LOCAL_CRATE {
            // We will only write details for local expansions. Non-local expansions will fetch
            // data from the corresponding crate's metadata.
            // FIXME(#43047) FIXME(#74731) We may eventually want to avoid relying on external
            // metadata from proc-macro crates.
            self.hygiene_ctxt.borrow_mut().schedule_expn_data_for_encoding(expn_id);
        }
        expn_id.krate.encode(self);

        let raw_expn_index = match expn_id.as_local() {
            Some(local_expn) => self.local_expn_id_remapping.map_id(local_expn).as_u32(),
            None => expn_id.local_id.as_u32(),
        };

        raw_expn_index.encode(self);
    }

    fn encode_span(&mut self, span: Span) {
        if self.links.is_some() {
            return self.link_span(span);
        }
        match self.span_shorthands.entry(span) {
            Entry::Occupied(o) => {
                // If an offset is smaller than the absolute position, we encode with the offset.
                // This saves space since smaller numbers encode in less bits.
                let last_location = *o.get();
                // This cannot underflow. Metadata is written with increasing position(), so any
                // previously saved offset must be smaller than the current position.
                let offset = self.opaque.position() - last_location;
                if offset < last_location {
                    let needed = bytes_needed(offset);
                    SpanTag::indirect(true, needed as u8).encode(self);
                    self.opaque.write_with(|dest| {
                        *dest = offset.to_le_bytes();
                        needed
                    });
                } else {
                    let needed = bytes_needed(last_location);
                    SpanTag::indirect(false, needed as u8).encode(self);
                    self.opaque.write_with(|dest| {
                        *dest = last_location.to_le_bytes();
                        needed
                    });
                }
            }
            Entry::Vacant(v) => {
                let position = self.opaque.position();
                v.insert(position);
                // Data is encoded with a SpanTag prefix (see below).
                span.data().encode(self);
            }
        }
    }

    fn encode_symbol(&mut self, sym: Symbol) {
        self.encode_symbol_or_byte_symbol(sym.as_u32(), |this| this.emit_str(sym.as_str()));
    }

    fn encode_byte_symbol(&mut self, byte_sym: ByteSymbol) {
        self.encode_symbol_or_byte_symbol(byte_sym.as_u32(), |this| {
            this.emit_byte_str(byte_sym.as_byte_str())
        });
    }

    /// We override `encode` function for `LocalDefId` as its default
    /// encoding logic is `self.encode_def_id(def_id.to_def_id())`
    /// meaning that the crate num will also be encoded, however as in metadata we use
    /// `LocalDefId` as a wrapper around def index we want to encode
    /// def index only, so we override the encode implementation.
    fn encode_local_def_id(&mut self, def_id: LocalDefId) {
        self.emit_def_index(self.local_defs_remapping.map_local_def_id(def_id).index);
    }

    /// We override encoding logic for `DefKey` during metadata encoding,
    /// as `DefKey` has a field `parent` of type `Option<DefIndex>` whose encoding will
    /// cause panic. So we remap it to `LocalDefId` as def keys during metadata encoding are all local.
    fn encode_def_key(
        &mut self,
        parent: Option<DefIndex>,
        disambiguated_data: impl Encodable<Self>,
    ) {
        parent.as_ref().map(|p| LocalDefId { local_def_index: *p }).encode(self);
        disambiguated_data.encode(self);
    }
}

fn bytes_needed(n: usize) -> usize {
    (usize::BITS - n.leading_zeros()).div_ceil(u8::BITS) as usize
}

impl<'tcx> Encodable<EncodeContext<'tcx>> for SpanData {
    fn encode(&self, s: &mut EncodeContext<'tcx>) {
        // Don't serialize any `SyntaxContext`s from a proc-macro crate,
        // since we don't load proc-macro dependencies during serialization.
        // This means that any hygiene information from macros used *within*
        // a proc-macro crate (e.g. invoking a macro that expands to a proc-macro
        // definition) will be lost.
        //
        // This can show up in two ways:
        //
        // 1. Any hygiene information associated with identifier of
        // a proc macro (e.g. `#[proc_macro] pub fn $name`) will be lost.
        // Since proc-macros can only be invoked from a different crate,
        // real code should never need to care about this.
        //
        // 2. Using `Span::def_site` or `Span::mixed_site` will not
        // include any hygiene information associated with the definition
        // site. This means that a proc-macro cannot emit a `$crate`
        // identifier which resolves to one of its dependencies,
        // which also should never come up in practice.
        //
        // Additionally, this affects `Span::parent`, and any other
        // span inspection APIs that would otherwise allow traversing
        // the `SyntaxContexts` associated with a span.
        //
        // None of these user-visible effects should result in any
        // cross-crate inconsistencies (getting one behavior in the same
        // crate, and a different behavior in another crate) due to the
        // limited surface that proc-macros can expose.
        //
        // IMPORTANT: If this is ever changed, be sure to update
        // `rustc_span::hygiene::raw_encode_expn_id` to handle
        // encoding `ExpnData` for proc-macro crates.
        let ctxt = if s.is_proc_macro { SyntaxContext::root() } else { self.ctxt };

        if self.is_dummy() {
            let tag = SpanTag::new(SpanKind::Partial, ctxt, 0);
            tag.encode(s);
            if tag.context().is_none() {
                ctxt.encode(s);
            }
            return;
        }

        // The Span infrastructure should make sure that this invariant holds:
        debug_assert!(self.lo <= self.hi);

        s.load_source_file(self.lo);
        let (ref source_file, source_file_index) = s.source_file_cache;
        debug_assert!(source_file.contains(self.lo));

        if !source_file.contains(self.hi) {
            // Unfortunately, macro expansion still sometimes generates Spans
            // that malformed in this way.
            let tag = SpanTag::new(SpanKind::Partial, ctxt, 0);
            tag.encode(s);
            if tag.context().is_none() {
                ctxt.encode(s);
            }
            return;
        }

        // There are two possible cases here:
        // 1. This span comes from a 'foreign' crate - e.g. some crate upstream of the
        // crate we are writing metadata for. When the metadata for *this* crate gets
        // deserialized, the deserializer will need to know which crate it originally came
        // from. We use `TAG_VALID_SPAN_FOREIGN` to indicate that a `CrateNum` should
        // be deserialized after the rest of the span data, which tells the deserializer
        // which crate contains the source map information.
        // 2. This span comes from our own crate. No special handling is needed - we just
        // write `TAG_VALID_SPAN_LOCAL` to let the deserializer know that it should use
        // our own source map information.
        //
        // If we're a proc-macro crate, we always treat this as a local `Span`.
        // In `encode_source_map`, we serialize foreign `SourceFile`s into our metadata
        // if we're a proc-macro crate.
        // This allows us to avoid loading the dependencies of proc-macro crates: all of
        // the information we need to decode `Span`s is stored in the proc-macro crate.
        let (kind, metadata_index) = if source_file.is_imported() && !s.is_proc_macro {
            // To simplify deserialization, we 'rebase' this span onto the crate it originally came
            // from (the crate that 'owns' the file it references. These rebased 'lo' and 'hi'
            // values are relative to the source map information for the 'foreign' crate whose
            // CrateNum we write into the metadata. This allows `imported_source_files` to binary
            // search through the 'foreign' crate's source map information, using the
            // deserialized 'lo' and 'hi' values directly.
            //
            // All of this logic ensures that the final result of deserialization is a 'normal'
            // Span that can be used without any additional trouble.
            let metadata_index = {
                // Introduce a new scope so that we drop the 'read()' temporary
                match &*source_file.external_src.read() {
                    ExternalSource::Foreign { metadata_index, .. } => *metadata_index,
                    src => panic!("Unexpected external source {src:?}"),
                }
            };

            (SpanKind::Foreign, metadata_index)
        } else {
            // Record the fact that we need to encode the data for this `SourceFile`
            let source_files =
                s.required_source_files.as_mut().expect("Already encoded SourceMap!");
            let (metadata_index, _) = source_files.insert_full(source_file_index);
            let metadata_index: u32 =
                metadata_index.try_into().expect("cannot export more than U32_MAX files");

            (SpanKind::Local, metadata_index)
        };

        // Encode the start position relative to the file start, so we profit more from the
        // variable-length integer encoding.
        let lo = self.lo - source_file.start_pos;

        // Encode length which is usually less than span.hi and profits more
        // from the variable-length integer encoding that we use.
        let len = self.hi - self.lo;

        // This has to be the condition under which the stable hash of a span is relative to its
        // parent: then the decoded span stays the same if only the parent moves.
        let parent = if kind == SpanKind::Local && !s.is_proc_macro {
            self.parent.and_then(|parent| parent.as_local()).and_then(|parent| {
                let parent_lo = s.tcx.untracked().source_span.get(parent)?.data_untracked().lo;
                let index = s.local_defs_remapping.map_local_def_id(parent).index.as_u32();
                let source_file = &s.source_file_cache.0;
                source_file
                    .contains(parent_lo)
                    .then(|| (index, (parent_lo - source_file.start_pos).0))
            })
        } else {
            None
        };

        let tag = SpanTag::new(kind, ctxt, len.0 as usize);
        tag.encode(s);
        if tag.context().is_none() {
            ctxt.encode(s);
        }
        // Relative to the parent, which is in the same file. Zigzag encoded, as spans like those of
        // attributes can start before the parent.
        match parent {
            Some((_, start)) => {
                let offset = lo.0.wrapping_sub(start) as i32;
                ((offset << 1) ^ (offset >> 31)).cast_unsigned().encode(s)
            }
            None => lo.encode(s),
        }
        if tag.length().is_none() {
            len.encode(s);
        }

        // Encode the index of the `SourceFile` for the span, in order to make decoding faster. The
        // lowest bit says whether it is the index of the parent instead, whose file is the same.
        match parent {
            Some((index, start)) => {
                (index << 1 | 1).encode(s);
                let index = index as usize;
                if index >= s.span_parents.len() {
                    s.span_parents.resize(index + 1, (u32::MAX, 0));
                }
                s.span_parents[index] = (metadata_index, start);
            }
            None => (metadata_index << 1).encode(s),
        }

        if kind == SpanKind::Foreign {
            // This needs to be two lines to avoid holding the `s.source_file_cache`
            // while calling `cnum.encode(s)`
            let cnum = s.source_file_cache.0.cnum;
            cnum.encode(s);
        }
    }
}

impl<'tcx> Encodable<EncodeContext<'tcx>> for [u8] {
    fn encode(&self, e: &mut EncodeContext<'tcx>) {
        Encoder::emit_usize(e, self.len());
        e.emit_raw_bytes(self);
    }
}

impl<'tcx> TyEncoder for EncodeContext<'tcx> {
    type Interner = TyCtxt<'tcx>;

    const CLEAR_CROSS_CRATE: bool = true;

    fn position(&self) -> usize {
        self.opaque.position()
    }

    fn type_shorthands(&mut self) -> &mut FxHashMap<Ty<'tcx>, usize> {
        &mut self.type_shorthands
    }

    fn predicate_shorthands(&mut self) -> &mut FxHashMap<ty::PredicateKind<'tcx>, usize> {
        &mut self.predicate_shorthands
    }

    fn encode_type_ref(&mut self, ty: Ty<'tcx>) -> bool {
        let linked = self.links.is_some();
        if linked {
            self.link_type(ty);
        }
        linked
    }

    fn encode_predicate_ref(&mut self, kind: ty::PredicateKind<'tcx>) -> bool {
        let linked = self.links.is_some();
        if linked {
            self.link_predicate(kind);
        }
        linked
    }

    fn encode_alloc_id(&mut self, alloc_id: &rustc_middle::mir::interpret::AllocId) {
        if self.links.is_some() {
            return self.link_alloc(*alloc_id);
        }
        let (index, _) = self.interpret_allocs.insert_full(*alloc_id);

        index.encode(self);
    }
}

impl<'tcx> EncodeContext<'tcx> {
    fn emit_def_index(&mut self, index: DefIndex) {
        if self.links.is_some() {
            self.link_def(index);
        } else {
            self.emit_u32(index.as_u32());
        }
    }

    /// Makes `source_file_cache` hold the file that contains `lo`.
    pub(super) fn load_source_file(&mut self, lo: rustc_span::BytePos) {
        if !self.source_file_cache.0.contains(lo) {
            let source_map = self.tcx.sess.source_map();
            let index = source_map.lookup_source_file_idx(lo);
            self.source_file_cache = (Arc::clone(&source_map.files()[index]), index);
        }
    }

    fn emit_lazy_distance(&mut self, position: NonZero<usize>) {
        let pos = position.get();
        let distance = match self.lazy_state {
            LazyState::NoNode => bug!("emit_lazy_distance: outside of a metadata node"),
            LazyState::NodeStart(start) => {
                let start = start.get();
                assert!(pos <= start);
                start - pos
            }
            LazyState::Previous(last_pos) => {
                assert!(
                    last_pos <= position,
                    "make sure that the calls to `lazy*` \
                     are in the same order as the metadata fields",
                );
                position.get() - last_pos.get()
            }
        };
        self.lazy_state = LazyState::Previous(NonZero::new(pos).unwrap());
        self.emit_usize(distance);
    }

    pub(super) fn lazy<T: ParameterizedOverTcx, B: Borrow<T::Value<'tcx>>>(
        &mut self,
        value: B,
    ) -> LazyValue<T>
    where
        T::Value<'tcx>: Encodable<EncodeContext<'tcx>>,
    {
        let pos = NonZero::new(self.position()).unwrap();

        assert_eq!(self.lazy_state, LazyState::NoNode);
        self.lazy_state = LazyState::NodeStart(pos);
        value.borrow().encode(self);
        self.lazy_state = LazyState::NoNode;

        assert!(pos.get() <= self.position());

        LazyValue::from_position(pos)
    }

    pub(super) fn lazy_array<
        T: ParameterizedOverTcx,
        I: IntoIterator<Item = B>,
        B: Borrow<T::Value<'tcx>>,
    >(
        &mut self,
        values: I,
    ) -> LazyArray<T>
    where
        T::Value<'tcx>: Encodable<EncodeContext<'tcx>>,
    {
        let pos = NonZero::new(self.position()).unwrap();

        assert_eq!(self.lazy_state, LazyState::NoNode);
        self.lazy_state = LazyState::NodeStart(pos);
        let len = values.into_iter().map(|value| value.borrow().encode(self)).count();
        self.lazy_state = LazyState::NoNode;

        assert!(pos.get() <= self.position());

        LazyArray::from_position_and_num_elems(pos, len)
    }

    fn encode_symbol_or_byte_symbol(
        &mut self,
        index: u32,
        emit_str_or_byte_str: impl Fn(&mut Self),
    ) {
        if self.links.is_some() {
            return self.link_symbol(index);
        }
        // if symbol/byte symbol is predefined, emit tag and symbol index
        if Symbol::is_predefined(index) {
            self.opaque.emit_u8(SYMBOL_PREDEFINED);
            self.opaque.emit_u32(index);
        } else {
            // otherwise write it as string or as offset to it
            match self.symbol_index_table.entry(index) {
                Entry::Vacant(o) => {
                    self.opaque.emit_u8(SYMBOL_STR);
                    let pos = self.opaque.position();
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

    fn encode_def_path_table(&mut self) {
        let defs = self.tcx.definitions();
        if self.is_proc_macro {
            for def_id in std::iter::once(CRATE_DEF_ID)
                .chain(self.tcx.resolutions(()).proc_macros.iter().copied())
            {
                let def_key = defs.def_key(def_id);
                let def_path_hash = defs.def_path_hash(def_id);

                self.table_writer().def_keys(def_id, def_key);
                self.table_writer().def_path_hashes(def_id, def_path_hash.local_hash().as_u64());
            }
        } else if self.links.is_none() {
            for def_id in self.local_defs_remapping.iter_sorted_local_ids() {
                self.encode_def_path(def_id);
            }
        }
        // In linked mode this is part of the block of each definition.
    }

    fn encode_def_path(&mut self, def_id: LocalDefId) {
        let defs = self.tcx.definitions();
        let def_key = defs.def_key(def_id);
        let hash = defs.def_path_hash(def_id).local_hash().as_u64();

        self.table_writer().def_keys(def_id, def_key);
        self.table_writer().def_path_hashes(def_id, hash);
    }

    fn encode_def_path_hash_map(&mut self) -> LazyValue<DefPathHashMapRef<'static>> {
        self.lazy(DefPathHashMapRef::BorrowedFromTcx(self.tcx.def_path_hash_to_def_index_map()))
    }

    /// The table of source files, and the first 8 bytes of their stable ids in the same order
    /// (see `CrateRoot::source_file_ids`).
    fn encode_source_map(
        &mut self,
    ) -> (LazyTable<u32, u32, Option<LazyValue<rustc_span::SourceFile>>>, LazyArray<[u8; 8]>) {
        let source_map = self.tcx.sess.source_map();
        let all_source_files = source_map.files();

        // By replacing the `Option` with `None`, we ensure that we can't
        // accidentally serialize any more `Span`s after the source map encoding
        // is done.
        let mut required_source_files = self.required_source_files.take().unwrap();
        if let Some(links) = &mut self.links {
            // The order must not depend on which span comes first.
            required_source_files.sort_by_key(|&index| all_source_files[index].stable_id);
            links.file_order =
                required_source_files.iter().enumerate().map(|(n, &i)| (i, n as u32)).collect();
        }

        let mut adapted = TableBuilder::default();
        let mut ids: Vec<[u8; 8]> = Vec::with_capacity(required_source_files.len());

        let local_crate_stable_id = self.tcx.stable_crate_id(LOCAL_CRATE);

        // Only serialize `SourceFile`s that were used during the encoding of a `Span`.
        //
        // The order in which we encode source files is important here: the on-disk format for
        // `Span` contains the index of the corresponding `SourceFile`.
        for (on_disk_index, &source_file_index) in required_source_files.iter().enumerate() {
            let source_file = &all_source_files[source_file_index];
            // Don't serialize imported `SourceFile`s, unless we're in a proc-macro crate.
            assert!(!source_file.is_imported() || self.is_proc_macro);

            // At export time we expand all source file paths to absolute paths because
            // downstream compilation sessions can have a different compiler working
            // directory, so relative paths from this or any other upstream crate
            // won't be valid anymore.
            //
            // At this point we also erase the actual on-disk path and only keep
            // the remapped version -- as is necessary for reproducible builds.
            let mut adapted_source_file = (**source_file).clone();

            match &mut adapted_source_file.name {
                FileName::Real(name)
                | FileName::CliCrateAttr(Some(name), _)
                | FileName::DocTest(name, _) => name.update_for_crate_metadata(),
                FileName::Anon(_)
                | FileName::MacroExpansion(_)
                | FileName::ProcMacroSourceCode(_)
                | FileName::CliCrateAttr(None, _)
                | FileName::Custom(_)
                | FileName::CfgSpec(_)
                | FileName::InlineAsm(_) => {}
            }

            // We're serializing this `SourceFile` into our crate metadata,
            // so mark it as coming from this crate.
            // This also ensures that we don't try to deserialize the
            // `CrateNum` for a proc-macro dependency - since proc macro
            // dependencies aren't loaded when we deserialize a proc-macro,
            // trying to remap the `CrateNum` would fail.
            if self.is_proc_macro {
                adapted_source_file.cnum = LOCAL_CRATE;
            }

            // Update the `StableSourceFileId` to make sure it incorporates the
            // id of the current crate. This way it will be unique within the
            // crate graph during downstream compilation sessions.
            adapted_source_file.stable_id = StableSourceFileId::from_filename_for_export(
                &adapted_source_file.name,
                local_crate_stable_id,
            );

            let on_disk_index: u32 =
                on_disk_index.try_into().expect("cannot export more than U32_MAX files");
            ids.push(adapted_source_file.stable_id.to_le_bytes()[..8].try_into().unwrap());
            adapted.set_some(on_disk_index, self.lazy(adapted_source_file));
        }

        let table = adapted.encode(&mut self.opaque);
        (table, self.lazy_array(ids))
    }

    /// Finds out whether parts of the metadata of the previous session can be reused.
    fn init_links(&mut self) {
        let Some(session) = self.tcx.incr_comp_session else { return };
        if self.is_proc_macro {
            return;
        }
        let id = WorkProductId::from_cgu_name(WorkProduct::METADATA_WORKPRODUCT_CGU_NAME);
        let old = session.old_session_directory.as_ref().and_then(|dir| {
            let work_product = self.tcx.dep_graph.previous_work_product(&id)?;
            let data = work_product.saved_files.get(OutputType::Metadata.extension())?;
            Some((dir.join(data), dir.join(link::SIDE_FILE_NAME)))
        });
        self.init_blocks(old.as_ref().map(|(data, side)| (&**data, &**side)));
    }

    fn encode_crate_root(&mut self) -> (LazyValue<CrateRoot>, LazyValue<CrateRootUnhashed>) {
        let tcx = self.tcx;

        // We set it here as we need it only for metadata encoding,
        // while `with_encode_metadata_header` is used in some other places too.
        self.local_defs_remapping = LocalDefsRemapping::new(tcx);

        if self.links.is_some() {
            self.init_links();
        } else {
            (self.syntax_context_remapping, self.local_expn_id_remapping) = tcx
                .with_stable_hashing_context(|mut ctx| {
                    (
                        SyntaxContextRemapper::with(|mut r| r.remapping_results(&mut ctx)),
                        LocalExpnIdRemapper::with(|mut r| r.remapping_results(&mut ctx)),
                    )
                });
        }

        let mut stats: Vec<(&'static str, usize)> = Vec::with_capacity(32);

        macro_rules! stat {
            ($label:literal, $f:expr) => {{
                let orig_pos = self.position();
                let mut phases = Phases::start();
                let res = $f();
                phases.done(concat!("other: ", $label));
                stats.push(($label, self.position() - orig_pos));
                res
            }};
        }

        // We have already encoded some things. Get their combined size from the current position.
        stats.push(("preamble", self.position()));

        let externally_implementable_items = stat!("externally-implementable-items", || self
            .encode_externally_implementable_items());

        let (crate_deps, dylib_dependency_formats) =
            stat!("dep", || (self.encode_crate_deps(), self.encode_dylib_dependency_formats()));

        let lib_features = stat!("lib-features", || self.encode_lib_features());

        let stability_implications =
            stat!("stability-implications", || self.encode_stability_implications());

        let (lang_items, lang_items_missing) = stat!("lang-items", || {
            (self.encode_lang_items(), self.encode_lang_items_missing())
        });

        let stripped_cfg_items = stat!("stripped-cfg-items", || self.encode_stripped_cfg_items());

        let diagnostic_items = stat!("diagnostic-items", || self.encode_diagnostic_items());

        let canonical_symbols = stat!("canonical-symbols", || self.encode_canonical_symbols());

        let fake_doc_items = stat!("fake-doc-items", || self.encode_fake_doc_items());

        let native_libraries = stat!("native-libs", || self.encode_native_libraries());

        let foreign_modules = stat!("foreign-modules", || self.encode_foreign_modules());

        _ = stat!("def-path-table", || self.encode_def_path_table());

        // Encode the def IDs of traits, for rustdoc and diagnostics.
        let traits = stat!("traits", || self.encode_traits());

        _ = stat!("mir", || self.encode_mir());

        _ = stat!("def-ids", || self.encode_def_ids());

        // Encode the def IDs of impls, for coherence checking. In linked mode this has to follow
        // the blocks of the definitions.
        let impls = stat!("impls", || self.impls_block(|this| this.encode_impls()));

        let incoherent_impls = stat!("incoherent-impls", || self.encode_incoherent_impls());

        _ = stat!("modules", || self.encode_modules());

        let interpret_alloc_index = stat!("interpret-alloc-index", || {
            let mut interpret_alloc_index = Vec::new();
            let mut n = 0;
            trace!("beginning to encode alloc ids");
            loop {
                let new_n = self.interpret_allocs.len();
                // if we have found new ids, serialize those, too
                if n == new_n {
                    // otherwise, abort
                    break;
                }
                trace!("encoding {} further alloc ids", new_n - n);
                for idx in n..new_n {
                    let id = self.interpret_allocs[idx];
                    let pos = self.position() as u64;
                    interpret_alloc_index.push(pos);
                    interpret::specialized_encode_alloc_id(self, tcx, id);
                }
                n = new_n;
            }
            self.lazy_array(interpret_alloc_index)
        });

        // Encode the proc macro data. This affects `tables`, so we need to do this before we
        // encode the tables. This overwrites def_keys, so it must happen after
        // encode_def_path_table.
        let proc_macro_data = stat!("proc-macro-data", || self.encode_proc_macros());

        let tables = stat!("tables", || {
            self.reuse_tables();
            let tables = self.tables.encode(&mut self.opaque);
            self.record_tables(&tables);
            tables
        });

        let debugger_visualizers =
            stat!("debugger-visualizers", || self.encode_debugger_visualizers());

        let exportable_items = stat!("exportable-items", || self.encode_exportable_items());

        let stable_order_of_exportable_impls =
            stat!("exportable-items", || self.encode_stable_order_of_exportable_impls());

        // Encode exported symbols info. This is prefetched in `encode_metadata`.
        let (exported_non_generic_symbols, exported_generic_symbols) =
            stat!("exported-symbols", || {
                (
                    self.encode_exported_symbols(tcx.exported_non_generic_symbols(LOCAL_CRATE)),
                    self.encode_exported_generic_symbols(),
                )
            });

        // Encode the hygiene data.
        // IMPORTANT: this *must* be the last thing that we encode (other than `SourceMap`). The
        // process of encoding other items (e.g. `optimized_mir`) may cause us to load data from
        // the incremental cache. If this causes us to deserialize a `Span`, then we may load
        // additional `SyntaxContext`s into the global `HygieneData`. Therefore, we need to encode
        // the hygiene data last to ensure that we encode any `SyntaxContext`s that might be used.
        stat!("link-entries", || self.encode_link_entries());
        let (syntax_contexts, expn_data, expn_hashes) = stat!("hygiene", || self.encode_hygiene());

        // After everything that encodes spans.
        let span_parents = stat!("span-parents", || {
            let parents: Vec<(u32, (u32, u32))> = (0..)
                .zip(self.span_parents.iter().copied())
                .filter(|&(_, (file, _))| file != u32::MAX)
                .collect();
            self.lazy_array(parents)
        });

        let def_path_hash_map = stat!("def-path-hash-map", || self.encode_def_path_hash_map());

        // Encode source_map. This needs to be done last, because encoding `Span`s tells us which
        // `SourceFiles` we actually need to encode.
        let (source_map, source_file_ids) = stat!("source-map", || self.encode_source_map());
        let target_modifiers = stat!("target-modifiers", || self.encode_target_modifiers());
        let denied_partial_mitigations = stat!("denied-partial-mitigations", || self
            .encode_enabled_denied_partial_mitigations());

        let root = stat!("crate-root", || {
            let attrs = tcx.hir_krate_attrs();
            self.lazy(CrateRoot {
                header: CrateHeader {
                    name: tcx.crate_name(LOCAL_CRATE),
                    triple: tcx.sess.opts.target_triple.clone(),
                    is_proc_macro_crate: proc_macro_data.is_some(),
                    is_stub: false,
                },

                stable_crate_id: tcx.stable_crate_id(LOCAL_CRATE),
                required_panic_strategy: tcx.required_panic_strategy(LOCAL_CRATE),
                panic_in_drop_strategy: tcx.sess.opts.unstable_opts.panic_in_drop,
                edition: tcx.sess.edition(),
                has_global_allocator: tcx.has_global_allocator(LOCAL_CRATE),
                has_alloc_error_handler: tcx.has_alloc_error_handler(LOCAL_CRATE),
                has_panic_handler: tcx.has_panic_handler(LOCAL_CRATE),
                has_default_lib_allocator: find_attr!(attrs, DefaultLibAllocator),
                externally_implementable_items,
                proc_macro_data,
                debugger_visualizers,
                compiler_builtins: find_attr!(attrs, CompilerBuiltins),
                needs_allocator: find_attr!(attrs, NeedsAllocator),
                needs_panic_runtime: find_attr!(attrs, NeedsPanicRuntime),
                no_builtins: find_attr!(attrs, NoBuiltins),
                panic_runtime: find_attr!(attrs, PanicRuntime),
                profiler_runtime: find_attr!(attrs, ProfilerRuntime),
                symbol_mangling_version: tcx.sess.opts.get_symbol_mangling_version(),

                crate_deps,
                dylib_dependency_formats,
                lib_features,
                stability_implications,
                lang_items,
                diagnostic_items,
                canonical_symbols,
                fake_doc_items,
                lang_items_missing,
                stripped_cfg_items,
                native_libraries,
                foreign_modules,
                source_map,
                source_file_ids,
                target_modifiers,
                denied_partial_mitigations,
                traits,
                impls,
                incoherent_impls,
                exportable_items,
                stable_order_of_exportable_impls,
                exported_non_generic_symbols,
                exported_generic_symbols,
                exported_generic_symbols_hash: stat!("exported-symbols", || {
                    self.exported_generic_symbols_hash()
                }),
                interpret_alloc_index,
                tables,
                syntax_contexts,
                expn_data,
                expn_hashes,
                span_parents,
                def_path_hash_map,
                specialization_enabled_in: tcx.specialization_enabled_in(LOCAL_CRATE),
            })
        });

        self.link_pos = stat!("link-tables", || self.link()).map_or(0, |pos| pos.get());

        // By default the crate hash (SVH) is derived from the encoded metadata bytes. With
        // `-Z metadata-crate-hash=no` we instead store the legacy HIR-based hash, which the
        // `crate_hash` query computes directly without consulting `local_crate_hash`.
        let hash = if tcx.sess.opts.unstable_opts.metadata_crate_hash {
            self.opaque.flush();
            Svh::new(Fingerprint::from_le_bytes(
                self.metadata_hasher.lock().unwrap().finish_128().to_le_bytes(),
            ))
        } else {
            tcx.crate_hash(LOCAL_CRATE)
        };
        tcx.untracked().local_crate_hash.set(hash).expect("local_crate_hash set twice");

        let unhashed = stat!("final", || {
            // Indexed by dependency `CrateNum`, matching the numbering `encode_crate_deps` uses.
            // Slot 0 (`LOCAL_CRATE`) is filler; this crate's own value is `extra_filename`.
            let mut dep_extra_filenames = IndexVec::from_elem_n(String::new(), 1);
            if !self.is_proc_macro {
                for &cnum in tcx.crates(()).iter() {
                    let idx = dep_extra_filenames.push(tcx.extra_filename(cnum).to_owned());
                    assert_eq!(idx, cnum, "dep_extra_filenames must be indexed by CrateNum");
                }
            }

            self.lazy(CrateRootUnhashed {
                extra_filename: tcx.sess.opts.cg.extra_filename.clone(),
                dep_extra_filenames,
            })
        });

        let total_bytes = self.position();

        let computed_total_bytes: usize = stats.iter().map(|(_, size)| size).sum();
        assert_eq!(total_bytes, computed_total_bytes);

        if tcx.sess.opts.unstable_opts.meta_stats {
            use std::fmt::Write;

            self.opaque.flush();

            // Rewind and re-read all the metadata to count the zero bytes we wrote.
            let pos_before_rewind = self.opaque.file().stream_position().unwrap();
            let mut zero_bytes = 0;
            self.opaque.file().rewind().unwrap();
            let file = std::io::BufReader::new(self.opaque.file());
            for e in file.bytes() {
                if e.unwrap() == 0 {
                    zero_bytes += 1;
                }
            }
            assert_eq!(self.opaque.file().stream_position().unwrap(), pos_before_rewind);

            stats.sort_by_key(|&(_, usize)| usize);
            stats.reverse(); // bigger items first

            let prefix = "meta-stats";
            let perc = |bytes| (bytes * 100) as f64 / total_bytes as f64;

            let section_w = 23;
            let size_w = 10;
            let banner_w = 64;

            // We write all the text into a string and print it with a single
            // `eprint!`. This is an attempt to minimize interleaved text if multiple
            // rustc processes are printing macro-stats at the same time (e.g. with
            // `RUSTFLAGS='-Zmeta-stats' cargo build`). It still doesn't guarantee
            // non-interleaving, though.
            let mut s = String::new();
            _ = writeln!(s, "{prefix} {}", "=".repeat(banner_w));
            _ = writeln!(s, "{prefix} METADATA STATS: {}", tcx.crate_name(LOCAL_CRATE));
            _ = writeln!(s, "{prefix} {:<section_w$}{:>size_w$}", "Section", "Size");
            _ = writeln!(s, "{prefix} {}", "-".repeat(banner_w));
            for (label, size) in stats {
                _ = writeln!(
                    s,
                    "{prefix} {:<section_w$}{:>size_w$} ({:4.1}%)",
                    label,
                    usize_with_underscores(size),
                    perc(size)
                );
            }
            _ = writeln!(s, "{prefix} {}", "-".repeat(banner_w));
            _ = writeln!(
                s,
                "{prefix} {:<section_w$}{:>size_w$} (of which {:.1}% are zero bytes)",
                "Total",
                usize_with_underscores(total_bytes),
                perc(zero_bytes)
            );
            _ = writeln!(s, "{prefix} {}", "=".repeat(banner_w));
            eprint!("{s}");
        }

        (root, unhashed)
    }
}

struct AnalyzeAttrState {
    is_exported: bool,
    is_doc_hidden: bool,
}

/// Returns whether an attribute needs to be recorded in metadata, that is, if it's usable and
/// useful in downstream crates. Local-only attributes are an obvious example, but some
/// rustdoc-specific attributes can equally be of use while documenting the current crate only.
///
/// Removing these superfluous attributes speeds up compilation by making the metadata smaller.
///
/// Note: the `is_exported` parameter is used to cache whether the given `DefId` has a public
/// visibility: this is a piece of data that can be computed once per defid, and not once per
/// attribute. Some attributes would only be usable downstream if they are public.
#[inline]
fn analyze_attr(attr: &rustc_attr_ir::Attribute, state: &mut AnalyzeAttrState) -> bool {
    match attr {
        Attribute::Parsed(AttributeKind::DocComment { .. }) => {
            // We keep all doc comments reachable to rustdoc because they might be "imported" into
            // downstream crates if they use `#[doc(inline)]` to copy an item's documentation into
            // their own.
            state.is_exported
        }
        Attribute::Parsed(AttributeKind::Doc(d)) => {
            if d.hidden.is_some() {
                state.is_doc_hidden = true;
            }
            true
        }
        Attribute::Parsed(p) => p.encode_cross_crate() == EncodeCrossCrate::Yes,
        Attribute::Tool { .. } | Attribute::DeriveHelper(_) => true,
    }
}

fn should_encode_span(def_kind: DefKind) -> bool {
    match def_kind {
        DefKind::Mod
        | DefKind::Struct
        | DefKind::Union
        | DefKind::Enum
        | DefKind::Variant
        | DefKind::Trait
        | DefKind::TyAlias
        | DefKind::ForeignTy
        | DefKind::TraitAlias
        | DefKind::AssocTy
        | DefKind::TyParam
        | DefKind::ConstParam
        | DefKind::LifetimeParam
        | DefKind::Fn
        | DefKind::Const
        | DefKind::Static { .. }
        | DefKind::Ctor(..)
        | DefKind::AssocFn
        | DefKind::AssocConst
        | DefKind::Macro(_)
        | DefKind::ExternCrate
        | DefKind::Use
        | DefKind::AnonConst
        | DefKind::OpaqueTy
        | DefKind::Field
        | DefKind::Impl { .. }
        | DefKind::Closure
        | DefKind::SyntheticCoroutineBody => true,
        DefKind::ForeignMod | DefKind::GlobalAsm | DefKind::TestBinderConstraints => false,
    }
}

fn should_encode_attrs(def_kind: DefKind) -> bool {
    match def_kind {
        DefKind::Mod
        | DefKind::Struct
        | DefKind::Union
        | DefKind::Enum
        | DefKind::Variant
        | DefKind::Trait
        | DefKind::TyAlias
        | DefKind::ForeignTy
        | DefKind::TraitAlias
        | DefKind::AssocTy
        | DefKind::Fn
        | DefKind::Const
        | DefKind::Static { nested: false, .. }
        | DefKind::AssocFn
        | DefKind::AssocConst
        | DefKind::Macro(_)
        | DefKind::Field
        | DefKind::ConstParam
        | DefKind::Impl { .. } => true,
        // In order to find stability attributes on type parameters in diagnostics.
        DefKind::TyParam => true,
        // Encoding attrs for `Use` items allows `#[doc(hidden)]` on re-exports
        // to be read cross-crate, which is needed for diagnostic path selection
        // in `visible_parent_map`. See #153477.
        DefKind::Use => true,
        // Tools may want to be able to detect their tool lints on
        // closures from upstream crates, too. This is used by
        // https://github.com/model-checking/kani and is not a performance
        // or maintenance issue for us.
        DefKind::Closure => true,
        DefKind::SyntheticCoroutineBody => false,
        DefKind::Ctor(..)
        | DefKind::ExternCrate
        | DefKind::ForeignMod
        | DefKind::AnonConst
        | DefKind::OpaqueTy
        | DefKind::LifetimeParam
        | DefKind::Static { nested: true, .. }
        | DefKind::GlobalAsm
        | DefKind::TestBinderConstraints => false,
    }
}

fn should_encode_expn_that_defined(def_kind: DefKind) -> bool {
    match def_kind {
        DefKind::Mod
        | DefKind::Struct
        | DefKind::Union
        | DefKind::Enum
        | DefKind::Variant
        | DefKind::Trait
        | DefKind::Impl { .. } => true,
        DefKind::TyAlias
        | DefKind::ForeignTy
        | DefKind::TraitAlias
        | DefKind::AssocTy
        | DefKind::TyParam
        | DefKind::Fn
        | DefKind::Const
        | DefKind::ConstParam
        | DefKind::Static { .. }
        | DefKind::Ctor(..)
        | DefKind::AssocFn
        | DefKind::AssocConst
        | DefKind::Macro(_)
        | DefKind::ExternCrate
        | DefKind::Use
        | DefKind::ForeignMod
        | DefKind::AnonConst
        | DefKind::OpaqueTy
        | DefKind::Field
        | DefKind::LifetimeParam
        | DefKind::GlobalAsm
        | DefKind::Closure
        | DefKind::SyntheticCoroutineBody
        | DefKind::TestBinderConstraints => false,
    }
}

fn should_encode_visibility(def_kind: DefKind) -> bool {
    match def_kind {
        DefKind::Mod
        | DefKind::Struct
        | DefKind::Union
        | DefKind::Enum
        | DefKind::Variant
        | DefKind::Trait
        | DefKind::TyAlias
        | DefKind::ForeignTy
        | DefKind::TraitAlias
        | DefKind::AssocTy
        | DefKind::Fn
        | DefKind::Const
        | DefKind::Static { nested: false, .. }
        | DefKind::Ctor(..)
        | DefKind::AssocFn
        | DefKind::AssocConst
        | DefKind::Macro(..)
        | DefKind::Field => true,
        DefKind::Use
        | DefKind::ForeignMod
        | DefKind::TyParam
        | DefKind::ConstParam
        | DefKind::LifetimeParam
        | DefKind::AnonConst
        | DefKind::Static { nested: true, .. }
        | DefKind::OpaqueTy
        | DefKind::GlobalAsm
        | DefKind::Impl { .. }
        | DefKind::Closure
        | DefKind::ExternCrate
        | DefKind::SyntheticCoroutineBody
        | DefKind::TestBinderConstraints => false,
    }
}

fn should_encode_stability(def_kind: DefKind) -> bool {
    match def_kind {
        DefKind::Mod
        | DefKind::Ctor(..)
        | DefKind::Variant
        | DefKind::Field
        | DefKind::Struct
        | DefKind::AssocTy
        | DefKind::AssocFn
        | DefKind::AssocConst
        | DefKind::TyParam
        | DefKind::ConstParam
        | DefKind::Static { .. }
        | DefKind::Const
        | DefKind::Fn
        | DefKind::ForeignMod
        | DefKind::TyAlias
        | DefKind::OpaqueTy
        | DefKind::Enum
        | DefKind::Union
        | DefKind::Impl { .. }
        | DefKind::Trait
        | DefKind::TraitAlias
        | DefKind::Macro(..)
        | DefKind::ForeignTy => true,
        DefKind::Use
        | DefKind::LifetimeParam
        | DefKind::AnonConst
        | DefKind::GlobalAsm
        | DefKind::Closure
        | DefKind::ExternCrate
        | DefKind::SyntheticCoroutineBody
        | DefKind::TestBinderConstraints => false,
    }
}

/// Whether we should encode MIR. Return a pair, resp. for CTFE and for LLVM.
///
/// Computing, optimizing and encoding the MIR is a relatively expensive operation.
/// We want to avoid this work when not required. Therefore:
/// - we only compute `mir_for_ctfe` on items with const-eval semantics;
/// - we skip `optimized_mir` for check runs. `reachable_set` is used to determine which of
///   the generic functions could need their mir downstream. During check runs this should be
///   `None`, as calculating it is expensive
/// - we only encode `optimized_mir` that could be generated in other crates, that is, a code that
///   is either generic or has inline hint, and is reachable from the other crates (contained
///   in reachable set).
///
/// Note: Reachable set describes definitions that might be generated or referenced from other
/// crates and it can be used to limit optimized MIR that needs to be encoded. On the other hand,
/// the reachable set doesn't have much to say about which definitions might be evaluated at compile
/// time in other crates, so it cannot be used to omit CTFE MIR. For example, `f` below is
/// unreachable and yet it can be evaluated in other crates:
///
/// ```
/// const fn f() -> usize { 0 }
/// pub struct S { pub a: [usize; f()] }
/// ```
fn should_encode_mir(tcx: TyCtxt<'_>, def_id: LocalDefId) -> (bool, bool) {
    let def_kind = tcx.def_kind(def_id);
    let can_have_mir = matches!(
        def_kind,
        DefKind::Ctor(..)
            | DefKind::AnonConst
            | DefKind::AssocConst
            | DefKind::Const
            | DefKind::Closure
            | DefKind::SyntheticCoroutineBody
            | DefKind::AssocFn
            | DefKind::Fn
    );
    if !can_have_mir || !tcx.is_mir_available(def_id) {
        return (false, false);
    }
    match def_kind {
        // instance_mir uses mir_for_ctfe rather than optimized_mir for constructors
        DefKind::Ctor(_, _) => (true, false),
        // Constants
        DefKind::AnonConst | DefKind::AssocConst | DefKind::Const => (true, false),
        // Coroutines require optimized MIR to compute layout.
        DefKind::Closure if tcx.is_coroutine(def_id.to_def_id()) => (false, true),
        DefKind::SyntheticCoroutineBody => (false, true),
        // Full-fledged functions + closures
        DefKind::AssocFn | DefKind::Fn | DefKind::Closure => {
            if tcx.is_intrinsic_that_must_be_overridden(def_id) {
                return (false, false);
            }
            let opt = tcx.sess.opts.unstable_opts.always_encode_mir
                // Whether something could be monomorphized downstream only matters for codegen.
                || (tcx.sess.opts.output_types.should_codegen()
                    && !tcx.is_unreachable_local_definition(def_id)
                    && (tcx.generics_of(def_id).requires_monomorphization(tcx)
                        || tcx.cross_crate_inlinable(def_id)));
            // Comptime fns do not have optimized MIR at all.
            let opt =
                opt && !matches!(tcx.constness(def_id), hir::Constness::Const { always: true });
            // The function has a `const` modifier or is in a `const trait`.
            let is_const_fn = tcx.is_const_fn(def_id.to_def_id());
            (is_const_fn, opt)
        }
        // The others don't have MIR.
        _ => (false, false),
    }
}

fn should_encode_variances<'tcx>(tcx: TyCtxt<'tcx>, def_id: DefId, def_kind: DefKind) -> bool {
    match def_kind {
        DefKind::Struct
        | DefKind::Union
        | DefKind::Enum
        | DefKind::OpaqueTy
        | DefKind::Fn
        | DefKind::Ctor(..)
        | DefKind::AssocFn => true,
        DefKind::AssocTy => {
            // Only encode variances for RPITITs (for traits)
            matches!(tcx.opt_rpitit_info(def_id), Some(ty::ImplTraitInTraitData::Trait { .. }))
        }
        DefKind::Mod
        | DefKind::Variant
        | DefKind::Field
        | DefKind::AssocConst
        | DefKind::TyParam
        | DefKind::ConstParam
        | DefKind::Static { .. }
        | DefKind::Const
        | DefKind::ForeignMod
        | DefKind::TyAlias
        | DefKind::Impl { .. }
        | DefKind::Trait
        | DefKind::TraitAlias
        | DefKind::Macro(..)
        | DefKind::ForeignTy
        | DefKind::Use
        | DefKind::LifetimeParam
        | DefKind::AnonConst
        | DefKind::GlobalAsm
        | DefKind::Closure
        | DefKind::ExternCrate
        | DefKind::SyntheticCoroutineBody
        | DefKind::TestBinderConstraints => false,
    }
}

fn should_encode_generics(def_kind: DefKind) -> bool {
    match def_kind {
        DefKind::Struct
        | DefKind::Union
        | DefKind::Enum
        | DefKind::Variant
        | DefKind::Trait
        | DefKind::TyAlias
        | DefKind::ForeignTy
        | DefKind::TraitAlias
        | DefKind::AssocTy
        | DefKind::Fn
        | DefKind::Const
        | DefKind::Static { .. }
        | DefKind::Ctor(..)
        | DefKind::AssocFn
        | DefKind::AssocConst
        | DefKind::AnonConst
        | DefKind::OpaqueTy
        | DefKind::Impl { .. }
        | DefKind::Field
        | DefKind::TyParam
        | DefKind::Closure
        | DefKind::SyntheticCoroutineBody => true,
        DefKind::Mod
        | DefKind::ForeignMod
        | DefKind::ConstParam
        | DefKind::Macro(..)
        | DefKind::Use
        | DefKind::LifetimeParam
        | DefKind::GlobalAsm
        | DefKind::ExternCrate
        | DefKind::TestBinderConstraints => false,
    }
}

fn should_encode_type(tcx: TyCtxt<'_>, def_id: LocalDefId, def_kind: DefKind) -> bool {
    match def_kind {
        DefKind::Struct
        | DefKind::Union
        | DefKind::Enum
        | DefKind::Variant
        | DefKind::Ctor(..)
        | DefKind::Field
        | DefKind::Fn
        | DefKind::Const
        | DefKind::Static { nested: false, .. }
        | DefKind::TyAlias
        | DefKind::ForeignTy
        | DefKind::Impl { .. }
        | DefKind::AssocFn
        | DefKind::AssocConst
        | DefKind::Closure
        | DefKind::ConstParam
        | DefKind::AnonConst
        | DefKind::SyntheticCoroutineBody => true,

        DefKind::OpaqueTy => {
            let origin = tcx.local_opaque_ty_origin(def_id);
            if let hir::OpaqueTyOrigin::FnReturn { parent, .. }
            | hir::OpaqueTyOrigin::AsyncFn { parent, .. } = origin
                && let hir::Node::TraitItem(trait_item) = tcx.hir_node_by_def_id(parent)
                && let (_, hir::TraitFn::Required(..)) = trait_item.expect_fn()
            {
                false
            } else {
                true
            }
        }

        DefKind::AssocTy => {
            let assoc_item = tcx.associated_item(def_id);
            match assoc_item.container {
                ty::AssocContainer::InherentImpl | ty::AssocContainer::TraitImpl(_) => true,
                ty::AssocContainer::Trait => assoc_item.defaultness(tcx).has_value(),
            }
        }
        DefKind::TyParam => {
            let hir::Node::GenericParam(param) = tcx.hir_node_by_def_id(def_id) else { bug!() };
            let hir::GenericParamKind::Type { default, .. } = param.kind else { bug!() };
            default.is_some()
        }

        DefKind::Trait
        | DefKind::TraitAlias
        | DefKind::Mod
        | DefKind::ForeignMod
        | DefKind::Macro(..)
        | DefKind::Static { nested: true, .. }
        | DefKind::Use
        | DefKind::LifetimeParam
        | DefKind::GlobalAsm
        | DefKind::ExternCrate
        | DefKind::TestBinderConstraints => false,
    }
}

fn should_encode_fn_sig(def_kind: DefKind) -> bool {
    match def_kind {
        DefKind::Fn | DefKind::AssocFn | DefKind::Ctor(_, CtorKind::Fn) => true,

        DefKind::Struct
        | DefKind::Union
        | DefKind::Enum
        | DefKind::Variant
        | DefKind::Field
        | DefKind::Const
        | DefKind::Static { .. }
        | DefKind::Ctor(..)
        | DefKind::TyAlias
        | DefKind::OpaqueTy
        | DefKind::ForeignTy
        | DefKind::Impl { .. }
        | DefKind::AssocConst
        | DefKind::Closure
        | DefKind::ConstParam
        | DefKind::AnonConst
        | DefKind::AssocTy
        | DefKind::TyParam
        | DefKind::Trait
        | DefKind::TraitAlias
        | DefKind::Mod
        | DefKind::ForeignMod
        | DefKind::Macro(..)
        | DefKind::Use
        | DefKind::LifetimeParam
        | DefKind::GlobalAsm
        | DefKind::ExternCrate
        | DefKind::SyntheticCoroutineBody
        | DefKind::TestBinderConstraints => false,
    }
}

fn should_encode_constness(def_kind: DefKind) -> bool {
    match def_kind {
        DefKind::Fn
        | DefKind::AssocFn
        | DefKind::Closure
        | DefKind::Ctor(_, CtorKind::Fn)
        | DefKind::Impl { of_trait: false } => true,

        DefKind::Struct
        | DefKind::Union
        | DefKind::Enum
        | DefKind::Field
        | DefKind::Const
        | DefKind::AssocConst
        | DefKind::AnonConst
        | DefKind::Static { .. }
        | DefKind::TyAlias
        | DefKind::OpaqueTy
        | DefKind::Impl { .. }
        | DefKind::ForeignTy
        | DefKind::ConstParam
        | DefKind::AssocTy
        | DefKind::TyParam
        | DefKind::Trait
        | DefKind::TraitAlias
        | DefKind::Mod
        | DefKind::ForeignMod
        | DefKind::Macro(..)
        | DefKind::Use
        | DefKind::LifetimeParam
        | DefKind::GlobalAsm
        | DefKind::ExternCrate
        | DefKind::Ctor(_, CtorKind::Const)
        | DefKind::Variant
        | DefKind::SyntheticCoroutineBody
        | DefKind::TestBinderConstraints => false,
    }
}

fn should_encode_const(def_kind: DefKind) -> bool {
    match def_kind {
        // FIXME(mgca): should we remove Const and AssocConst here?
        DefKind::Const | DefKind::AssocConst | DefKind::AnonConst => true,

        DefKind::Struct
        | DefKind::Union
        | DefKind::Enum
        | DefKind::Variant
        | DefKind::Ctor(..)
        | DefKind::Field
        | DefKind::Fn
        | DefKind::Static { .. }
        | DefKind::TyAlias
        | DefKind::OpaqueTy
        | DefKind::ForeignTy
        | DefKind::Impl { .. }
        | DefKind::AssocFn
        | DefKind::Closure
        | DefKind::ConstParam
        | DefKind::AssocTy
        | DefKind::TyParam
        | DefKind::Trait
        | DefKind::TraitAlias
        | DefKind::Mod
        | DefKind::ForeignMod
        | DefKind::Macro(..)
        | DefKind::Use
        | DefKind::LifetimeParam
        | DefKind::GlobalAsm
        | DefKind::ExternCrate
        | DefKind::SyntheticCoroutineBody
        | DefKind::TestBinderConstraints => false,
    }
}

impl<'tcx> EncodeContext<'tcx> {
    fn encode_attrs(&mut self, def_id: LocalDefId) {
        let tcx = self.tcx;
        let mut state = AnalyzeAttrState {
            is_exported: tcx.is_exported_definition(def_id),
            is_doc_hidden: false,
        };
        let attr_iter = tcx
            .hir_attrs(tcx.local_def_id_to_hir_id(def_id))
            .iter()
            .filter(|attr| analyze_attr(*attr, &mut state));

        self.table_writer().attributes(def_id, attr_iter);

        let mut attr_flags = AttrFlags::empty();
        if state.is_doc_hidden {
            attr_flags |= AttrFlags::IS_DOC_HIDDEN;
        }

        self.table_writer().attr_flags(def_id, attr_flags);
    }

    /// Helper struct simplifying writing to tables in the `tables` field.
    ///
    /// Writing to a field of `tables` should be as simple as
    /// `self.table_writer().field(index, tcx.get_field_value(index))`, even for complex structs
    /// that require encoding as `LazyValue`/`LazyArray` first.
    fn table_writer(&mut self) -> super::TableWriter<'tcx, '_> {
        super::TableWriter { encoder: self }
    }

    fn encode_def_ids(&mut self) {
        // Proc-macro crates only export proc-macro items, which are looked
        // up using `proc_macro_data`
        if self.is_proc_macro {
            return;
        }

        let linked = self.links.is_some();
        self.def_blocks(|this, local_id| {
            this.encode_def(local_id);
            if linked {
                this.encode_mir_of(local_id);
            }
        });
    }

    fn encode_modules(&mut self) {
        self.encode_info_for_mod(CRATE_DEF_ID);
        if self.is_proc_macro {
            return;
        }

        let tcx = self.tcx;
        // These are not queries, they would make every block of a module, trait or enum depend on
        // `resolutions`.
        for local_id in self.local_defs_remapping.iter_sorted_local_ids() {
            match tcx.def_kind(local_id) {
                DefKind::Mod if local_id != CRATE_DEF_ID => self.encode_info_for_mod(local_id),
                DefKind::Trait | DefKind::Enum => {
                    let module_children = tcx.module_children_local(local_id);
                    self.table_writer().module_children_non_reexports(
                        local_id,
                        module_children.iter().map(|child| child.res.def_id().expect_local()),
                    );
                }
                _ => {}
            }
        }

        for (def_id, impls) in &tcx.crate_inherent_impls(()).0.inherent_impls {
            self.table_writer()
                .inherent_impls(*def_id, impls.iter().map(|def_id| def_id.expect_local()));
        }

        for (def_id, res_map) in &tcx.resolutions(()).doc_link_resolutions {
            self.table_writer().doc_link_resolutions(def_id.to_local_def_id(), res_map);
        }

        for (def_id, traits) in &tcx.resolutions(()).doc_link_traits_in_scope {
            self.table_writer().doc_link_traits_in_scope(def_id.to_local_def_id(), traits);
        }
    }

    fn encode_def(&mut self, local_id: LocalDefId) {
        let tcx = self.tcx;
        let def_id = local_id.to_def_id();
        {
            if self.links.is_some() {
                self.encode_def_path(local_id);
            }
            let def_kind = tcx.def_kind(local_id);
            self.table_writer().def_kind(local_id, def_kind);

            // The `DefCollector` will sometimes create unnecessary `DefId`s
            // for trivial const arguments which are directly lowered to
            // `ConstArgKind::Path`. We never actually access this `DefId`
            // anywhere so we don't need to encode it for other crates.
            // FIXME(mgca): This probably isn't true, they probably are accessed, but, test case?
            if def_kind == DefKind::AnonConst
                && matches!(
                    tcx.hir_node_by_def_id(local_id),
                    hir::Node::ConstArg(_)
                        | hir::Node::Infer(hir::InferArg { kind: hir::InferArgKind::Const, .. })
                )
            {
                return;
            }

            if def_kind == DefKind::Field
                && let hir::Node::Field(field) = tcx.hir_node_by_def_id(local_id)
                && let Some(anon) = field.default
            {
                self.table_writer().default_fields(local_id, anon.def_id.to_def_id());
            }

            if should_encode_span(def_kind) {
                let def_span = tcx.def_span(local_id);
                self.table_writer().def_span(local_id, def_span);
            }
            if should_encode_attrs(def_kind) {
                self.encode_attrs(local_id);
            }
            if should_encode_expn_that_defined(def_kind) {
                self.table_writer().expn_that_defined(local_id, tcx.expn_that_defined(def_id));
            }
            if should_encode_span(def_kind)
                && let Some(ident_span) = tcx.def_ident_span(def_id)
            {
                self.table_writer().def_ident_span(local_id, ident_span);
            }
            if def_kind.has_codegen_attrs() {
                self.table_writer().codegen_fn_attrs(local_id, tcx.codegen_fn_attrs(def_id));
            }
            if should_encode_visibility(def_kind) {
                let vis = tcx.local_visibility(local_id).map_id(|mod_id| mod_id.to_local_def_id());
                self.table_writer().visibility(local_id, vis);
            }
            if should_encode_stability(def_kind) {
                self.encode_stability(local_id);
                self.encode_const_stability(local_id);
                self.encode_default_body_stability(local_id);
                self.encode_deprecation(local_id);
            }
            if should_encode_variances(tcx, def_id, def_kind) {
                let v = tcx.variances_of(def_id);
                self.table_writer().variances_of(local_id, v);
            }
            if should_encode_fn_sig(def_kind) {
                self.table_writer().fn_sig(local_id, tcx.fn_sig(def_id));
            }
            if should_encode_generics(def_kind) {
                let g = tcx.generics_of(def_id);
                self.table_writer().generics_of(local_id, g);
                self.table_writer().explicit_clauses_of(local_id, tcx.explicit_clauses_of(def_id));
                let inferred_outlives = tcx.inferred_outlives_of(def_id);
                self.table_writer().inferred_outlives_of(local_id, inferred_outlives);

                for param in &g.own_params {
                    if let ty::GenericParamDefKind::Const { has_default: true, .. } = param.kind {
                        let default = tcx.const_param_default(param.def_id);
                        self.table_writer()
                            .const_param_default(param.def_id.expect_local(), default);
                    }
                }
            }
            if tcx.is_conditionally_const(def_id) {
                self.table_writer().const_conditions(local_id, tcx.const_conditions(def_id));
            }
            if should_encode_type(tcx, local_id, def_kind) {
                self.table_writer().type_of(local_id, tcx.type_of(def_id));
            }
            if should_encode_constness(def_kind) {
                let constness = tcx.constness(def_id);
                self.table_writer().constness(local_id, constness);
            }
            if let DefKind::Fn | DefKind::AssocFn = def_kind {
                let asyncness = tcx.asyncness(def_id);
                self.table_writer().asyncness(local_id, asyncness);
                self.table_writer().fn_arg_idents(local_id, tcx.fn_arg_idents(def_id));
            }
            self.table_writer().intrinsic(local_id, tcx.intrinsic(def_id));
            if let DefKind::TyParam | DefKind::Trait = def_kind {
                let default = tcx.object_lifetime_default(def_id);
                self.table_writer().object_lifetime_default(local_id, default);
            }
            if let DefKind::Trait = def_kind {
                self.table_writer().trait_def(local_id, tcx.trait_def(def_id));
                self.table_writer().explicit_super_clauses_of(
                    local_id,
                    tcx.explicit_super_clauses_of(def_id).skip_binder(),
                );
                self.table_writer().explicit_implied_clauses_of(
                    local_id,
                    tcx.explicit_implied_clauses_of(def_id).skip_binder(),
                );
                if tcx.is_const_trait(def_id) {
                    self.table_writer().explicit_implied_const_bounds(
                        local_id,
                        tcx.explicit_implied_const_bounds(def_id).skip_binder(),
                    );
                }
            }
            if let DefKind::TraitAlias = def_kind {
                self.table_writer().trait_def(local_id, tcx.trait_def(def_id));
                self.table_writer().explicit_super_clauses_of(
                    local_id,
                    tcx.explicit_super_clauses_of(def_id).skip_binder(),
                );
                self.table_writer().explicit_implied_clauses_of(
                    local_id,
                    tcx.explicit_implied_clauses_of(def_id).skip_binder(),
                );
            }
            if let DefKind::Trait | DefKind::Impl { .. } = def_kind {
                let associated_item_def_ids = tcx.associated_item_def_ids(def_id);
                self.table_writer().associated_item_or_field_def_ids(
                    local_id,
                    associated_item_def_ids.iter().map(|&def_id| def_id.expect_local()),
                );
                for &def_id in associated_item_def_ids {
                    self.encode_info_for_assoc_item(def_id.expect_local());
                }
            }
            if let DefKind::Closure | DefKind::SyntheticCoroutineBody = def_kind
                && let Some(coroutine_kind) = tcx.coroutine_kind(def_id)
            {
                self.table_writer().coroutine_kind(local_id, coroutine_kind);
            }
            if def_kind == DefKind::Closure
                && tcx.type_of(def_id).skip_binder().is_coroutine_closure()
            {
                let coroutine_for_closure = tcx.coroutine_for_closure(def_id);
                let remapped_id =
                    RemappedRawDefId::create(coroutine_for_closure, &self.local_defs_remapping);

                self.table_writer().coroutine_for_closure(local_id, remapped_id);

                // If this async closure has a by-move body, record it too.
                if tcx.needs_coroutine_by_move_body_def_id(coroutine_for_closure) {
                    let id = tcx.coroutine_by_move_body_def_id(coroutine_for_closure);
                    let id = RemappedRawDefId::create(id, &self.local_defs_remapping);

                    self.table_writer()
                        .coroutine_by_move_body_def_id(coroutine_for_closure.expect_local(), id);
                }
            }
            if let DefKind::Static { .. } = def_kind {
                if !tcx.is_foreign_item(def_id) {
                    match tcx.eval_static_initializer(def_id) {
                        Ok(data) => {
                            self.table_writer().eval_static_initializer(local_id, data);
                        }
                        Err(err) => match err {
                            interpret::ErrorHandled::Reported(_, _) => {
                                tcx.dcx().delayed_bug(format!(
                                    "eval_static_initializer returned an error in metadata emission"
                                ));
                            }
                            interpret::ErrorHandled::TooGeneric(span) => {
                                span_bug!(span, "generic static???");
                            }
                        },
                    };
                }
            }
            if let DefKind::Enum | DefKind::Struct | DefKind::Union = def_kind {
                self.encode_info_for_adt(local_id);
            }
            if let DefKind::Macro(_) = def_kind {
                self.encode_info_for_macro(local_id);
            }
            if let DefKind::TyAlias = def_kind {
                self.table_writer()
                    .type_alias_is_checked(local_id, tcx.type_alias_is_checked(def_id));

                if tcx.type_alias_is_checked(def_id) {
                    self.table_writer().live_args_for_alias_params(
                        local_id,
                        tcx.live_args_for_alias_params(def_id),
                    );
                }
            }
            if let DefKind::OpaqueTy = def_kind {
                self.encode_explicit_item_bounds(local_id);
                self.encode_explicit_item_self_bounds(local_id);
                self.table_writer().opaque_ty_origin(local_id, tcx.opaque_ty_origin(def_id));
                self.encode_precise_capturing_args(local_id);
                if tcx.is_conditionally_const(def_id) {
                    self.table_writer().explicit_implied_const_bounds(
                        local_id,
                        tcx.explicit_implied_const_bounds(def_id).skip_binder(),
                    );
                }
                self.table_writer()
                    .live_args_for_alias_params(local_id, tcx.live_args_for_alias_params(def_id));
                self.table_writer()
                    .captured_args_for_opaque(local_id, tcx.captured_args_for_opaque(def_id));
            }
            if let DefKind::AssocTy = def_kind {
                let assoc_item = tcx.associated_item(def_id);
                match assoc_item.container {
                    ty::AssocContainer::Trait => {
                        self.table_writer().live_args_for_alias_params(
                            local_id,
                            tcx.live_args_for_alias_params(def_id),
                        );
                    }
                    ty::AssocContainer::InherentImpl => {
                        self.table_writer().live_args_for_alias_params(
                            local_id,
                            tcx.live_args_for_alias_params(def_id),
                        );
                    }
                    ty::AssocContainer::TraitImpl(_) => {}
                }
            }
            if let DefKind::AnonConst = def_kind {
                self.table_writer().anon_const_kind(local_id, tcx.anon_const_kind(def_id));
            }
            if let DefKind::Const | DefKind::AssocConst = def_kind {
                self.table_writer().const_of_item(local_id, tcx.const_of_item(def_id));
            }
            if tcx.impl_method_has_trait_impl_trait_tys(def_id)
                && let Ok(table) = tcx.collect_return_position_impl_trait_in_trait_tys(def_id)
            {
                self.table_writer()
                    .collect_return_position_impl_trait_in_trait_tys(local_id, table);
            }
            if let DefKind::Impl { of_trait: true } = def_kind {
                self.encode_info_for_trait_impl(local_id);
            }
            if let DefKind::Impl { .. } | DefKind::Trait = def_kind {
                let table = tcx.associated_types_for_impl_traits_in_trait_or_impl(def_id);
                self.table_writer()
                    .associated_types_for_impl_traits_in_trait_or_impl(local_id, table);
            }
        }
    }

    fn encode_externally_implementable_items(&mut self) -> LazyArray<EiiMapEncodedKeyValue> {
        empty_proc_macro!(self);
        let externally_implementable_items = self.tcx.externally_implementable_items(LOCAL_CRATE);

        self.lazy_array(externally_implementable_items.iter().map(
            |(foreign_item, (decl, impls))| {
                (
                    *foreign_item,
                    (decl.clone(), impls.iter().map(|(impl_did, i)| (*impl_did, *i)).collect()),
                )
            },
        ))
    }

    #[instrument(level = "trace", skip(self))]
    fn encode_info_for_adt(&mut self, local_def_id: LocalDefId) {
        let def_id = local_def_id.to_def_id();
        let tcx = self.tcx;
        let adt_def = tcx.adt_def(def_id);
        self.table_writer().repr_options(local_def_id, adt_def.repr());

        let params_in_repr = tcx.params_in_repr(def_id);
        self.table_writer().params_in_repr(local_def_id, params_in_repr);

        // The list of the variants of an enum is encoded by `encode_modules`.
        if !adt_def.is_enum() {
            // For non-enum, there is only one variant, and its def_id is the adt's.
            debug_assert_eq!(adt_def.variants().len(), 1);
            debug_assert_eq!(adt_def.non_enum_variant().def_id, def_id);
            // Therefore, the loop over variants will encode its fields as the adt's children.
        }

        for (idx, variant) in adt_def.variants().iter_enumerated() {
            let variant_id = variant.def_id.expect_local();

            let data = VariantData {
                discr: variant.discr,
                idx,
                ctor: variant.ctor.map(|(kind, def_id)| (kind, def_id.expect_local())),
                is_non_exhaustive: variant.is_field_list_non_exhaustive(),
            };
            self.table_writer().variant_data(variant_id, data);

            self.table_writer().associated_item_or_field_def_ids(
                variant_id,
                variant.fields.iter().map(|f| f.did.expect_local()),
            );

            for field in &variant.fields {
                let field_id = field.did.expect_local();
                self.table_writer().safety(field_id, field.safety);
                self.table_writer().mut_restriction(field_id, field.mut_restriction);
            }

            if let Some((CtorKind::Fn, ctor_def_id)) = variant.ctor {
                let fn_sig = tcx.fn_sig(ctor_def_id);
                // FIXME only encode signature for ctor_def_id
                self.table_writer().fn_sig(variant_id, fn_sig);
            }
        }

        if let Some(destructor) = tcx.adt_destructor(local_def_id) {
            self.table_writer().adt_destructor(local_def_id, destructor);
        }

        if let Some(destructor) = tcx.adt_async_destructor(local_def_id) {
            self.table_writer().adt_async_destructor(local_def_id, destructor);
        }
    }

    #[instrument(level = "debug", skip(self))]
    fn encode_info_for_mod(&mut self, local_def_id: LocalDefId) {
        let tcx = self.tcx;

        // If we are encoding a proc-macro crates, `encode_info_for_mod` will
        // only ever get called for the crate root. We still want to encode
        // the crate root for consistency with other crates (some of the resolver
        // code uses it). However, we skip encoding anything relating to child
        // items - we encode information about proc-macros later on.
        if self.is_proc_macro {
            // Encode this here because we don't do it in encode_def_ids.
            self.table_writer()
                .expn_that_defined(local_def_id, tcx.expn_that_defined(local_def_id));
        } else {
            let module_children = tcx.module_children_local(local_def_id);

            self.table_writer().module_children_non_reexports(
                local_def_id,
                module_children
                    .iter()
                    .filter(|child| child.reexport_chain.is_empty())
                    .map(|child| child.res.def_id().expect_local()),
            );

            self.table_writer().module_children_reexports(
                local_def_id,
                module_children.iter().filter(|child| !child.reexport_chain.is_empty()),
            );

            let ambig_module_children = tcx
                .resolutions(())
                .ambig_module_children
                .get(&local_def_id)
                .map_or_default(|v| &v[..]);
            self.table_writer().ambig_module_children(local_def_id, ambig_module_children);
        }
    }

    fn encode_explicit_item_bounds(&mut self, def_id: LocalDefId) {
        debug!("EncodeContext::encode_explicit_item_bounds({:?})", def_id);
        let bounds = self.tcx.explicit_item_bounds(def_id).skip_binder();
        self.table_writer().explicit_item_bounds(def_id, bounds);
    }

    fn encode_explicit_item_self_bounds(&mut self, def_id: LocalDefId) {
        debug!("EncodeContext::encode_explicit_item_self_bounds({:?})", def_id);
        let bounds = self.tcx.explicit_item_self_bounds(def_id).skip_binder();
        self.table_writer().explicit_item_self_bounds(def_id, bounds);
    }

    #[instrument(level = "debug", skip(self))]
    fn encode_info_for_assoc_item(&mut self, def_id: LocalDefId) {
        let tcx = self.tcx;
        let item = tcx.associated_item(def_id);

        if matches!(item.container, AssocContainer::Trait | AssocContainer::TraitImpl(_)) {
            self.table_writer().defaultness(def_id, item.defaultness(tcx));
        }

        self.table_writer().assoc_container(def_id, item.container);

        if let Some(item_name) = item.opt_name() {
            self.table_writer().opt_item_name(def_id, Some(item_name));
        }

        if let AssocContainer::Trait = item.container
            && item.is_type()
        {
            self.encode_explicit_item_bounds(def_id);
            self.encode_explicit_item_self_bounds(def_id);
            if tcx.is_conditionally_const(def_id) {
                self.table_writer().explicit_implied_const_bounds(
                    def_id,
                    tcx.explicit_implied_const_bounds(def_id).skip_binder(),
                );
            }
        }
        if let ty::AssocKind::Type { data: ty::AssocTypeData::Rpitit(rpitit_info) } = item.kind {
            self.table_writer().opt_rpitit_info(def_id, rpitit_info);
            if matches!(rpitit_info, ty::ImplTraitInTraitData::Trait { .. }) {
                self.table_writer()
                    .assumed_wf_types_for_rpitit(def_id, tcx.assumed_wf_types_for_rpitit(def_id));
                self.encode_precise_capturing_args(def_id);
            }
        }
    }

    fn encode_precise_capturing_args(&mut self, def_id: LocalDefId) {
        let Some(precise_capturing_args) = self.tcx.rendered_precise_capturing_args(def_id) else {
            return;
        };

        self.table_writer().rendered_precise_capturing_args(def_id, precise_capturing_args);
    }

    fn encode_mir_opt(&mut self, def_id: LocalDefId) {
        let tcx = self.tcx;
        let mir = tcx.optimized_mir(def_id);
        self.table_writer().optimized_mir(def_id, mir);

        self.table_writer().cross_crate_inlinable(def_id, tcx.cross_crate_inlinable(def_id));

        // Normally we'd encode tcx.body_is_nounwind(def_id), but since the implementation
        // of that query is so simple we can repeat its implementation here to generate
        // fewer dep graph edges.
        self.table_writer().body_is_nounwind(def_id, !mir.can_unwind());

        self.table_writer().closure_saved_names_of_captured_variables(
            def_id,
            tcx.closure_saved_names_of_captured_variables(def_id),
        );

        let is_coroutine = tcx.is_coroutine(def_id.to_def_id());
        if is_coroutine && let Some(witnesses) = tcx.mir_coroutine_witnesses(def_id) {
            self.table_writer().mir_coroutine_witnesses(def_id, witnesses);
        }

        // Otherwise `encode_mir_const` encodes them. This has to match `should_encode_mir`, but
        // must not depend on the caller to keep the block self-contained.
        let encodes_const = !is_coroutine
            && matches!(tcx.def_kind(def_id), DefKind::AssocFn | DefKind::Fn | DefKind::Closure)
            && tcx.is_const_fn(def_id.to_def_id());
        if !encodes_const {
            self.table_writer().promoted_mir(def_id, tcx.promoted_mir(def_id));
        }
    }

    fn encode_mir_const(&mut self, def_id: LocalDefId) {
        let tcx = self.tcx;
        if let Some((val, ty)) = tcx.trivial_const(def_id) {
            self.table_writer().trivial_const(def_id, (val, ty));
        } else {
            self.table_writer().mir_for_ctfe(def_id, tcx.mir_for_ctfe(def_id));
            self.table_writer().promoted_mir(def_id, tcx.promoted_mir(def_id));
        }

        // FIXME(generic_const_exprs): this feels wrong to have in `encode_mir`
        let abstract_const = tcx.thir_abstract_const(def_id);
        if let Ok(Some(abstract_const)) = abstract_const {
            self.table_writer().thir_abstract_const(def_id, abstract_const);
        }

        if should_encode_const(tcx.def_kind(def_id)) {
            let qualifs = tcx.mir_const_qualif(def_id);
            self.table_writer().mir_const_qualif(def_id, qualifs);
            let body = tcx.hir_maybe_body_owned_by(def_id);
            if let Some(body) = body {
                let const_data = rendered_const(tcx, &body, def_id);
                self.table_writer().rendered_const(def_id, const_data);
            }
        }
    }

    fn encode_mir_of(&mut self, def_id: LocalDefId) {
        let (encode_const, encode_opt) = should_encode_mir(self.tcx, def_id);
        if encode_opt {
            self.encode_mir_opt(def_id);
        }
        if encode_const {
            self.encode_mir_const(def_id);
        }
    }

    fn encode_mir(&mut self) {
        if self.is_proc_macro {
            return;
        }

        let tcx = self.tcx;
        // In linked mode the MIR is part of the block of each definition.
        if self.links.is_none() {
            for &def_id in tcx.mir_keys(()) {
                debug!("EntryBuilder::encode_mir({:?})", def_id);
                self.encode_mir_of(def_id);
            }
        }

        // Encode all the deduced parameter attributes for everything that has MIR, even for items
        // that can't be inlined. But don't if we aren't optimizing in non-incremental mode, to
        // save the query traffic.
        if tcx.sess.opts.output_types.should_codegen()
            && tcx.sess.opts.optimize != OptLevel::No
            && tcx.sess.opts.incremental.is_none()
        {
            for &local_def_id in tcx.mir_keys(()) {
                if let DefKind::AssocFn | DefKind::Fn = tcx.def_kind(local_def_id) {
                    self.table_writer().deduced_param_attrs(
                        local_def_id,
                        tcx.deduced_param_attrs(local_def_id.to_def_id()),
                    );
                }
            }
        }
    }

    #[instrument(level = "debug", skip(self))]
    fn encode_stability(&mut self, def_id: LocalDefId) {
        // The query lookup can take a measurable amount of time in crates with many items. Check if
        // the stability attributes are even enabled before using their queries.
        if self.feat.staged_api() || self.tcx.sess.opts.unstable_opts.force_unstable_if_unmarked {
            if let Some(stab) = self.tcx.lookup_stability(def_id) {
                self.table_writer().lookup_stability(def_id, stab);
            }
        }
    }

    #[instrument(level = "debug", skip(self))]
    fn encode_const_stability(&mut self, def_id: LocalDefId) {
        // The query lookup can take a measurable amount of time in crates with many items. Check if
        // the stability attributes are even enabled before using their queries.
        if self.feat.staged_api() || self.tcx.sess.opts.unstable_opts.force_unstable_if_unmarked {
            if let Some(stab) = self.tcx.lookup_const_stability(def_id) {
                self.table_writer().lookup_const_stability(def_id, stab);
            }
        }
    }

    #[instrument(level = "debug", skip(self))]
    fn encode_default_body_stability(&mut self, def_id: LocalDefId) {
        // The query lookup can take a measurable amount of time in crates with many items. Check if
        // the stability attributes are even enabled before using their queries.
        if self.feat.staged_api() || self.tcx.sess.opts.unstable_opts.force_unstable_if_unmarked {
            if let Some(stab) = self.tcx.lookup_default_body_stability(def_id) {
                self.table_writer().lookup_default_body_stability(def_id, stab);
            }
        }
    }

    #[instrument(level = "debug", skip(self))]
    fn encode_deprecation(&mut self, def_id: LocalDefId) {
        if let Some(depr) = self.tcx.lookup_deprecation(def_id.to_def_id()) {
            self.table_writer().lookup_deprecation_entry(def_id, depr);
        }
    }

    #[instrument(level = "debug", skip(self))]
    fn encode_info_for_macro(&mut self, def_id: LocalDefId) {
        let tcx = self.tcx;

        let (_, macro_def, _) = tcx.hir_expect_item(def_id).expect_macro();
        self.table_writer().is_macro_rules(def_id, macro_def.macro_rules);
        self.table_writer().macro_definition(def_id, &*macro_def.body);
    }

    fn encode_native_libraries(&mut self) -> LazyArray<NativeLib> {
        empty_proc_macro!(self);
        let used_libraries = self.tcx.native_libraries(LOCAL_CRATE);
        self.lazy_array(used_libraries.iter())
    }

    fn encode_foreign_modules(&mut self) -> LazyArray<ForeignModule> {
        empty_proc_macro!(self);
        let foreign_modules = self.tcx.foreign_modules(LOCAL_CRATE);
        self.lazy_array(foreign_modules.iter().map(|(_, m)| m).cloned())
    }

    fn encode_hygiene(&mut self) -> (SyntaxContextTable, ExpnDataTable, ExpnHashTable) {
        let mut syntax_contexts: TableBuilder<_, _, _> = Default::default();
        let mut expn_data_table: TableBuilder<_, _, _> = Default::default();
        let mut expn_hash_table: TableBuilder<_, _, _> = Default::default();

        HygieneEncodeContext::encode(
            &Rc::clone(&self.hygiene_ctxt),
            &mut (&mut *self, &mut syntax_contexts, &mut expn_data_table, &mut expn_hash_table),
            |(this, syntax_contexts, _, _), ctxt, ctxt_data| {
                let ctxt = this.syntax_context_remapping.map_id(ctxt);
                syntax_contexts.set_some(ctxt, this.lazy(ctxt_data));
            },
            |(this, _, expn_data_table, expn_hash_table), expn_id, expn_data, hash| {
                if let Some(expn_id) = expn_id.as_local() {
                    let expn_index = this.local_expn_id_remapping.map_id(expn_id);

                    expn_data_table.set_some(expn_index, this.lazy(expn_data.expect("local expn")));
                    expn_hash_table.set_some(expn_index, this.lazy(hash));
                }
            },
        );

        (
            syntax_contexts.encode(&mut self.opaque),
            expn_data_table.encode(&mut self.opaque),
            expn_hash_table.encode(&mut self.opaque),
        )
    }

    fn encode_proc_macros(&mut self) -> Option<ProcMacroData> {
        let is_proc_macro = self.tcx.crate_types().contains(&CrateType::ProcMacro);
        if is_proc_macro {
            let tcx = self.tcx;
            let proc_macro_decls_static = tcx.proc_macro_decls_static(()).unwrap();
            let proc_macro_decls_static = self.lazy(proc_macro_decls_static);

            let stability = tcx.lookup_stability(CRATE_DEF_ID);

            self.table_writer().def_kind(CRATE_DEF_ID, DefKind::Mod);
            self.table_writer().def_span(CRATE_DEF_ID, tcx.def_span(CRATE_DEF_ID.to_def_id()));
            self.encode_attrs(CRATE_DEF_ID);
            let vis = tcx.local_visibility(CRATE_DEF_ID).map_id(|mod_id| mod_id.to_local_def_id());
            self.table_writer().visibility(CRATE_DEF_ID, vis);
            if let Some(stability) = stability {
                self.table_writer().lookup_stability(CRATE_DEF_ID, stability);
            }
            self.encode_deprecation(CRATE_DEF_ID);
            if let Some(res_map) = tcx.resolutions(()).doc_link_resolutions.get(&CRATE_MOD_ID) {
                self.table_writer().doc_link_resolutions(CRATE_DEF_ID, res_map);
            }
            if let Some(traits) = tcx.resolutions(()).doc_link_traits_in_scope.get(&CRATE_MOD_ID) {
                self.table_writer().doc_link_traits_in_scope(CRATE_DEF_ID, traits);
            }

            let mut macros = vec![];

            // Normally, this information is encoded when we walk the items
            // defined in this crate. However, we skip doing that for proc-macro crates,
            // so we manually encode just the information that we need
            for &proc_macro in &tcx.resolutions(()).proc_macros {
                let id = proc_macro;
                let proc_macro = tcx.local_def_id_to_hir_id(proc_macro);
                let mut name = tcx.hir_name(proc_macro);
                let span = tcx.hir_span(proc_macro);
                // Proc-macros may have attributes like `#[allow_internal_unstable]`,
                // so downstream crates need access to them.
                let attrs = tcx.hir_attrs(proc_macro);
                let (macro_kind, kind) = if find_attr!(attrs, ProcMacro) {
                    (MacroKind::Bang, ProcMacroKind::Bang { name: name.as_str().to_owned() })
                } else if find_attr!(attrs, ProcMacroAttribute) {
                    (MacroKind::Attr, ProcMacroKind::Attr { name: name.as_str().to_owned() })
                } else if let Some((trait_name, helper_attrs)) = find_attr!(attrs,
                    ProcMacroDerive { trait_name, helper_attrs } => (trait_name, helper_attrs))
                {
                    name = *trait_name;
                    (
                        MacroKind::Derive,
                        ProcMacroKind::CustomDerive {
                            trait_name: name.as_str().to_owned(),
                            attributes: helper_attrs
                                .iter()
                                .map(|attr| attr.as_str().to_owned())
                                .collect(),
                        },
                    )
                } else {
                    bug!("Unknown proc-macro type for item {:?}", id);
                };

                macros.push((id, self.lazy(kind)));

                let mut def_key = tcx.hir_def_key(id);
                def_key.disambiguated_data.data = DefPathData::MacroNs(name);

                self.table_writer().def_kind(id, DefKind::Macro(macro_kind.into()));

                self.encode_attrs(id);
                self.table_writer().def_keys(id, def_key);
                self.table_writer().def_ident_span(id, span);
                self.table_writer().def_span(id, span);
                self.table_writer().visibility(id, ty::Visibility::Public);
                if let Some(stability) = stability {
                    self.table_writer().lookup_stability(id, stability);
                }
            }

            let macros = self.lazy_array(macros);

            let mut proc_macro_quoted_spans = TableBuilder::default();
            for (i, span) in tcx.sess.proc_macro_quoted_spans() {
                proc_macro_quoted_spans.set_some(i, self.lazy(span));
            }

            let proc_macro_quoted_spans = proc_macro_quoted_spans.encode(&mut self.opaque);

            Some(ProcMacroData {
                proc_macro_decls_static,
                stability,
                macros,
                proc_macro_quoted_spans,
            })
        } else {
            None
        }
    }

    fn encode_debugger_visualizers(&mut self) -> LazyArray<DebuggerVisualizerFile> {
        empty_proc_macro!(self);
        self.lazy_array(
            self.tcx
                .debugger_visualizers(LOCAL_CRATE)
                .iter()
                // Erase the path since it may contain privacy sensitive data
                // that we don't want to end up in crate metadata.
                // The path is only needed for the local crate because of
                // `--emit dep-info`.
                .map(DebuggerVisualizerFile::path_erased),
        )
    }

    fn encode_crate_deps(&mut self) -> LazyArray<CrateDep> {
        empty_proc_macro!(self);

        let deps = self
            .tcx
            .crates(())
            .iter()
            .map(|&cnum| {
                let dep = CrateDep {
                    name: self.tcx.crate_name(cnum),
                    hash: self.tcx.crate_hash(cnum),
                    host_hash: self.tcx.crate_host_hash(cnum),
                    kind: self.tcx.crate_dep_kind(cnum),
                    is_private: self.tcx.is_private_dep(cnum),
                };
                (cnum, dep)
            })
            .collect::<Vec<_>>();

        {
            // Sanity-check the crate numbers
            let mut expected_cnum = 1;
            for &(n, _) in &deps {
                assert_eq!(n, CrateNum::new(expected_cnum));
                expected_cnum += 1;
            }
        }

        // We're just going to write a list of crate 'name-hash-version's, with
        // the assumption that they are numbered 1 to n.
        // FIXME (#2166): This is not nearly enough to support correct versioning
        // but is enough to get transitive crate dependencies working.
        self.lazy_array(deps.iter().map(|(_, dep)| dep))
    }

    fn encode_target_modifiers(&mut self) -> LazyArray<TargetModifier> {
        empty_proc_macro!(self);
        let tcx = self.tcx;
        self.lazy_array(tcx.sess.opts.gather_target_modifiers())
    }

    fn encode_enabled_denied_partial_mitigations(&mut self) -> LazyArray<DeniedPartialMitigation> {
        empty_proc_macro!(self);
        let tcx = self.tcx;
        self.lazy_array(tcx.sess.gather_enabled_denied_partial_mitigations())
    }

    fn encode_lib_features(&mut self) -> LazyArray<(Symbol, FeatureStability)> {
        empty_proc_macro!(self);
        let tcx = self.tcx;
        let lib_features = tcx.lib_features(LOCAL_CRATE);
        self.lazy_array(lib_features.to_sorted_vec())
    }

    fn encode_stability_implications(&mut self) -> LazyArray<(Symbol, Symbol)> {
        empty_proc_macro!(self);
        let tcx = self.tcx;
        let implications = tcx.stability_implications(LOCAL_CRATE);
        let sorted = implications.to_sorted_stable_ord();
        self.lazy_array(sorted.into_iter().map(|(k, v)| (*k, *v)))
    }

    fn encode_canonical_symbols(&mut self) -> LazyArray<(Symbol, LocalDefId)> {
        empty_proc_macro!(self);
        let tcx = self.tcx;
        let canonical_symbols = &tcx.canonical_symbols(LOCAL_CRATE);
        self.lazy_array(canonical_symbols.iter().map(|cs| (cs.symbol, cs.def_id.expect_local())))
    }

    fn encode_diagnostic_items(&mut self) -> LazyArray<(Symbol, LocalDefId)> {
        empty_proc_macro!(self);
        let tcx = self.tcx;
        let diagnostic_items = &tcx.diagnostic_items(LOCAL_CRATE).name_to_id;
        self.lazy_array(
            diagnostic_items.iter().map(|(&name, def_id)| (name, def_id.expect_local())),
        )
    }

    fn encode_fake_doc_items(&mut self) -> LazyArray<LocalDefId> {
        empty_proc_macro!(self);
        let tcx = self.tcx;
        let fake_doc_items = &tcx.fake_doc_items(LOCAL_CRATE);
        self.lazy_array(fake_doc_items.iter().map(|cs| cs.expect_local()))
    }

    fn encode_lang_items(&mut self) -> LazyArray<(LocalDefId, LangItem)> {
        empty_proc_macro!(self);
        let lang_items = self.tcx.lang_items().iter();
        self.lazy_array(
            lang_items
                .filter_map(|(lang_item, def_id)| def_id.as_local().map(|id| (id, lang_item))),
        )
    }

    fn encode_lang_items_missing(&mut self) -> LazyArray<LangItem> {
        empty_proc_macro!(self);
        let tcx = self.tcx;
        self.lazy_array(&tcx.lang_items().missing)
    }

    fn encode_stripped_cfg_items(&mut self) -> LazyArray<StrippedCfgItem<LocalDefId>> {
        self.lazy_array(
            self.tcx
                .stripped_cfg_items(LOCAL_CRATE)
                .into_iter()
                .map(|item| item.clone().map_scope_id(|def_id| def_id.expect_local())),
        )
    }

    fn encode_traits(&mut self) -> LazyArray<LocalDefId> {
        empty_proc_macro!(self);
        self.lazy_array(self.tcx.traits(LOCAL_CRATE).iter().map(|def_id| def_id.expect_local()))
    }

    /// Encodes an index, mapping each trait to its (local) implementations.
    #[instrument(level = "debug", skip(self))]
    fn encode_info_for_trait_impl(&mut self, def_id: LocalDefId) {
        let tcx = self.tcx;
        let header = tcx.impl_trait_header(def_id);
        self.table_writer().impl_trait_header(def_id, header);
        self.table_writer().impl_is_fully_generic_for_reflection(
            def_id,
            tcx.impl_is_fully_generic_for_reflection(def_id),
        );
        self.table_writer().defaultness(def_id, tcx.defaultness(def_id));

        let trait_id = header.trait_ref.instantiate_identity().skip_norm_wip().def_id;
        let trait_def = tcx.trait_def(trait_id);
        if let Ok(mut an) = trait_def.ancestors(tcx, def_id.to_def_id())
            && let Some(specialization_graph::Node::Impl(parent)) = an.nth(1)
        {
            let parent = RemappedRawDefId::create(parent, &self.local_defs_remapping);
            self.table_writer().impl_parent(def_id, parent);
        }

        // if this is an impl of `CoerceUnsized`, create its
        // "unsized info", else just store None
        if tcx.is_lang_item(trait_id, LangItem::CoerceUnsized) {
            let coerce_unsized_info = tcx.coerce_unsized_info(def_id).unwrap();
            self.table_writer().coerce_unsized_info(def_id, coerce_unsized_info);
        }
    }

    fn encode_impls(&mut self) -> LazyArray<TraitImpls> {
        empty_proc_macro!(self);
        let tcx = self.tcx;
        let mut trait_impls: FxIndexMap<DefId, Vec<(LocalDefId, Option<SimplifiedType>)>> =
            FxIndexMap::default();

        for id in tcx.hir_free_items() {
            let DefKind::Impl { of_trait } = tcx.def_kind(id.owner_id) else {
                continue;
            };
            let local_id = id.owner_id.def_id;

            if of_trait {
                let header = tcx.impl_trait_header(local_id);
                let trait_ref = header.trait_ref.instantiate_identity().skip_norm_wip();
                let simplified_self_ty = fast_reject::simplify_type(
                    tcx,
                    trait_ref.self_ty(),
                    TreatParams::InstantiateWithInfer,
                );
                trait_impls
                    .entry(trait_ref.def_id)
                    .or_default()
                    .push((local_id, simplified_self_ty));
            }
        }

        let trait_impls: Vec<_> = trait_impls
            .into_iter()
            .map(|(trait_def_id, impls)| TraitImpls {
                trait_id: RemappedRawDefId::create(trait_def_id, &self.local_defs_remapping),
                impls: self.lazy_array(&impls),
            })
            .collect();

        self.lazy_array(&trait_impls)
    }

    #[instrument(level = "debug", skip(self))]
    fn encode_incoherent_impls(&mut self) -> LazyArray<IncoherentImpls> {
        empty_proc_macro!(self);
        let tcx = self.tcx;

        let all_impls: Vec<_> = tcx
            .crate_inherent_impls(())
            .0
            .incoherent_impls
            .iter()
            .map(|(&simp, impls)| IncoherentImpls {
                self_ty: self.lazy(simp),
                impls: self.lazy_array(impls.iter().map(|def_id| *def_id)),
            })
            .collect();

        self.lazy_array(&all_impls)
    }

    fn encode_exportable_items(&mut self) -> LazyArray<LocalDefId> {
        empty_proc_macro!(self);
        self.lazy_array(
            self.tcx.exportable_items(LOCAL_CRATE).iter().map(|def_id| def_id.expect_local()),
        )
    }

    fn encode_stable_order_of_exportable_impls(&mut self) -> LazyArray<(LocalDefId, usize)> {
        empty_proc_macro!(self);
        let stable_order_of_exportable_impls =
            self.tcx.stable_order_of_exportable_impls(LOCAL_CRATE);
        self.lazy_array(
            stable_order_of_exportable_impls
                .iter()
                .map(|(def_id, idx)| (def_id.expect_local(), *idx)),
        )
    }

    // Encodes all symbols exported from this crate into the metadata.
    //
    // This pass is seeded off the reachability list calculated in the
    // middle::reachable module but filters out items that either don't have a
    // symbol associated with them (they weren't translated) or if they're an FFI
    // definition (as that's not defined in this crate).
    fn encode_exported_symbols(
        &mut self,
        exported_symbols: &[(ExportedSymbol<'tcx>, SymbolExportInfo)],
    ) -> LazyArray<(ExportedSymbol<'static>, SymbolExportInfo)> {
        empty_proc_macro!(self);

        self.lazy_array(exported_symbols.iter().cloned())
    }

    fn encode_exported_generic_symbols(
        &mut self,
    ) -> LazyArray<(ExportedSymbol<'static>, SymbolExportInfo)> {
        empty_proc_macro!(self);
        let tcx = self.tcx;
        if !exports_by_key(tcx) {
            return self.encode_exported_symbols(tcx.exported_generic_symbols(LOCAL_CRATE));
        }
        let keys = tcx.exported_generic_keys(());
        if rustc_data_structures::incr_experiments::verify() {
            verify_exported_generic_keys(tcx, keys);
        }
        // They are in a link table instead.
        self.link_exports(keys);
        LazyArray::default()
    }

    /// The hash that other crates get for the value of `exported_generic_symbols`.
    fn exported_generic_symbols_hash(&self) -> Fingerprint {
        let tcx = self.tcx;
        let hash = |symbols: &[(ExportedSymbol<'tcx>, SymbolExportInfo)]| {
            tcx.with_stable_hashing_context(|mut hcx| {
                rustc_middle::dep_graph::hash_result(&mut hcx, &symbols)
            })
        };
        if self.is_proc_macro {
            return hash(&[]);
        }
        if !exports_by_key(tcx) {
            return hash(tcx.exported_generic_symbols(LOCAL_CRATE));
        }
        // They are decoded from the export table, which is ordered by key, and each is decoded
        // from its mono item.
        tcx.dep_graph.with_ignore(|| {
            let keys = tcx.exported_generic_keys(());
            let items = &tcx.mono_item_graph(()).items;
            let node_of: FxHashMap<Fingerprint, u32> =
                items.keys().iter().enumerate().map(|(node, &key)| (key, node as u32)).collect();
            let symbols: Vec<_> =
                keys.iter().map(|key| items.get(node_of[key]).exported_generic_symbol()).collect();
            hash(&symbols)
        })
    }

    fn encode_dylib_dependency_formats(&mut self) -> LazyArray<Option<LinkagePreference>> {
        empty_proc_macro!(self);
        let formats = self.tcx.dependency_formats(());
        if let Some(arr) = formats.get(&CrateType::Dylib) {
            return self.lazy_array(arr.iter().skip(1 /* skip LOCAL_CRATE */).map(
                |slot| match *slot {
                    Linkage::NotLinked | Linkage::IncludedFromDylib => None,

                    Linkage::Dynamic => Some(LinkagePreference::RequireDynamic),
                    Linkage::Static => Some(LinkagePreference::RequireStatic),
                },
            ));
        }
        LazyArray::default()
    }
}

/// Used to prefetch queries which will be needed later by metadata encoding.
/// Only a subset of the queries are actually prefetched to keep this code smaller.
/// Whether exported generic symbols are encoded by the key of their mono item, so that the symbols
/// of the previous session don't have to be looked at.
fn exports_by_key(tcx: TyCtxt<'_>) -> bool {
    link::enabled()
        && tcx.mono_incr_enabled()
        && tcx.sess.opts.output_types.should_codegen()
        && tcx.sess.opts.unstable_opts.offload.is_empty()
}

fn verify_exported_generic_keys(tcx: TyCtxt<'_>, keys: &[Fingerprint]) {
    tcx.dep_graph.with_ignore(|| {
        let keys: FxIndexSet<_> = keys.iter().copied().collect();
        let items = &tcx.mono_item_graph(()).items;
        let mut symbols: Vec<_> = (0..items.len() as u32)
            .filter(|&node| keys.contains(&items.key(node)))
            .map(|node| format!("{:?}", items.get(node).exported_generic_symbol()))
            .collect();
        let expected = tcx.exported_generic_symbols(LOCAL_CRATE);
        let mut expected: Vec<_> = expected.iter().map(|symbol| format!("{symbol:?}")).collect();
        symbols.sort_unstable();
        expected.sort_unstable();
        assert!(symbols == expected, "the exported generic symbols differ");
        eprintln!("mono graph: {} exported generic symbols verified", symbols.len());
    })
}

fn prefetch_mir(tcx: TyCtxt<'_>) {
    if !tcx.sess.opts.output_types.should_codegen() {
        // We won't emit MIR, so don't prefetch it.
        return;
    }

    par_for_each_in(tcx.mir_keys(()).as_slice(), |&def_id| {
        if tcx.is_trivial_const(def_id) {
            return;
        }
        let (encode_const, encode_opt) = should_encode_mir(tcx, def_id);

        if encode_const {
            tcx.ensure_done().mir_for_ctfe(def_id);
        }
        if encode_opt {
            tcx.ensure_done().optimized_mir(def_id);
        }
        if encode_opt || encode_const {
            tcx.ensure_done().promoted_mir(def_id);
        }
    })
}

// NOTE(eddyb) The following comment was preserved for posterity, even
// though it's no longer relevant as EBML (which uses nested & tagged
// "documents") was replaced with a scheme that can't go out of bounds.
//
// And here we run into yet another obscure archive bug: in which metadata
// loaded from archives may have trailing garbage bytes. Awhile back one of
// our tests was failing sporadically on the macOS 64-bit builders (both nopt
// and opt) by having ebml generate an out-of-bounds panic when looking at
// metadata.
//
// Upon investigation it turned out that the metadata file inside of an rlib
// (and ar archive) was being corrupted. Some compilations would generate a
// metadata file which would end in a few extra bytes, while other
// compilations would not have these extra bytes appended to the end. These
// extra bytes were interpreted by ebml as an extra tag, so they ended up
// being interpreted causing the out-of-bounds.
//
// The root cause of why these extra bytes were appearing was never
// discovered, and in the meantime the solution we're employing is to insert
// the length of the metadata to the start of the metadata. Later on this
// will allow us to slice the metadata to the precise length that we just
// generated regardless of trailing bytes that end up in it.

pub struct EncodedMetadata {
    // The declaration order matters because `full_metadata` should be dropped
    // before `_temp_dir`.
    full_metadata: Option<Mmap>,
    // This is an optional stub metadata containing only the crate header.
    // The header should be very small, so we load it directly into memory.
    stub_metadata: Option<Vec<u8>>,
    // The path containing the metadata, to record as work product.
    path: Option<Box<Path>>,
    // We need to carry TempDir to avoid deleting the temporary
    // directory while accessing the Mmap.
    _temp_dir: Option<TempDir>,
}

impl EncodedMetadata {
    #[inline]
    pub fn from_path(
        path: PathBuf,
        stub_path: Option<PathBuf>,
        temp_dir: Option<TempDir>,
    ) -> std::io::Result<Self> {
        let file = std::fs::File::open(&path)?;
        let file_metadata = file.metadata()?;
        if file_metadata.len() == 0 {
            return Ok(Self {
                full_metadata: None,
                stub_metadata: None,
                path: None,
                _temp_dir: None,
            });
        }
        let full_mmap = unsafe { Some(Mmap::map(file)?) };

        let stub =
            if let Some(stub_path) = stub_path { Some(std::fs::read(stub_path)?) } else { None };

        Ok(Self {
            full_metadata: full_mmap,
            stub_metadata: stub,
            path: Some(path.into()),
            _temp_dir: temp_dir,
        })
    }

    #[inline]
    pub fn full(&self) -> &[u8] {
        &self.full_metadata.as_deref().unwrap_or_default()
    }

    #[inline]
    pub fn stub_or_full(&self) -> &[u8] {
        self.stub_metadata.as_deref().unwrap_or(self.full())
    }

    #[inline]
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }
}

impl<S: Encoder> Encodable<S> for EncodedMetadata {
    fn encode(&self, s: &mut S) {
        self.stub_metadata.encode(s);

        let slice = self.full();
        slice.encode(s)
    }
}

impl<D: Decoder> Decodable<D> for EncodedMetadata {
    fn decode(d: &mut D) -> Self {
        let stub = <Option<Vec<u8>>>::decode(d);

        let len = d.read_usize();
        let full_metadata = if len > 0 {
            let mut mmap = MmapMut::map_anon(len).unwrap();
            mmap.copy_from_slice(d.read_raw_bytes(len));
            Some(mmap.make_read_only().unwrap())
        } else {
            None
        };

        Self { full_metadata, stub_metadata: stub, path: None, _temp_dir: None }
    }
}

#[instrument(level = "trace", skip(tcx))]
pub fn encode_metadata(tcx: TyCtxt<'_>, path: &Path, ref_path: Option<&Path>) {
    // Since encoding metadata is not in a query, and nothing is cached,
    // there's no need to do dep-graph tracking for any of it.
    tcx.dep_graph.assert_ignored();

    let _prof_timer = tcx.prof.verbose_generic_activity("generate_crate_metadata");

    let dep_node = tcx.metadata_dep_node();
    let mut phases = Phases::start();
    if tcx.dep_graph.push_active() {
        // The blocks of all functions depend on this through `is_unreachable_local_definition`.
        // It has to be decided now, otherwise all of them are suspects.
        tcx.ensure_ok().reachable_set(());
        phases.done("decide `reachable_set`");
    }
    tcx.dep_graph.push_refine(tcx);

    // If the metadata dep-node is green, try to reuse the saved work product.
    if let Some(incr_comp_session) = tcx.incr_comp_session
        && let Some(old_incr_comp_session_dir) = &incr_comp_session.old_session_directory
        && let work_product_id =
            WorkProductId::from_cgu_name(WorkProduct::METADATA_WORKPRODUCT_CGU_NAME)
        && let Some(work_product) = tcx.dep_graph.previous_work_product(&work_product_id)
        && tcx.dep_graph.try_mark_green(tcx, &dep_node).is_some()
    {
        let saved_path = &work_product.saved_files[OutputType::Metadata.extension()];
        let source_file_in_incr_dir = &old_incr_comp_session_dir.join(saved_path);
        debug!("copying preexisting metadata from {source_file_in_incr_dir:?} to {path:?}");
        match rustc_fs_util::link_or_copy(
            &source_file_in_incr_dir,
            path,
            true, // allow_overwrite
        ) {
            Ok(_) => {}
            Err(err) => tcx.dcx().emit_fatal(FailCreateFileEncoder { err }),
        };

        let side_file = old_incr_comp_session_dir.join(link::SIDE_FILE_NAME);
        if side_file.exists() {
            let new = incr_comp_session.new_session_directory.join(link::SIDE_FILE_NAME);
            if let Err(err) = rustc_fs_util::link_or_copy(&side_file, &new, true) {
                tcx.dcx().emit_fatal(FailWriteFile { path: &new, err });
            }
        }

        // Read the SVH from the old metadata header.
        let file = std::fs::File::open(&source_file_in_incr_dir).unwrap();
        let mmap = unsafe { Mmap::map(file) }.unwrap();
        let owned = slice_owned(mmap, Deref::deref);
        let blob = MetadataBlob::new(owned);
        let hash = blob.expect("file already created").get_crate_hash();
        tcx.untracked().local_crate_hash.set(hash).expect("local_crate_hash set twice");

        // Generate the metadata stub manually, as that is a small file compared to full metadata.
        if let Some(ref_path) = ref_path {
            let _prof_timer = tcx.prof.verbose_generic_activity("generate_crate_metadata_stub");

            with_encode_metadata_header(tcx, ref_path, |ecx| {
                let header: LazyValue<CrateHeader> = ecx.lazy(CrateHeader {
                    name: tcx.crate_name(LOCAL_CRATE),
                    triple: tcx.sess.opts.target_triple.clone(),
                    is_proc_macro_crate: false,
                    is_stub: true,
                });
                (header.position.get(), 0)
            })
        }

        return;
    };

    if tcx.sess.opts.jobs.frontend.is_parallel() {
        // Prefetch some queries used by metadata encoding.
        // This is not necessary for correctness, but is only done for performance reasons.
        // It can be removed if it turns out to cause trouble or be detrimental to performance.
        par_join(
            || prefetch_mir(tcx),
            || {
                let _ = tcx.exported_non_generic_symbols(LOCAL_CRATE);
                if exports_by_key(tcx) {
                    let _ = tcx.exported_generic_keys(());
                } else {
                    let _ = tcx.exported_generic_symbols(LOCAL_CRATE);
                }
            },
        );
    }

    // Perform metadata encoding inside a task, so the dep-graph can check if any encoded
    // information changes, and maybe reuse the work product.
    tcx.dep_graph.with_task(
        dep_node,
        tcx,
        || {
            with_encode_metadata_header(tcx, path, |ecx| {
                if link::enabled() {
                    ecx.links = Some(link::Links::new(&mut ecx.opaque));
                }
                // Encode all the entries and extra information in the crate,
                // culminating in the `CrateRoot` which points to all of it.
                let (root, unhashed) = ecx.encode_crate_root();

                // Flush buffer to ensure backing file has the correct size.
                ecx.opaque.flush();
                // Record metadata size for self-profiling
                tcx.prof.artifact_size(
                    "crate_metadata",
                    "crate_metadata",
                    ecx.opaque.file().metadata().unwrap().len(),
                );

                (root.position.get(), unhashed.position.get())
            })
        },
        None,
    );

    // Generate the metadata stub manually, as that is a small file compared to full metadata.
    if let Some(ref_path) = ref_path {
        let _prof_timer = tcx.prof.verbose_generic_activity("generate_crate_metadata_stub");

        with_encode_metadata_header(tcx, ref_path, |ecx| {
            let header: LazyValue<CrateHeader> = ecx.lazy(CrateHeader {
                name: tcx.crate_name(LOCAL_CRATE),
                triple: tcx.sess.opts.target_triple.clone(),
                is_proc_macro_crate: false,
                is_stub: true,
            });
            (header.position.get(), 0)
        })
    }
    phases.done("other");
}

fn upstream_crates(tcx: TyCtxt<'_>) -> Vec<(StableCrateId, Svh)> {
    let mut upstream_crates: Vec<_> = tcx
        .crates(())
        .iter()
        .map(|&cnum| {
            let stable_crate_id = tcx.stable_crate_id(cnum);
            let hash = tcx.crate_hash(cnum);
            (stable_crate_id, hash)
        })
        .collect();
    upstream_crates.sort_unstable_by_key(|&(stable_crate_id, _)| stable_crate_id);
    upstream_crates
}

fn with_encode_metadata_header(
    tcx: TyCtxt<'_>,
    path: &Path,
    f: impl FnOnce(&mut EncodeContext<'_>) -> (usize, usize),
) {
    // By default the crate hash (SVH) is computed from the bytes of the encoded metadata,
    // Under `-Z metadata-crate-hash=no` the SVH comes from the legacy `crate_hash` query instead
    // and this hasher is never consulted, so we skip seeding it and feeding metadata bytes into it.
    let metadata_crate_hash = tcx.sess.opts.unstable_opts.metadata_crate_hash;
    // The SVH is an XXH3-128 digest of the encoded metadata bytes. XXH3 is a fast, non-cryptographic
    // hash; that is sufficient here because the SVH is only a change detector, is never keyed
    // secretly (it must be reproducible), and compiling a crate already runs its build scripts and
    // proc-macros, so the crate author is trusted regardless.
    let metadata_hasher = Arc::new(Mutex::new(XxHash3_128::new()));
    if metadata_crate_hash {
        // Fold in inputs that are not part of the encoded metadata bytes, reduced to a single
        // fingerprint via the stable hasher and then mixed into the byte digest.
        let mut phases = Phases::start();
        let hir_body_hash = compute_hir_hash(tcx);
        let upstream_crates = upstream_crates(tcx);
        phases.done("other: hash of the HIR");
        let supplement: Fingerprint = tcx.with_stable_hashing_context(|mut hcx| {
            let mut hasher = StableHasher::new();
            // Add dep_tracking_hash to ensure the SVH changes when any tracked flag changes.
            tcx.sess.opts.dep_tracking_hash(true).stable_hash(&mut hcx, &mut hasher);
            // Add HIR hash for untracked elements, e.g. DefKind::GlobalAsm.
            hir_body_hash.stable_hash(&mut hcx, &mut hasher);
            // Ensure that all dependencies are included in the hash.
            upstream_crates.stable_hash(&mut hcx, &mut hasher);

            hasher.finish()
        });
        metadata_hasher.lock().unwrap().write(&supplement.to_le_bytes());
    }

    let mut encoder = if metadata_crate_hash {
        // Feed every flushed byte into `metadata_hasher` so the SVH covers the entire encoded metadata.
        let metadata_hasher = Arc::clone(&metadata_hasher);
        let flush_strategy = move |bytes: &[u8]| metadata_hasher.lock().unwrap().write(bytes);
        FileEncoder::with_flush_strategy(path, Box::new(flush_strategy))
    } else {
        FileEncoder::new(path)
    }
    .unwrap_or_else(|err| tcx.dcx().emit_fatal(FailCreateFileEncoder { err }));
    encoder.emit_raw_bytes(METADATA_HEADER);

    // Will be filled with the root position after encoding everything.
    encoder.emit_raw_bytes(&0u64.to_le_bytes());

    // Same with unhashed_position.
    encoder.emit_raw_bytes(&0u64.to_le_bytes());

    // Same with the position of the link tables.
    encoder.emit_raw_bytes(&0u64.to_le_bytes());

    // Same with crate_hash.
    encoder.emit_raw_bytes(&Fingerprint::ZERO.to_le_bytes());

    let source_map_files = tcx.sess.source_map().files();
    let source_file_cache = (Arc::clone(&source_map_files[0]), 0);
    let required_source_files = Some(FxIndexSet::default());
    drop(source_map_files);

    let mut ecx = EncodeContext {
        opaque: encoder,
        metadata_hasher: Arc::clone(&metadata_hasher),
        tcx,
        feat: tcx.features(),
        tables: Default::default(),
        lazy_state: LazyState::NoNode,
        span_shorthands: Default::default(),
        type_shorthands: Default::default(),
        predicate_shorthands: Default::default(),
        source_file_cache,
        interpret_allocs: Default::default(),
        required_source_files,
        span_parents: Default::default(),
        is_proc_macro: tcx.crate_types().contains(&CrateType::ProcMacro),
        hygiene_ctxt: Default::default(),
        symbol_index_table: Default::default(),
        local_defs_remapping: Default::default(),
        syntax_context_remapping: Default::default(),
        local_expn_id_remapping: Default::default(),
        links: None,
        link_pos: 0,
        side_file: None,
    };

    // Encode the rustc version string in a predictable location.
    rustc_version(tcx.sess.cfg_version).encode(&mut ecx);

    let (root_position, unhashed_position) = f(&mut ecx);

    // Make sure we report any errors from writing to the file.
    // If we forget this, compilation can succeed with an incomplete rmeta file,
    // causing an ICE when the rmeta file is read by another compilation.
    if let Err((path, err)) = ecx.opaque.finish() {
        tcx.dcx().emit_fatal(FailWriteFile { path: &path, err });
    }

    let link_pos = ecx.link_pos;
    let mut file = ecx.opaque.file();
    // We will return to this position after writing the root position and crate hash.
    let pos_before_seek = file.stream_position().unwrap();

    if let Err(err) = encode_root_position(file, root_position) {
        tcx.dcx().emit_fatal(FailWriteFile { path: ecx.opaque.path(), err });
    }

    if let Err(err) = encode_unhashed_position(file, unhashed_position) {
        tcx.dcx().emit_fatal(FailWriteFile { path: ecx.opaque.path(), err });
    }

    if let Err(err) = encode_link_position(file, link_pos) {
        tcx.dcx().emit_fatal(FailWriteFile { path: ecx.opaque.path(), err });
    }

    let hash = tcx
        .untracked()
        .local_crate_hash
        .get()
        .copied()
        .expect("local_crate_hash set during encoding");
    if let Err(err) = encode_crate_hash(file, hash) {
        tcx.dcx().emit_fatal(FailWriteFile { path: ecx.opaque.path(), err });
    }
    if let Some(side_file) = ecx.side_file.take()
        && let Some(session) = tcx.incr_comp_session
    {
        let path = session.new_session_directory.join(link::SIDE_FILE_NAME);
        if let Err(err) = side_file.write(&path, hash.as_fingerprint()) {
            tcx.dcx().emit_fatal(FailWriteFile { path: &path, err });
        }
    }

    if let Err(err) = file.seek(SeekFrom::Start(pos_before_seek)) {
        tcx.dcx().emit_fatal(FailWriteFile { path: ecx.opaque.path(), err });
    }
}

fn encode_root_position(mut file: &File, pos: usize) -> Result<(), std::io::Error> {
    file.seek(SeekFrom::Start(ROOT_POS_OFFSET as u64))?;
    file.write_all(&pos.to_le_bytes())?;
    Ok(())
}

fn encode_unhashed_position(mut file: &File, pos: usize) -> Result<(), std::io::Error> {
    file.seek(SeekFrom::Start(UNHASHED_POS_OFFSET as u64))?;
    file.write_all(&pos.to_le_bytes())?;
    Ok(())
}

fn encode_link_position(mut file: &File, pos: usize) -> Result<(), std::io::Error> {
    file.seek(SeekFrom::Start(LINK_POS_OFFSET as u64))?;
    file.write_all(&pos.to_le_bytes())?;
    Ok(())
}

fn encode_crate_hash(mut file: &File, hash: Svh) -> Result<(), std::io::Error> {
    file.seek(SeekFrom::Start(CRATE_HASH_OFFSET as u64))?;
    file.write_all(&hash.as_fingerprint().to_le_bytes())?;
    Ok(())
}

pub(crate) fn provide(providers: &mut Providers) {
    *providers = Providers {
        doc_link_resolutions: |tcx, def_id| {
            tcx.resolutions(())
                .doc_link_resolutions
                .get(&def_id)
                .unwrap_or_else(|| span_bug!(tcx.def_span(def_id), "no resolutions for a doc link"))
        },
        doc_link_traits_in_scope: |tcx, def_id| {
            tcx.resolutions(()).doc_link_traits_in_scope.get(&def_id).unwrap_or_else(|| {
                span_bug!(tcx.def_span(def_id), "no traits in scope for a doc link")
            })
        },

        ..*providers
    }
}

/// Build a textual representation of an unevaluated constant expression.
///
/// If the const expression is too complex, an underscore `_` is returned.
/// For const arguments, it's `{ _ }` to be precise.
/// This means that the output is not necessarily valid Rust code.
///
/// Currently, only
///
/// * literals (optionally with a leading `-`)
/// * unit `()`
/// * blocks (`{ … }`) around simple expressions and
/// * paths without arguments
///
/// are considered simple enough. Simple blocks are included since they are
/// necessary to disambiguate unit from the unit type.
/// This list might get extended in the future.
///
/// Without this censoring, in a lot of cases the output would get too large
/// and verbose. Consider `match` expressions, blocks and deeply nested ADTs.
/// Further, private and `doc(hidden)` fields of structs would get leaked
/// since HIR datatypes like the `body` parameter do not contain enough
/// semantic information for this function to be able to hide them –
/// at least not without significant performance overhead.
///
/// Whenever possible, prefer to evaluate the constant first and try to
/// use a different method for pretty-printing. Ideally this function
/// should only ever be used as a fallback.
pub fn rendered_const<'tcx>(tcx: TyCtxt<'tcx>, body: &hir::Body<'_>, def_id: LocalDefId) -> String {
    let value = body.value;

    #[derive(PartialEq, Eq)]
    enum Classification {
        Literal,
        Simple,
        Complex,
    }

    use Classification::*;

    fn classify(expr: &hir::Expr<'_>) -> Classification {
        match &expr.kind {
            hir::ExprKind::Unary(hir::UnOp::Neg, expr) => {
                if matches!(expr.kind, hir::ExprKind::Lit(_)) { Literal } else { Complex }
            }
            hir::ExprKind::Lit(_) => Literal,
            hir::ExprKind::Tup([]) => Simple,
            hir::ExprKind::Block(hir::Block { stmts: [], expr: Some(expr), .. }, _) => {
                if classify(expr) == Complex { Complex } else { Simple }
            }
            // Paths with a self-type or arguments are too “complex” following our measure since
            // they may leak private fields of structs (with feature `adt_const_params`).
            // Consider: `<Self as Trait<{ Struct { private: () } }>>::CONSTANT`.
            // Paths without arguments are definitely harmless though.
            hir::ExprKind::Path(hir::QPath::Resolved(_, hir::Path { segments, .. })) => {
                if segments.iter().all(|segment| segment.args.is_none()) { Simple } else { Complex }
            }
            // FIXME: Claiming that those kinds of QPaths are simple is probably not true if the Ty
            //        contains const arguments. Is there a *concise* way to check for this?
            hir::ExprKind::Path(hir::QPath::TypeRelative(..)) => Simple,
            _ => Complex,
        }
    }

    // For non-macro literals, we avoid invoking the pretty-printer and use the source snippet
    // instead to preserve certain stylistic choices the user likely made for the sake of
    // legibility, like:
    //
    // * hexadecimal notation
    // * underscores
    // * character escapes
    //
    // However, for certain literal-producing macros (i.e. `include_bytes`),
    // emitting a source snippet is clearer.
    //
    // FIXME: This passes through `-/*spacer*/0` verbatim.
    fn use_snippet_for_literal(tcx: TyCtxt<'_>, expr: &hir::Expr<'_>) -> bool {
        if !expr.span.from_expansion() {
            return true;
        }
        let Some(def_id) = expr.span.ctxt().outer_expn_data().macro_def_id else {
            return false;
        };
        if tcx.is_diagnostic_item(sym::include_bytes_macro, def_id)
            && let hir::ExprKind::Lit(lit) = expr.kind
            && let ast::LitKind::ByteStr(bytes, _) = lit.node
            && let bytes = bytes.as_byte_str()
            && (bytes.len() > 64 || str::from_utf8(bytes).is_err())
        {
            true
        } else {
            false
        }
    }

    match classify(value) {
        Literal
            if use_snippet_for_literal(tcx, value)
                && let Ok(snippet) = tcx.sess.source_map().span_to_snippet(value.span) =>
        {
            snippet
        }

        // Otherwise we prefer pretty-printing to get rid of extraneous whitespace, comments and
        // other formatting artifacts.
        Literal | Simple => id_to_string(&tcx, body.id().hir_id),

        // FIXME: Omit the curly braces if the enclosing expression is an array literal
        //        with a repeated element (an `ExprKind::Repeat`) as in such case it
        //        would not actually need any disambiguation.
        Complex => {
            if tcx.def_kind(def_id) == DefKind::AnonConst {
                "{ _ }".to_owned()
            } else {
                "_".to_owned()
            }
        }
    }
}
