//! Machinery for hygienic macros.
//!
//! Inspired by Matthew Flatt et al., “Macros That Work Together: Compile-Time Bindings, Partial
//! Expansion, and Definition Contexts,” *Journal of Functional Programming* 22, no. 2
//! (March 1, 2012): 181–216, <https://doi.org/10.1017/S0956796812000093>.

// Hygiene data is stored in a global variable and accessed via TLS, which
// means that accesses are somewhat expensive. (`HygieneData::with`
// encapsulates a single access.) Therefore, on hot code paths it is worth
// ensuring that multiple HygieneData accesses are combined into a single
// `HygieneData::with`.
//
// This explains why `HygieneData`, `SyntaxContext` and `ExpnId` have interfaces
// with a certain amount of redundancy in them. For example,
// `SyntaxContext::outer_expn_data` combines `SyntaxContext::outer` and
// `ExpnId::expn_data` so that two `HygieneData` accesses can be performed within
// a single `HygieneData::with` call.
//
// It also explains why many functions appear in `HygieneData` and again in
// `SyntaxContext` or `ExpnId`. For example, `HygieneData::outer` and
// `SyntaxContext::outer` do the same thing, but the former is for use within a
// `HygieneData::with` call while the latter is for use outside such a call.
// When modifying this file it is important to understand this distinction,
// because getting it wrong can lead to nested `HygieneData::with` calls that
// trigger runtime aborts. (Fortunately these are obvious and easy to fix.)

use std::cell::RefCell;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::sync::Arc;
use std::{fmt, iter, mem};

use rustc_data_structures::fingerprint::Fingerprint;
use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_data_structures::stable_hash::{
    StableHash, StableHashCtxt, StableHasher, ToStableHashKey,
};
use rustc_data_structures::sync::Lock;
use rustc_data_structures::unhash::UnhashMap;
use rustc_hashes::Hash64;
use rustc_index::IndexVec;
use rustc_macros::{Decodable, Encodable, StableHash};
use rustc_serialize::{ContextOrd, Decodable, Decoder, Encodable};
use tracing::{debug, trace};

use crate::def_id::{CRATE_DEF_ID, CrateNum, DefId, LOCAL_CRATE, LocalDefId, ModId, StableCrateId};
use crate::edition::Edition;
use crate::source_map::SourceMap;
use crate::symbol::{Symbol, kw, sym};
use crate::{BytePos, DUMMY_SP, Span, SpanDecoder, SpanEncoder, SpanParent, with_session_globals};

rustc_index::newtype_index! {
    /// A `SyntaxContext` represents a chain of pairs `(ExpnId, Transparency)` named "marks".
    ///
    /// See <https://rustc-dev-guide.rust-lang.org/macro-expansion.html> for more explanation.
    #[max = 0x1FFF_FFFF] // `u32::MAX` >> 3, as `SyntaxContext` should be fit in 29 bits (see `span_encoding`).
    #[debug_format = "#{}"]
    #[default]
    pub struct SyntaxContext {}
}

// To ensure correctness of incremental compilation,
// `SyntaxContext` must not implement `Ord` or `PartialOrd`.
// See https://github.com/rust-lang/rust/issues/90317.
impl !Ord for SyntaxContext {}
impl !PartialOrd for SyntaxContext {}

/// If this part of two syntax contexts is equal, then the whole syntax contexts should be equal.
/// The other fields are only for caching.
pub type SyntaxContextKey = (SyntaxContext, ExpnId, Transparency);

#[derive(Clone, Copy, Debug)]
struct SyntaxContextData {
    /// The last macro expansion in the chain.
    /// (Here we say the most deeply nested macro expansion is the "outermost" expansion.)
    outer_expn: ExpnId,
    /// Transparency of the last macro expansion
    outer_transparency: Transparency,
    parent: SyntaxContext,
    /// This context, but with all transparent and semi-opaque expansions filtered away.
    opaque: SyntaxContext,
    /// This context, but with all transparent expansions filtered away.
    opaque_and_semiopaque: SyntaxContext,
    /// Name of the crate to which `$crate` with this context would resolve.
    dollar_crate_name: Symbol,
    hash: Option<Fingerprint>,
}

impl SyntaxContextData {
    fn root() -> SyntaxContextData {
        SyntaxContextData {
            outer_expn: ExpnId::root(),
            outer_transparency: Transparency::Opaque,
            parent: SyntaxContext::root(),
            opaque: SyntaxContext::root(),
            opaque_and_semiopaque: SyntaxContext::root(),
            dollar_crate_name: kw::DollarCrate,
            hash: None,
        }
    }

    fn key(&self) -> SyntaxContextKey {
        (self.parent, self.outer_expn, self.outer_transparency)
    }
}

rustc_index::newtype_index! {
    /// A unique ID associated with a macro invocation and expansion.
    #[orderable]
    pub struct ExpnIndex {}
}

/// A unique ID associated with a macro invocation and expansion.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpnId {
    pub krate: CrateNum,
    pub local_id: ExpnIndex,
}

impl fmt::Debug for ExpnId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Generate crate_::{{expn_}}.
        write!(f, "{:?}::{{{{expn{}}}}}", self.krate, self.local_id.as_u32())
    }
}

rustc_index::newtype_index! {
    /// A unique ID associated with a macro invocation and expansion.
    #[debug_format = "expn{}"]
    #[default]
    pub struct LocalExpnId {}
}

// To ensure correctness of incremental compilation,
// `LocalExpnId` must not implement `Ord` or `PartialOrd`.
// See https://github.com/rust-lang/rust/issues/90317.
impl !Ord for LocalExpnId {}
impl !PartialOrd for LocalExpnId {}

/// A unique hash value associated to an expansion.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Encodable, Decodable, StableHash)]
pub struct ExpnHash(Fingerprint);

impl<E> ContextOrd<E> for ExpnHash {
    fn stable_cmp_with_context(_context: E) -> impl FnMut(&Self, &Self) -> std::cmp::Ordering {
        |h1, h2| h1.0.cmp(&h2.0)
    }
}

impl ExpnHash {
    pub fn from_fingerprint(hash: Fingerprint) -> ExpnHash {
        ExpnHash(hash)
    }

    pub fn as_fingerprint(self) -> Fingerprint {
        self.0
    }

    /// Returns the [StableCrateId] identifying the crate this [ExpnHash]
    /// originates from.
    #[inline]
    pub fn stable_crate_id(self) -> StableCrateId {
        StableCrateId(self.0.split().0)
    }

    /// Returns the crate-local part of the [ExpnHash].
    ///
    /// Used for assertions.
    #[inline]
    pub fn local_hash(self) -> Hash64 {
        self.0.split().1
    }

    #[inline]
    pub fn is_root(self) -> bool {
        self.0 == Fingerprint::ZERO
    }

    /// Builds a new [ExpnHash] with the given [StableCrateId] and
    /// `local_hash`, where `local_hash` must be unique within its crate.
    fn new(stable_crate_id: StableCrateId, local_hash: Hash64) -> ExpnHash {
        ExpnHash(Fingerprint::new(stable_crate_id.0, local_hash))
    }
}

/// A property of a macro expansion that determines how identifiers
/// produced by that expansion are resolved.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Hash, Debug, Encodable, Decodable)]
#[derive(StableHash)]
pub enum Transparency {
    /// Identifier produced by a transparent expansion is always resolved at call-site.
    /// Call-site spans in procedural macros, hygiene opt-out in `macro` should use this.
    Transparent,
    /// Identifier produced by a semi-opaque expansion may be resolved
    /// either at call-site or at definition-site.
    /// If it's a local variable, label or `$crate` then it's resolved at def-site.
    /// Otherwise it's resolved at call-site.
    /// `macro_rules` macros behave like this, built-in macros currently behave like this too,
    /// but that's an implementation detail.
    SemiOpaque,
    /// Identifier produced by an opaque expansion is always resolved at definition-site.
    /// Def-site spans in procedural macros, identifiers from `macro` by default use this.
    Opaque,
}

impl Transparency {
    pub fn fallback(macro_rules: bool) -> Self {
        if macro_rules { Transparency::SemiOpaque } else { Transparency::Opaque }
    }
}

impl LocalExpnId {
    /// The ID of the theoretical expansion that generates freshly parsed, unexpanded AST.
    pub const ROOT: LocalExpnId = LocalExpnId::ZERO;

    #[inline]
    fn from_raw(idx: ExpnIndex) -> LocalExpnId {
        LocalExpnId::from_u32(idx.as_u32())
    }

    #[inline]
    pub fn as_raw(self) -> ExpnIndex {
        ExpnIndex::from_u32(self.as_u32())
    }

    pub fn fresh_empty() -> LocalExpnId {
        HygieneData::with(|data| {
            let expn_id = data.local_expn_data.push(None);
            let _eid = data.local_expn_hashes.push(ExpnHash(Fingerprint::ZERO));
            debug_assert_eq!(expn_id, _eid);
            expn_id
        })
    }

    pub fn fresh(mut expn_data: ExpnData, hcx: impl StableHashCtxt) -> LocalExpnId {
        debug_assert_eq!(expn_data.parent.krate, LOCAL_CRATE);
        // Desugarings are created during lowering and know their HIR owner.
        let call_site_parent = match expn_data.kind {
            ExpnKind::Desugaring(_, owner) => Some(CallSiteBase::Def(owner)),
            _ => None,
        };
        let expn_hash = update_disambiguator(&mut expn_data, call_site_parent, hcx);
        HygieneData::with(|data| {
            let expn_id = data.local_expn_data.push(Some(expn_data));
            let _eid = data.local_expn_hashes.push(expn_hash);
            debug_assert_eq!(expn_id, _eid);
            data.set_call_site_base(expn_id, call_site_parent);
            let _old_id = data.expn_hash_to_expn_id.insert(expn_hash, expn_id.to_expn_id());
            debug_assert!(_old_id.is_none());
            expn_id
        })
    }

    #[inline]
    pub fn expn_data(self) -> ExpnData {
        self.to_expn_id().expn_data()
    }

    #[inline]
    pub fn to_expn_id(self) -> ExpnId {
        ExpnId { krate: LOCAL_CRATE, local_id: self.as_raw() }
    }

    #[inline]
    pub fn set_expn_data(self, expn_data: ExpnData, hcx: impl StableHashCtxt) {
        self.set_expn_data_with_call_site_parent(expn_data, None, hcx)
    }

    /// Like `set_expn_data`, but `call_site` is hashed relative to `call_site_parent`
    /// (the definition enclosing the macro call) instead of by absolute position, so the
    /// `ExpnHash` does not change when the enclosing definition moves.
    #[inline]
    pub fn set_expn_data_with_call_site_parent(
        self,
        mut expn_data: ExpnData,
        call_site_parent: Option<CallSiteBase>,
        hcx: impl StableHashCtxt,
    ) {
        debug_assert_eq!(expn_data.parent.krate, LOCAL_CRATE);
        let expn_hash = update_disambiguator(&mut expn_data, call_site_parent, hcx);
        HygieneData::with(|data| {
            let old_expn_data = &mut data.local_expn_data[self];
            assert!(old_expn_data.is_none(), "expansion data is reset for an expansion ID");
            *old_expn_data = Some(expn_data);
            debug_assert_eq!(data.local_expn_hashes[self].0, Fingerprint::ZERO);
            data.local_expn_hashes[self] = expn_hash;
            data.set_call_site_base(self, call_site_parent);
            let _old_id = data.expn_hash_to_expn_id.insert(expn_hash, self.to_expn_id());
            debug_assert!(_old_id.is_none());
        });
    }

    #[inline]
    pub fn is_descendant_of(self, ancestor: LocalExpnId) -> bool {
        self.to_expn_id().is_descendant_of(ancestor.to_expn_id())
    }

    /// Returns span for the macro which originally caused this expansion to happen.
    ///
    /// Stops backtracing at include! boundary.
    #[inline]
    pub fn expansion_cause(self) -> Option<Span> {
        self.to_expn_id().expansion_cause()
    }
}

/// What the call site of an expansion is hashed relative to, so that its `ExpnHash` does not
/// change when the code around it moves.
#[derive(Clone, Copy, Debug)]
pub enum CallSiteBase {
    /// The definition that encloses the macro call.
    Def(LocalDefId),
    /// The item that an attribute or derive is applied to. It has no definition yet when the
    /// expansion is created.
    Span(Span),
}

impl ExpnId {
    /// The ID of the theoretical expansion that generates freshly parsed, unexpanded AST.
    /// Invariant: we do not create any ExpnId with local_id == 0 and krate != 0.
    pub const fn root() -> ExpnId {
        ExpnId { krate: LOCAL_CRATE, local_id: ExpnIndex::ZERO }
    }

    #[inline]
    pub fn expn_hash(self) -> ExpnHash {
        HygieneData::with(|data| data.expn_hash(self))
    }

    #[inline]
    pub fn from_hash(hash: ExpnHash) -> Option<ExpnId> {
        HygieneData::with(|data| data.expn_hash_to_expn_id.get(&hash).copied())
    }

    #[inline]
    pub fn as_local(self) -> Option<LocalExpnId> {
        if self.krate == LOCAL_CRATE { Some(LocalExpnId::from_raw(self.local_id)) } else { None }
    }

    #[inline]
    #[track_caller]
    pub fn expect_local(self) -> LocalExpnId {
        self.as_local().unwrap()
    }

    #[inline]
    pub fn expn_data(self) -> ExpnData {
        HygieneData::with(|data| data.tracked_expn_data(self))
    }

    #[inline]
    pub fn is_descendant_of(self, ancestor: ExpnId) -> bool {
        // a few "fast path" cases to avoid locking HygieneData
        if ancestor == ExpnId::root() || ancestor == self {
            return true;
        }
        if ancestor.krate != self.krate {
            return false;
        }
        HygieneData::with(|data| data.is_descendant_of(self, ancestor))
    }

    /// `expn_id.outer_expn_is_descendant_of(ctxt)` is equivalent to but faster than
    /// `expn_id.is_descendant_of(ctxt.outer_expn())`.
    #[inline]
    pub fn outer_expn_is_descendant_of(self, ctxt: SyntaxContext) -> bool {
        // fast path to avoid locking: everything is a descendant of the root context's
        // outer expansion
        if ctxt.is_root() {
            return true;
        }
        HygieneData::with(|data| data.is_descendant_of(self, data.outer_expn(ctxt)))
    }

    /// Returns span for the macro which originally caused this expansion to happen.
    ///
    /// Stops backtracing at include! boundary.
    pub fn expansion_cause(mut self) -> Option<Span> {
        let mut last_macro = None;
        loop {
            // Fast path to avoid locking.
            if self == ExpnId::root() {
                break;
            }
            let expn_data = self.expn_data();
            // Stop going up the backtrace once include! is encountered
            if expn_data.kind == ExpnKind::Macro(MacroKind::Bang, sym::include) {
                break;
            }
            self = expn_data.call_site.ctxt().outer_expn();
            last_macro = Some(expn_data.call_site);
        }
        last_macro
    }
}

#[derive(Default)]
pub struct HygieneRemappingResults<TKey, TRemappedKey> {
    remapping: FxHashMap<u32, u32>,
    first_non_det_index: u32,
    data: PhantomData<(TKey, TRemappedKey)>,
}

pub trait RemappableIdx = Hash + Eq + Copy;
impl<TKey: RemappableIdx + Into<u32>, TRemappedKey: RemappableIdx + From<u32>>
    HygieneRemappingResults<TKey, TRemappedKey>
{
    #[inline]
    pub fn map_id(&self, idx: TKey) -> TRemappedKey {
        let raw_idx: u32 = idx.into();
        let remapped_idx = if raw_idx < self.first_non_det_index {
            raw_idx
        } else {
            self.remapping.get(&raw_idx).copied().unwrap_or(raw_idx)
        };

        TRemappedKey::from(remapped_idx)
    }
}

/// Includes common logic for remapping both expansion ids and syntax contexts.
/// FIXME: this solution does not take into account syntax contexts and expansion ids
/// that are allocated during metadata encoding, if we will have non-determinism there
/// this remapping will not help as it is constructed before metadata encoding.
pub trait HygieneRemapper<T> {
    fn stable_hash(&mut self, t: T, hcx: &mut impl StableHashCtxt, hasher: &mut StableHasher);
    fn len(&self) -> usize;
    fn first_non_det_index_mut(&mut self) -> &mut Option<T>;
    fn first_non_det_index(&self) -> u32;

    fn commit_end_of_determinism(&mut self)
    where
        T: From<u32>,
    {
        let len = self.len() as u32;

        let prev = self.first_non_det_index_mut().replace(T::from(len));
        assert!(prev.is_none(), "this function can be called only once")
    }

    fn remapping_results<TRemappedKey>(
        &mut self,
        hcx: &mut impl StableHashCtxt,
    ) -> HygieneRemappingResults<T, TRemappedKey>
    where
        T: RemappableIdx + From<u32>,
    {
        let start = self.first_non_det_index();
        let range = start..self.len() as u32;

        let mut indices_to_remap = range.collect::<Vec<_>>();
        indices_to_remap.sort_by_cached_key(|&key| {
            let hasher = &mut StableHasher::new();
            self.stable_hash(T::from(key), hcx, hasher);

            hasher.finish()
        });

        let mut remapping = FxHashMap::default();

        for (idx, key) in indices_to_remap.into_iter().enumerate() {
            let from = key;
            let to = start + idx as u32;

            if from != to {
                remapping.insert(from, to);
            }
        }

        HygieneRemappingResults { remapping, first_non_det_index: start, data: PhantomData }
    }
}

pub struct SyntaxContextRemapper<'a>(&'a mut HygieneData);
impl SyntaxContextRemapper<'_> {
    pub fn with<T>(f: impl FnOnce(SyntaxContextRemapper<'_>) -> T) -> T {
        HygieneData::with(|data| f(SyntaxContextRemapper(data)))
    }
}

pub struct LocalExpnIdRemapper<'a>(&'a mut HygieneData);
impl LocalExpnIdRemapper<'_> {
    pub fn with<T>(f: impl FnOnce(LocalExpnIdRemapper<'_>) -> T) -> T {
        HygieneData::with(|data| f(LocalExpnIdRemapper(data)))
    }
}

impl HygieneRemapper<SyntaxContext> for SyntaxContextRemapper<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.0.syntax_context_data.len()
    }

    #[inline]
    fn first_non_det_index_mut(&mut self) -> &mut Option<SyntaxContext> {
        &mut self.0.first_non_det_syntax_context
    }

    #[inline]
    fn first_non_det_index(&self) -> u32 {
        self.0.first_non_det_syntax_context.map(|s| s.as_u32()).expect("must be set at this point")
    }

    #[inline]
    fn stable_hash(
        &mut self,
        ctxt: SyntaxContext,
        hcx: &mut impl StableHashCtxt,
        hasher: &mut StableHasher,
    ) {
        ctxt.stable_hash_internal(Some(self.0), hcx, hasher);
    }
}

impl HygieneRemapper<LocalExpnId> for LocalExpnIdRemapper<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.0.local_expn_data.len()
    }

    #[inline]
    fn first_non_det_index_mut(&mut self) -> &mut Option<LocalExpnId> {
        &mut self.0.first_non_det_local_expn_id
    }

    #[inline]
    fn first_non_det_index(&self) -> u32 {
        self.0.first_non_det_local_expn_id.map(|l| l.as_u32()).expect("must be set at this point")
    }

    #[inline]
    fn stable_hash(
        &mut self,
        local_expn_id: LocalExpnId,
        hcx: &mut impl StableHashCtxt,
        hasher: &mut StableHasher,
    ) {
        local_expn_id.to_expn_id().stable_hash_internal(Some(self.0), hcx, hasher);
    }
}

#[derive(Debug)]
pub(crate) struct HygieneData {
    /// Each expansion should have an associated expansion data, but sometimes there's a delay
    /// between creation of an expansion ID and obtaining its data (e.g. macros are collected
    /// first and then resolved later), so we use an `Option` here.
    local_expn_data: IndexVec<LocalExpnId, Option<ExpnData>>,
    local_expn_hashes: IndexVec<LocalExpnId, ExpnHash>,
    /// Data and hash information from external crates. We may eventually want to remove these
    /// maps, and fetch the information directly from the other crate's metadata like DefIds do.
    foreign_expn_data: FxHashMap<ExpnId, ExpnData>,
    foreign_expn_hashes: FxHashMap<ExpnId, ExpnHash>,
    expn_hash_to_expn_id: UnhashMap<ExpnHash, ExpnId>,
    syntax_context_data: IndexVec<SyntaxContext, SyntaxContextData>,
    first_non_det_syntax_context: Option<SyntaxContext>,
    first_non_det_local_expn_id: Option<LocalExpnId>,
    syntax_context_map: FxHashMap<SyntaxContextKey, SyntaxContext>,
    /// Maps the `local_hash` of an `ExpnData` to the next disambiguator value.
    /// This is used by `update_disambiguator` to keep track of which `ExpnData`s
    /// would have collisions without a disambiguator.
    /// The keys of this map are always computed with `ExpnData.disambiguator`
    /// set to 0.
    expn_data_disambiguators: UnhashMap<Hash64, u32>,
    /// The definitions that call sites are hashed relative to. The `ExpnHash` does not change
    /// when they move, so whoever reads the call site has to depend on their position.
    /// `None` for an attribute or derive whose item has no definition (yet).
    call_site_bases: FxHashMap<LocalExpnId, Option<LocalDefId>>,
    /// The expansions of attributes and derives by the position of their item and their own, until
    /// a definition is created there.
    pending_call_sites: FxHashMap<BytePos, Vec<LocalExpnId>>,
    /// The types at each position: they get their definitions before their derives are resolved.
    adt_positions: FxHashMap<BytePos, LocalDefId>,
}

impl HygieneData {
    pub(crate) fn new(edition: Edition) -> Self {
        let root_data = ExpnData::default(
            ExpnKind::Root,
            DUMMY_SP,
            edition,
            Some(CRATE_DEF_ID.to_def_id()),
            None,
        );

        // Index 0 is the root context, and nothing but its `dollar_crate_name` is ever
        // mutated afterwards. The lock-free root paths on `SyntaxContext` rely on that.
        let root_ctxt_data = SyntaxContextData::root();
        HygieneData {
            local_expn_data: IndexVec::from_elem_n(Some(root_data), 1),
            local_expn_hashes: IndexVec::from_elem_n(ExpnHash(Fingerprint::ZERO), 1),
            foreign_expn_data: FxHashMap::default(),
            foreign_expn_hashes: FxHashMap::default(),
            expn_hash_to_expn_id: iter::once((ExpnHash(Fingerprint::ZERO), ExpnId::root()))
                .collect(),
            syntax_context_data: IndexVec::from_elem_n(root_ctxt_data, 1),
            syntax_context_map: iter::once((root_ctxt_data.key(), SyntaxContext::root())).collect(),
            expn_data_disambiguators: UnhashMap::default(),
            call_site_bases: FxHashMap::default(),
            pending_call_sites: FxHashMap::default(),
            adt_positions: FxHashMap::default(),
            first_non_det_syntax_context: None,
            first_non_det_local_expn_id: None,
        }
    }

    #[inline]
    fn with<R>(f: impl FnOnce(&mut HygieneData) -> R) -> R {
        with_session_globals(|session_globals| f(&mut session_globals.hygiene_data.borrow_mut()))
    }

    #[inline]
    fn expn_hash(&self, expn_id: ExpnId) -> ExpnHash {
        match expn_id.as_local() {
            Some(expn_id) => self.local_expn_hashes[expn_id],
            None => self.foreign_expn_hashes[&expn_id],
        }
    }

    #[inline]
    fn local_expn_data(&self, expn_id: LocalExpnId) -> &ExpnData {
        self.local_expn_data[expn_id].as_ref().expect("no expansion data for an expansion ID")
    }

    fn expn_data(&self, expn_id: ExpnId) -> &ExpnData {
        if let Some(expn_id) = expn_id.as_local() {
            self.local_expn_data[expn_id].as_ref().expect("no expansion data for an expansion ID")
        } else {
            &self.foreign_expn_data[&expn_id]
        }
    }

    fn set_call_site_base(&mut self, expn_id: LocalExpnId, base: Option<CallSiteBase>) {
        if !rustc_data_structures::incr_experiments::call_site_parents() {
            return;
        }
        let def_id = match base {
            None => return,
            Some(CallSiteBase::Def(def_id)) => Some(def_id),
            Some(CallSiteBase::Span(item)) => {
                let lo = item.data_untracked().lo;
                let def_id = self.adt_positions.get(&lo).copied();
                if def_id.is_none() {
                    // A macro can also give the new item its own span. Then the item starts at
                    // the call site, and moves with it as well.
                    let call_site = self.local_expn_data(expn_id).call_site.data_untracked();
                    for lo in [lo, call_site.lo] {
                        self.pending_call_sites.entry(lo).or_default().push(expn_id);
                    }
                }
                def_id
            }
        };
        self.call_site_bases.insert(expn_id, def_id);
    }

    /// The call site, relative to the definition that it was hashed relative to.
    fn call_site(&self, expn_id: ExpnId) -> Span {
        let call_site = self.expn_data(expn_id).call_site;
        match expn_id.as_local().and_then(|expn_id| self.call_site_bases.get(&expn_id)) {
            // This replaces the parent from the expansion, which for attributes and derives is the
            // definition around the item. Not `with_parent`, which would record a read of it.
            Some(&Some(def_id)) => {
                let data = call_site.data_untracked();
                Span::new(data.lo, data.hi, data.ctxt, Some(SpanParent::local(def_id)))
            }
            _ => call_site,
        }
    }

    fn tracked_expn_data(&self, expn_id: ExpnId) -> ExpnData {
        ExpnData { call_site: self.call_site(expn_id), ..self.expn_data(expn_id).clone() }
    }

    fn is_descendant_of(&self, mut expn_id: ExpnId, ancestor: ExpnId) -> bool {
        // a couple "fast path" cases to avoid traversing parents in the loop below
        if ancestor == ExpnId::root() {
            return true;
        }
        if expn_id.krate != ancestor.krate {
            return false;
        }
        loop {
            if expn_id == ancestor {
                return true;
            }
            if expn_id == ExpnId::root() {
                return false;
            }
            expn_id = self.expn_data(expn_id).parent;
        }
    }

    #[inline]
    fn normalize_to_macros_2_0(&self, ctxt: SyntaxContext) -> SyntaxContext {
        self.syntax_context_data[ctxt].opaque
    }

    #[inline]
    fn normalize_to_macro_rules(&self, ctxt: SyntaxContext) -> SyntaxContext {
        self.syntax_context_data[ctxt].opaque_and_semiopaque
    }

    /// See [`SyntaxContextData::outer_expn`]
    #[inline]
    fn outer_expn(&self, ctxt: SyntaxContext) -> ExpnId {
        self.syntax_context_data[ctxt].outer_expn
    }

    /// The last macro expansion and its Transparency
    #[inline]
    fn outer_mark(&self, ctxt: SyntaxContext) -> (ExpnId, Transparency) {
        let data = &self.syntax_context_data[ctxt];
        (data.outer_expn, data.outer_transparency)
    }

    #[inline]
    fn parent_ctxt(&self, ctxt: SyntaxContext) -> SyntaxContext {
        self.syntax_context_data[ctxt].parent
    }

    fn remove_mark(&self, ctxt: &mut SyntaxContext) -> (ExpnId, Transparency) {
        let outer_mark = self.outer_mark(*ctxt);
        *ctxt = self.parent_ctxt(*ctxt);
        outer_mark
    }

    fn marks(&self, mut ctxt: SyntaxContext) -> Vec<(ExpnId, Transparency)> {
        let mut marks = Vec::new();
        while !ctxt.is_root() {
            debug!("marks: getting parent of {:?}", ctxt);
            marks.push(self.outer_mark(ctxt));
            ctxt = self.parent_ctxt(ctxt);
        }
        marks.reverse();
        marks
    }

    fn walk_chain(&self, mut span: Span, to: SyntaxContext) -> Span {
        let orig_span = span;
        debug!("walk_chain({:?}, {:?})", span, to);
        debug!("walk_chain: span ctxt = {:?}", span.ctxt());
        while span.ctxt() != to && span.from_expansion() {
            let outer_expn = self.outer_expn(span.ctxt());
            debug!("walk_chain({:?}): outer_expn={:?}", span, outer_expn);
            let expn_data = self.expn_data(outer_expn);
            debug!("walk_chain({:?}): expn_data={:?}", span, expn_data);
            span = self.call_site(outer_expn);
        }
        debug!("walk_chain: for span {:?} >>> return span = {:?}", orig_span, span);
        span
    }

    fn walk_chain_collapsed(&self, mut span: Span, to: Span) -> Span {
        let orig_span = span;
        let mut ret_span = span;
        debug!("walk_chain_collapsed({:?}, {:?})", span, to);
        debug!("walk_chain_collapsed: span ctxt = {:?}", span.ctxt());
        while let ctxt = span.ctxt()
            && !ctxt.is_root()
            && ctxt != to.ctxt()
        {
            let outer_expn = self.outer_expn(ctxt);
            debug!("walk_chain_collapsed({:?}): outer_expn={:?}", span, outer_expn);
            let expn_data = self.expn_data(outer_expn);
            debug!("walk_chain_collapsed({:?}): expn_data={:?}", span, expn_data);
            span = self.call_site(outer_expn);
            if expn_data.collapse_debuginfo {
                ret_span = span;
            }
        }
        debug!("walk_chain_collapsed: for span {:?} >>> return span = {:?}", orig_span, ret_span);
        ret_span
    }

    fn adjust(&self, ctxt: &mut SyntaxContext, expn_id: ExpnId) -> Option<ExpnId> {
        let mut scope = None;
        while !self.is_descendant_of(expn_id, self.outer_expn(*ctxt)) {
            scope = Some(self.remove_mark(ctxt).0);
        }
        scope
    }

    fn apply_mark(
        &mut self,
        ctxt: SyntaxContext,
        expn_id: ExpnId,
        transparency: Transparency,
    ) -> SyntaxContext {
        assert_ne!(expn_id, ExpnId::root());
        if transparency == Transparency::Opaque {
            return self.alloc_ctxt(ctxt, expn_id, transparency);
        }

        let call_site_ctxt = self.expn_data(expn_id).call_site.ctxt();
        let mut call_site_ctxt = if transparency == Transparency::SemiOpaque {
            self.normalize_to_macros_2_0(call_site_ctxt)
        } else {
            self.normalize_to_macro_rules(call_site_ctxt)
        };

        if call_site_ctxt.is_root() {
            return self.alloc_ctxt(ctxt, expn_id, transparency);
        }

        // Otherwise, `expn_id` is a macros 1.0 definition and the call site is in a
        // macros 2.0 expansion, i.e., a macros 1.0 invocation is in a macros 2.0 definition.
        //
        // In this case, the tokens from the macros 1.0 definition inherit the hygiene
        // at their invocation. That is, we pretend that the macros 1.0 definition
        // was defined at its invocation (i.e., inside the macros 2.0 definition)
        // so that the macros 2.0 definition remains hygienic.
        //
        // See the example at `test/ui/hygiene/legacy_interaction.rs`.
        for (expn_id, transparency) in self.marks(ctxt) {
            call_site_ctxt = self.alloc_ctxt(call_site_ctxt, expn_id, transparency);
        }
        self.alloc_ctxt(call_site_ctxt, expn_id, transparency)
    }

    /// Allocate a new context with the given key, or retrieve it from cache if the given key
    /// already exists. The auxiliary fields are calculated from the key.
    fn alloc_ctxt(
        &mut self,
        parent: SyntaxContext,
        expn_id: ExpnId,
        transparency: Transparency,
    ) -> SyntaxContext {
        // Look into the cache first.
        let key = (parent, expn_id, transparency);
        if let Some(ctxt) = self.syntax_context_map.get(&key) {
            return *ctxt;
        }

        // Reserve a new syntax context.
        // The inserted dummy data can only be potentially accessed by nested `alloc_ctxt` calls,
        // the assert below ensures that it doesn't happen.
        let ctxt = self
            .syntax_context_data
            .push(SyntaxContextData { dollar_crate_name: sym::dummy, ..SyntaxContextData::root() });

        self.syntax_context_map.insert(key, ctxt);

        // Opaque and semi-opaque versions of the parent. Note that they may be equal to the
        // parent itself. E.g. `parent_opaque` == `parent` if the expn chain contains only opaques,
        // and `parent_opaque_and_semiopaque` == `parent` if the expn contains only (semi-)opaques.
        let parent_data = &self.syntax_context_data[parent];
        assert_ne!(parent_data.dollar_crate_name, sym::dummy);
        let parent_opaque = parent_data.opaque;
        let parent_opaque_and_semiopaque = parent_data.opaque_and_semiopaque;

        // Evaluate opaque and semi-opaque versions of the new syntax context.
        let (opaque, opaque_and_semiopaque) = match transparency {
            Transparency::Transparent => (parent_opaque, parent_opaque_and_semiopaque),
            Transparency::SemiOpaque => (
                parent_opaque,
                // Will be the same as `ctxt` if the expn chain contains only (semi-)opaques.
                self.alloc_ctxt(parent_opaque_and_semiopaque, expn_id, transparency),
            ),
            Transparency::Opaque => (
                // Will be the same as `ctxt` if the expn chain contains only opaques.
                self.alloc_ctxt(parent_opaque, expn_id, transparency),
                // Will be the same as `ctxt` if the expn chain contains only (semi-)opaques.
                self.alloc_ctxt(parent_opaque_and_semiopaque, expn_id, transparency),
            ),
        };

        // Fill the full data, now that we have it.
        self.syntax_context_data[ctxt] = SyntaxContextData {
            outer_expn: expn_id,
            outer_transparency: transparency,
            parent,
            opaque,
            opaque_and_semiopaque,
            dollar_crate_name: kw::DollarCrate,
            hash: None,
        };
        ctxt
    }
}

/// Registers the definition of an item, for the call sites of its attributes and derives.
pub fn set_item_def(span: Span, def_id: LocalDefId, is_adt: bool) {
    if !rustc_data_structures::incr_experiments::call_site_parents() {
        return;
    }
    let lo = span.data_untracked().lo;
    HygieneData::with(|data| {
        for expn_id in data.pending_call_sites.remove(&lo).into_iter().flatten() {
            data.call_site_bases.entry(expn_id).or_default().get_or_insert(def_id);
        }
        if is_adt {
            data.adt_positions.entry(lo).or_insert(def_id);
        }
    })
}

pub fn walk_chain(span: Span, to: SyntaxContext) -> Span {
    HygieneData::with(|data| data.walk_chain(span, to))
}

/// In order to have good line stepping behavior in debugger, for the given span we return its
/// outermost macro call site that still has a `#[collapse_debuginfo(yes)]` property on it.
/// We also stop walking call sites at the function body level because no line stepping can occur
/// at the level above that.
/// The returned span can then be used in emitted debuginfo.
pub fn walk_chain_collapsed(span: Span, to: Span) -> Span {
    HygieneData::with(|data| data.walk_chain_collapsed(span, to))
}

pub fn update_dollar_crate_names(mut get_name: impl FnMut(SyntaxContext) -> Symbol) {
    // The new contexts that need updating are at the end of the list and have `$crate` as a name.
    let mut to_update = vec![];
    HygieneData::with(|data| {
        for (idx, scdata) in data.syntax_context_data.iter_enumerated().rev() {
            if scdata.dollar_crate_name == kw::DollarCrate {
                to_update.push((idx, kw::DollarCrate));
            } else {
                break;
            }
        }
    });
    // The callback must be called from outside of the `HygieneData` lock,
    // since it will try to acquire it too.
    for (ctxt, name) in &mut to_update {
        *name = get_name(*ctxt);
    }
    HygieneData::with(|data| {
        for (ctxt, name) in to_update {
            data.syntax_context_data[ctxt].dollar_crate_name = name;
        }
    })
}

pub fn debug_hygiene_data(verbose: bool) -> String {
    HygieneData::with(|data| {
        if verbose {
            format!("{data:#?}")
        } else {
            let mut s = String::from("Expansions:");
            let mut debug_expn_data = |(id, expn_data): (&ExpnId, &ExpnData)| {
                s.push_str(&format!(
                    "\n{:?}: parent: {:?}, call_site_ctxt: {:?}, def_site_ctxt: {:?}, kind: {:?}",
                    id,
                    expn_data.parent,
                    expn_data.call_site.ctxt(),
                    expn_data.def_site.ctxt(),
                    expn_data.kind,
                ))
            };
            data.local_expn_data.iter_enumerated().for_each(|(id, expn_data)| {
                let expn_data = expn_data.as_ref().expect("no expansion data for an expansion ID");
                debug_expn_data((&id.to_expn_id(), expn_data))
            });

            // Sort the hash map for more reproducible output.
            // Because of this, it is fine to rely on the unstable iteration order of the map.
            #[allow(rustc::potential_query_instability)]
            let mut foreign_expn_data: Vec<_> = data.foreign_expn_data.iter().collect();
            foreign_expn_data.sort_by_key(|(id, _)| (id.krate, id.local_id));
            foreign_expn_data.into_iter().for_each(debug_expn_data);
            s.push_str("\n\nSyntaxContexts:");
            data.syntax_context_data.iter().enumerate().for_each(|(id, ctxt)| {
                s.push_str(&format!(
                    "\n#{}: parent: {:?}, outer_mark: ({:?}, {:?})",
                    id, ctxt.parent, ctxt.outer_expn, ctxt.outer_transparency,
                ));
            });
            s
        }
    })
}

impl SyntaxContext {
    #[inline(always)]
    pub const fn root() -> SyntaxContext {
        SyntaxContext::from_u32(0)
    }

    #[inline]
    pub const fn is_root(self) -> bool {
        self.as_u32() == SyntaxContext::root().as_u32()
    }

    /// Extend a syntax context with a given expansion and transparency.
    #[inline]
    pub fn apply_mark(self, expn_id: ExpnId, transparency: Transparency) -> SyntaxContext {
        HygieneData::with(|data| data.apply_mark(self, expn_id, transparency))
    }

    /// Pulls a single mark off of the syntax context. This effectively moves the
    /// context up one macro definition level. That is, if we have a nested macro
    /// definition as follows:
    ///
    /// ```ignore (illustrative)
    /// macro_rules! f {
    ///    macro_rules! g {
    ///        ...
    ///    }
    /// }
    /// ```
    ///
    /// and we have a SyntaxContext that is referring to something declared by an invocation
    /// of g (call it g1), calling remove_mark will result in the SyntaxContext for the
    /// invocation of f that created g1.
    /// Returns the mark that was removed.
    #[inline]
    pub fn remove_mark(&mut self) -> ExpnId {
        HygieneData::with(|data| data.remove_mark(self).0)
    }

    #[inline]
    pub fn marks(self) -> Vec<(ExpnId, Transparency)> {
        HygieneData::with(|data| data.marks(self))
    }

    /// Adjust this context for resolution in a scope created by the given expansion.
    /// For example, consider the following three resolutions of `f`:
    ///
    /// ```rust
    /// #![feature(decl_macro)]
    /// mod foo {
    ///     pub fn f() {} // `f`'s `SyntaxContext` is empty.
    /// }
    /// m!(f);
    /// macro m($f:ident) {
    ///     mod bar {
    ///         pub fn f() {} // `f`'s `SyntaxContext` has a single `ExpnId` from `m`.
    ///         pub fn $f() {} // `$f`'s `SyntaxContext` is empty.
    ///     }
    ///     foo::f(); // `f`'s `SyntaxContext` has a single `ExpnId` from `m`
    ///     //^ Since `mod foo` is outside this expansion, `adjust` removes the mark from `f`,
    ///     //| and it resolves to `::foo::f`.
    ///     bar::f(); // `f`'s `SyntaxContext` has a single `ExpnId` from `m`
    ///     //^ Since `mod bar` not outside this expansion, `adjust` does not change `f`,
    ///     //| and it resolves to `::bar::f`.
    ///     bar::$f(); // `f`'s `SyntaxContext` is empty.
    ///     //^ Since `mod bar` is not outside this expansion, `adjust` does not change `$f`,
    ///     //| and it resolves to `::bar::$f`.
    /// }
    /// ```
    /// This returns the expansion whose definition scope we use to privacy check the resolution,
    /// or `None` if we privacy check as usual (i.e., not w.r.t. a macro definition scope).
    #[inline]
    pub fn adjust(&mut self, expn_id: ExpnId) -> Option<ExpnId> {
        HygieneData::with(|data| data.adjust(self, expn_id))
    }

    /// Like `SyntaxContext::adjust`, but also normalizes `self` to macros 2.0.
    #[inline]
    pub fn normalize_to_macros_2_0_and_adjust(&mut self, expn_id: ExpnId) -> Option<ExpnId> {
        HygieneData::with(|data| {
            *self = data.normalize_to_macros_2_0(*self);
            data.adjust(self, expn_id)
        })
    }

    /// Adjust this context for resolution in a scope created by the given expansion
    /// via a glob import with the given `SyntaxContext`.
    /// For example:
    ///
    /// ```compile_fail,E0425
    /// #![feature(decl_macro)]
    /// m!(f);
    /// macro m($i:ident) {
    ///     mod foo {
    ///         pub fn f() {} // `f`'s `SyntaxContext` has a single `ExpnId` from `m`.
    ///         pub fn $i() {} // `$i`'s `SyntaxContext` is empty.
    ///     }
    ///     n!(f);
    ///     macro n($j:ident) {
    ///         use foo::*;
    ///         f(); // `f`'s `SyntaxContext` has a mark from `m` and a mark from `n`
    ///         //^ `glob_adjust` removes the mark from `n`, so this resolves to `foo::f`.
    ///         $i(); // `$i`'s `SyntaxContext` has a mark from `n`
    ///         //^ `glob_adjust` removes the mark from `n`, so this resolves to `foo::$i`.
    ///         $j(); // `$j`'s `SyntaxContext` has a mark from `m`
    ///         //^ This cannot be glob-adjusted, so this is a resolution error.
    ///     }
    /// }
    /// ```
    /// This returns `None` if the context cannot be glob-adjusted.
    /// Otherwise, it returns the scope to use when privacy checking (see `adjust` for details).
    pub fn glob_adjust(&mut self, expn_id: ExpnId, glob_span: Span) -> Option<Option<ExpnId>> {
        HygieneData::with(|data| {
            let mut scope = None;
            let mut glob_ctxt = data.normalize_to_macros_2_0(glob_span.ctxt());
            while !data.is_descendant_of(expn_id, data.outer_expn(glob_ctxt)) {
                scope = Some(data.remove_mark(&mut glob_ctxt).0);
                if data.remove_mark(self).0 != scope.unwrap() {
                    return None;
                }
            }
            if data.adjust(self, expn_id).is_some() {
                return None;
            }
            Some(scope)
        })
    }

    /// Undo `glob_adjust` if possible:
    ///
    /// ```ignore (illustrative)
    /// if let Some(privacy_checking_scope) = self.reverse_glob_adjust(expansion, glob_ctxt) {
    ///     assert!(self.glob_adjust(expansion, glob_ctxt) == Some(privacy_checking_scope));
    /// }
    /// ```
    pub fn reverse_glob_adjust(
        &mut self,
        expn_id: ExpnId,
        glob_span: Span,
    ) -> Option<Option<ExpnId>> {
        HygieneData::with(|data| {
            if data.adjust(self, expn_id).is_some() {
                return None;
            }

            let mut glob_ctxt = data.normalize_to_macros_2_0(glob_span.ctxt());
            let mut marks = Vec::new();
            while !data.is_descendant_of(expn_id, data.outer_expn(glob_ctxt)) {
                marks.push(data.remove_mark(&mut glob_ctxt));
            }

            let scope = marks.last().map(|mark| mark.0);
            while let Some((expn_id, transparency)) = marks.pop() {
                *self = data.apply_mark(*self, expn_id, transparency);
            }
            Some(scope)
        })
    }

    pub fn hygienic_eq(self, other: SyntaxContext, expn_id: ExpnId) -> bool {
        HygieneData::with(|data| {
            let mut self_normalized = data.normalize_to_macros_2_0(self);
            data.adjust(&mut self_normalized, expn_id);
            self_normalized == data.normalize_to_macros_2_0(other)
        })
    }

    #[inline]
    pub fn normalize_to_macros_2_0(self) -> SyntaxContext {
        // fast path to avoid locking: the root context normalizes to itself
        if self.is_root() {
            return self;
        }
        HygieneData::with(|data| data.normalize_to_macros_2_0(self))
    }

    #[inline]
    pub fn normalize_to_macro_rules(self) -> SyntaxContext {
        // fast path to avoid locking: the root context normalizes to itself
        if self.is_root() {
            return self;
        }
        HygieneData::with(|data| data.normalize_to_macro_rules(self))
    }

    /// See [`SyntaxContextData::outer_expn`]
    #[inline]
    pub fn outer_expn(self) -> ExpnId {
        HygieneData::with(|data| data.outer_expn(self))
    }

    /// `ctxt.outer_expn_data()` is equivalent to but faster than
    /// `ctxt.outer_expn().expn_data()`.
    #[inline]
    pub fn outer_expn_data(self) -> ExpnData {
        HygieneData::with(|data| data.tracked_expn_data(data.outer_expn(self)))
    }

    #[inline]
    pub(crate) fn dollar_crate_name(self) -> Symbol {
        HygieneData::with(|data| data.syntax_context_data[self].dollar_crate_name)
    }

    #[inline]
    pub fn edition(self) -> Edition {
        HygieneData::with(|data| data.expn_data(data.outer_expn(self)).edition)
    }

    /// Returns whether this context originates in a foreign crate's external macro.
    ///
    /// This is used to test whether a lint should not even begin to figure out whether it should
    /// be reported on the current node.
    pub fn in_external_macro(self, sm: &SourceMap) -> bool {
        // fast path to avoid locking/expn-data read: the root context is not in a macro
        if self.is_root() {
            return false;
        }
        let expn_data = self.outer_expn_data();
        match expn_data.kind {
            ExpnKind::Root
            | ExpnKind::Desugaring(
                DesugaringKind::ForLoop
                | DesugaringKind::WhileLoop
                | DesugaringKind::OpaqueTy
                | DesugaringKind::Async
                | DesugaringKind::Await,
                ..,
            ) => false,
            ExpnKind::AstPass(_) | ExpnKind::Desugaring(..) => true, // well, it's "external"
            ExpnKind::Macro(MacroKind::Bang, _) => {
                // Dummy span for the `def_site` means it's an external macro.
                expn_data.def_site.is_dummy() || sm.is_imported(expn_data.def_site)
            }
            ExpnKind::Macro { .. } => true, // definitely a plugin
        }
    }
}

impl Span {
    /// Reuses the span but adds information like the kind of the desugaring and features that are
    /// allowed inside this span.
    pub fn mark_with_reason(
        self,
        allow_internal_unstable: Option<Arc<[Symbol]>>,
        reason: DesugaringKind,
        def_id: LocalDefId, /* see doc for `ExpnKind::Desugaring` */
        edition: Edition,
        hcx: impl StableHashCtxt,
    ) -> Span {
        let expn_data = ExpnData {
            allow_internal_unstable,
            ..ExpnData::default(ExpnKind::Desugaring(reason, def_id), self, edition, None, None)
        };
        let expn_id = LocalExpnId::fresh(expn_data, hcx);
        self.apply_mark(expn_id.to_expn_id(), Transparency::Transparent)
    }
}

/// A subset of properties from both macro definition and macro call available through global data.
/// Avoid using this if you have access to the original definition or call structures.
#[derive(Clone, Debug, Encodable, Decodable, StableHash)]
pub struct ExpnData {
    // --- The part unique to each expansion.
    pub kind: ExpnKind,
    /// The expansion that contains the definition of the macro for this expansion.
    pub parent: ExpnId,
    /// The span of the macro call which produced this expansion.
    ///
    /// This span will typically have a different `ExpnData` and `call_site`.
    /// This recursively traces back through any macro calls which expanded into further
    /// macro calls, until the "source call-site" is reached at the root SyntaxContext.
    /// For example, if `food!()` expands to `fruit!()` which then expands to `grape`,
    /// then the call-site of `grape` is `fruit!()` and the call-site of `fruit!()`
    /// is `food!()`.
    ///
    /// For a desugaring expansion, this is the span of the expression or node that was
    /// desugared.
    pub call_site: Span,
    /// Used to force two `ExpnData`s to have different `Fingerprint`s.
    /// Due to macro expansion, it's possible to end up with two `ExpnId`s
    /// that have identical `ExpnData`s. This violates the contract of `StableHash`
    /// - the two `ExpnId`s are not equal, but their `Fingerprint`s are equal
    /// (since the numerical `ExpnId` value is not considered by the `StableHash`
    /// implementation).
    ///
    /// The `disambiguator` field is set by `update_disambiguator` when two distinct
    /// `ExpnId`s would end up with the same `Fingerprint`. Since `ExpnData` includes
    /// a `krate` field, this value only needs to be unique within a single crate.
    disambiguator: u32,

    // --- The part specific to the macro/desugaring definition.
    // --- It may be reasonable to share this part between expansions with the same definition,
    // --- but such sharing is known to bring some minor inconveniences without also bringing
    // --- noticeable perf improvements (PR #62898).
    /// The span of the macro definition (possibly dummy).
    /// This span serves only informational purpose and is not used for resolution.
    pub def_site: Span,
    /// List of `#[unstable]`/feature-gated features that the macro is allowed to use
    /// internally without forcing the whole crate to opt-in
    /// to them.
    pub allow_internal_unstable: Option<Arc<[Symbol]>>,
    /// Edition of the crate in which the macro is defined.
    pub edition: Edition,
    /// The `DefId` of the macro being invoked,
    /// if this `ExpnData` corresponds to a macro invocation
    pub macro_def_id: Option<DefId>,
    /// The normal module (`mod`) in which the expanded macro was defined.
    pub parent_module: Option<ModId>,
    /// Suppresses the `unsafe_code` lint for code produced by this macro.
    pub(crate) allow_internal_unsafe: bool,
    /// Enables the macro helper hack (`ident!(...)` -> `$crate::ident!(...)`) for this macro.
    pub local_inner_macros: bool,
    /// Should debuginfo for the macro be collapsed to the outermost expansion site (in other
    /// words, was the macro definition annotated with `#[collapse_debuginfo]`)?
    pub(crate) collapse_debuginfo: bool,
    /// When true, we prevent diagnostics pointing into this macro, if it is one, and we do not
    /// display the note telling people to use the `-Zmacro-backtrace` flag.
    pub diagnostic_opaque: bool,
}

impl !PartialEq for ExpnData {}
impl !Hash for ExpnData {}

impl ExpnData {
    pub fn new(
        kind: ExpnKind,
        parent: ExpnId,
        call_site: Span,
        def_site: Span,
        allow_internal_unstable: Option<Arc<[Symbol]>>,
        edition: Edition,
        macro_def_id: Option<DefId>,
        parent_module: Option<ModId>,
        allow_internal_unsafe: bool,
        local_inner_macros: bool,
        collapse_debuginfo: bool,
        diagnostic_opaque: bool,
    ) -> ExpnData {
        ExpnData {
            kind,
            parent,
            call_site,
            def_site,
            allow_internal_unstable,
            edition,
            macro_def_id,
            parent_module,
            disambiguator: 0,
            allow_internal_unsafe,
            local_inner_macros,
            collapse_debuginfo,
            diagnostic_opaque,
        }
    }

    /// Constructs expansion data with default properties.
    pub fn default(
        kind: ExpnKind,
        call_site: Span,
        edition: Edition,
        macro_def_id: Option<DefId>,
        parent_module: Option<ModId>,
    ) -> ExpnData {
        ExpnData {
            kind,
            parent: ExpnId::root(),
            call_site,
            def_site: DUMMY_SP,
            allow_internal_unstable: None,
            edition,
            macro_def_id,
            parent_module,
            disambiguator: 0,
            allow_internal_unsafe: false,
            local_inner_macros: false,
            collapse_debuginfo: false,
            diagnostic_opaque: false,
        }
    }

    pub fn allow_unstable(
        kind: ExpnKind,
        call_site: Span,
        edition: Edition,
        allow_internal_unstable: Arc<[Symbol]>,
        macro_def_id: Option<DefId>,
        parent_module: Option<ModId>,
    ) -> ExpnData {
        ExpnData {
            allow_internal_unstable: Some(allow_internal_unstable),
            ..ExpnData::default(kind, call_site, edition, macro_def_id, parent_module)
        }
    }

    #[inline]
    pub fn is_root(&self) -> bool {
        matches!(self.kind, ExpnKind::Root)
    }

    #[inline]
    fn hash_expn(
        &self,
        call_site_parent: Option<CallSiteBase>,
        hcx: &mut impl StableHashCtxt,
    ) -> Hash64 {
        let mut hasher = StableHasher::new();
        if !expn_rel_enabled() {
            self.stable_hash(hcx, &mut hasher);
            return hasher.finish();
        }
        // Only the hash sees the parents; the stored spans stay without one.
        let mut tmp = self.clone();
        // The definition of a local macro is hashed relative to the macro itself.
        if let Some(def_id) = self.macro_def_id.and_then(|def_id| def_id.as_local())
            && self.def_site.parent().is_none()
        {
            tmp.def_site = tmp.def_site.with_parent(Some(def_id));
        }
        let mut anchor = None;
        match call_site_parent {
            Some(CallSiteBase::Def(parent)) => {
                tmp.call_site = tmp.call_site.with_parent(Some(parent));
            }
            Some(CallSiteBase::Span(span)) => {
                anchor = Some(span);
                tmp.call_site = DUMMY_SP.with_ctxt(self.call_site.ctxt());
            }
            _ => {}
        }
        tmp.stable_hash(hcx, &mut hasher);
        if let Some(anchor) = anchor {
            let (call_site, anchor) = (self.call_site.data_untracked(), anchor.data_untracked());
            hasher.write_u32(call_site.lo.0.wrapping_sub(anchor.lo.0));
            hasher.write_u32(call_site.hi.0.wrapping_sub(anchor.lo.0));
        }
        hasher.finish()
    }
}

/// Expansion kind.
#[derive(Clone, Debug, PartialEq, Encodable, Decodable, StableHash)]
pub enum ExpnKind {
    /// No expansion, aka root expansion. Only `ExpnId::root()` has this kind.
    Root,
    /// Expansion produced by a macro.
    Macro(MacroKind, Symbol),
    /// Transform done by the compiler on the AST.
    AstPass(AstPass),
    /// Desugaring done by the compiler during AST lowering.
    /// When parallel AST -> HIR lowering is enabled, we may encounter
    /// non-deterministic hashes due to using disambiguators for expansions
    /// of the same kind across different owners. The def id of an owner
    /// makes hashes different without disambiguators, and if we encounter
    /// same desugarings in a single owner then disambiguators will be
    /// deterministic as lowering of a single owner is deterministic at the
    /// moment of writing.
    Desugaring(DesugaringKind, LocalDefId),
}

impl ExpnKind {
    pub fn descr(&self) -> String {
        match *self {
            ExpnKind::Root => kw::PathRoot.to_string(),
            ExpnKind::Macro(macro_kind, name) => match macro_kind {
                MacroKind::Bang => format!("{name}!"),
                MacroKind::Attr => format!("#[{name}]"),
                MacroKind::Derive => format!("#[derive({name})]"),
            },
            ExpnKind::AstPass(kind) => kind.descr().to_string(),
            ExpnKind::Desugaring(kind, ..) => format!("desugaring of {}", kind.descr()),
        }
    }
}

/// The kind of macro invocation or definition.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Encodable, Decodable, Hash, Debug)]
#[derive(StableHash)]
pub enum MacroKind {
    /// A bang macro `foo!()`.
    Bang,
    /// An attribute macro `#[foo]`.
    Attr,
    /// A derive macro `#[derive(Foo)]`
    Derive,
}

impl MacroKind {
    pub fn descr(self) -> &'static str {
        match self {
            MacroKind::Bang => "macro",
            MacroKind::Attr => "attribute macro",
            MacroKind::Derive => "derive macro",
        }
    }

    pub fn descr_expected(self) -> &'static str {
        match self {
            MacroKind::Attr => "attribute",
            _ => self.descr(),
        }
    }

    pub fn article(self) -> &'static str {
        match self {
            MacroKind::Attr => "an",
            _ => "a",
        }
    }
}

/// The kind of AST transform.
#[derive(Clone, Copy, Debug, PartialEq, Encodable, Decodable, StableHash)]
pub enum AstPass {
    StdImports,
    TestHarness,
    ProcMacroHarness,
}

impl AstPass {
    pub fn descr(self) -> &'static str {
        match self {
            AstPass::StdImports => "standard library imports",
            AstPass::TestHarness => "test harness",
            AstPass::ProcMacroHarness => "proc macro harness",
        }
    }
}

/// The kind of compiler desugaring.
#[derive(Clone, Copy, PartialEq, Debug, Encodable, Decodable, StableHash)]
pub enum DesugaringKind {
    QuestionMark,
    TryBlock,
    YeetExpr,
    /// Desugaring of an `impl Trait` in return type position
    /// to an `type Foo = impl Trait;` and replacing the
    /// `impl Trait` with `Foo`.
    OpaqueTy,
    Async,
    Await,
    ForLoop,
    WhileLoop,
    /// `async Fn()` bound modifier
    BoundModifier,
    /// Calls to contract checks (`#[requires]` to precond, `#[ensures]` to postcond)
    Contract,
    /// A pattern type range start/end
    PatTyRange,
    /// A format literal.
    FormatLiteral {
        /// Was this format literal written in the source?
        /// - `format!("boo")` => Yes,
        /// - `format!(concat!("b", "o", "o"))` => No,
        /// - `format!(include_str!("boo.txt"))` => No,
        ///
        /// If it wasn't written in the source then we have to be careful with suggestions about
        /// rewriting it.
        ///
        /// WARNING: This can depend on whether local source files are available.
        /// Only use this for diagnostics, never for compiler semantics or
        /// incremental compilation.
        #[stable_hash(ignore)]
        is_source_literal_for_diagnostics_only: bool,
    },
    RangeExpr,
}

impl DesugaringKind {
    /// The description wording should combine well with "desugaring of {}".
    pub fn descr(self) -> &'static str {
        match self {
            DesugaringKind::Async => "`async` block or function",
            DesugaringKind::Await => "`await` expression",
            DesugaringKind::QuestionMark => "operator `?`",
            DesugaringKind::TryBlock => "`try` block",
            DesugaringKind::YeetExpr => "`do yeet` expression",
            DesugaringKind::OpaqueTy => "`impl Trait`",
            DesugaringKind::ForLoop => "`for` loop",
            DesugaringKind::WhileLoop => "`while` loop",
            DesugaringKind::BoundModifier => "trait bound modifier",
            DesugaringKind::Contract => "contract check",
            DesugaringKind::PatTyRange => "pattern type",
            DesugaringKind::FormatLiteral { is_source_literal_for_diagnostics_only: true } => {
                "format string literal"
            }
            DesugaringKind::FormatLiteral { is_source_literal_for_diagnostics_only: false } => {
                "expression that expanded into a format string literal"
            }
            DesugaringKind::RangeExpr => "range expression",
        }
    }

    /// For use with `rustc_unimplemented` to support conditions
    /// like `from_desugaring = "QuestionMark"`
    pub fn matches(&self, value: &str) -> bool {
        match self {
            DesugaringKind::Async => value == "Async",
            DesugaringKind::Await => value == "Await",
            DesugaringKind::QuestionMark => value == "QuestionMark",
            DesugaringKind::TryBlock => value == "TryBlock",
            DesugaringKind::YeetExpr => value == "YeetExpr",
            DesugaringKind::OpaqueTy => value == "OpaqueTy",
            DesugaringKind::ForLoop => value == "ForLoop",
            DesugaringKind::WhileLoop => value == "WhileLoop",
            DesugaringKind::BoundModifier => value == "BoundModifier",
            DesugaringKind::Contract => value == "Contract",
            DesugaringKind::PatTyRange => value == "PatTyRange",
            DesugaringKind::FormatLiteral { .. } => value == "FormatLiteral",
            DesugaringKind::RangeExpr => value == "RangeExpr",
        }
    }
}

pub struct HygieneEncodeContext {
    /// All `SyntaxContexts` for which we have written `SyntaxContextData` into crate metadata.
    serialized_ctxts: FxHashSet<SyntaxContext>,
    latest_ctxts: Vec<SyntaxContext>,

    serialized_expns: FxHashSet<ExpnId>,
    latest_expns: Vec<ExpnId>,
}

impl Default for HygieneEncodeContext {
    fn default() -> HygieneEncodeContext {
        HygieneEncodeContext {
            serialized_ctxts: Default::default(),
            latest_ctxts: Default::default(),
            serialized_expns: Default::default(),
            latest_expns: Default::default(),
        }
    }
}

impl HygieneEncodeContext {
    /// Record the fact that we need to serialize the corresponding `ExpnData`.
    #[inline]
    pub fn schedule_expn_data_for_encoding(&mut self, expn: ExpnId) {
        if self.serialized_expns.insert(expn) {
            self.latest_expns.push(expn);
        }
    }

    pub fn encode<T>(
        h_ctxt: &RefCell<HygieneEncodeContext>,
        encoder: &mut T,
        mut encode_ctxt: impl FnMut(&mut T, SyntaxContext, &SyntaxContextKey),
        mut encode_expn: impl FnMut(&mut T, ExpnId, Option<&ExpnData>, ExpnHash),
    ) {
        // When we serialize a `SyntaxContextData`, we may end up serializing
        // a `SyntaxContext` that we haven't seen before
        while {
            let h_ctxt = h_ctxt.borrow();
            !h_ctxt.latest_ctxts.is_empty() || !h_ctxt.latest_expns.is_empty()
        } {
            debug!(
                "encode_hygiene: Serializing a round of {:?} SyntaxContextData: {:?}",
                h_ctxt.borrow().latest_ctxts.len(),
                h_ctxt.borrow().latest_ctxts
            );

            // Consume the current round of syntax contexts.
            // It's fine to iterate over a HashSet, because the serialization of the table
            // that we insert data into doesn't depend on insertion order.
            #[allow(rustc::potential_query_instability)]
            let latest_contexts = { mem::take(&mut h_ctxt.borrow_mut().latest_ctxts) }.into_iter();

            for ctxt in latest_contexts {
                let key = HygieneData::with(|data| data.syntax_context_data[ctxt].key());
                encode_ctxt(encoder, ctxt, &key);
            }

            // Same as above, but for expansions instead of syntax contexts.
            #[allow(rustc::potential_query_instability)]
            let latest_expns = { mem::take(&mut h_ctxt.borrow_mut().latest_expns) }.into_iter();

            for expn in latest_expns {
                let (data, hash) = HygieneData::with(|data| {
                    // We need `data` only for local expansions, so don't clone `data` for non-local
                    // expansions.
                    // FIXME: completely remove this clone
                    let expn_data = expn.as_local().map(|id| data.local_expn_data(id).clone());
                    (expn_data, data.expn_hash(expn))
                });

                encode_expn(encoder, expn, data.as_ref(), hash);
            }
        }

        debug!("encode_hygiene: Done serializing SyntaxContextData");
    }

    #[inline]
    pub fn enqueue_syntax_context_for_encoding(&mut self, ctxt: SyntaxContext) {
        if self.serialized_ctxts.insert(ctxt) {
            self.latest_ctxts.push(ctxt);
        }
    }
}

impl SyntaxContext {
    /// The call site of the expansion that created this context. Records a dependency if its
    /// position can change without changing the hash of the context.
    pub fn tracked_call_site(self) -> Span {
        let (call_site, untracked) = HygieneData::with(|data| {
            let expn_id = data.outer_expn(self);
            let untracked = expn_id
                .as_local()
                .is_some_and(|expn_id| data.call_site_bases.get(&expn_id) == Some(&None));
            (data.call_site(expn_id), untracked)
        });
        if untracked {
            (*crate::CALL_SITE_TRACK)();
        }
        call_site
    }

    /// The data that identifies this context.
    pub fn key(self) -> SyntaxContextKey {
        HygieneData::with(|data| data.syntax_context_data[self].key())
    }
}

/// Additional information used to assist in decoding hygiene data
#[derive(Default)]
pub struct HygieneDecodeContext {
    // A cache mapping raw serialized per-crate syntax context ids to corresponding decoded
    // `SyntaxContext`s in the current global `HygieneData`.
    remapped_ctxts: Lock<IndexVec<DecodedSyntaxContext, Option<SyntaxContext>>>,
}

/// Register an expansion which has been decoded from the on-disk-cache for the local crate.
pub fn register_local_expn_id(data: ExpnData, hash: ExpnHash) -> ExpnId {
    HygieneData::with(|hygiene_data| {
        let expn_id = hygiene_data.local_expn_data.next_index();
        hygiene_data.local_expn_data.push(Some(data));
        let _eid = hygiene_data.local_expn_hashes.push(hash);
        debug_assert_eq!(expn_id, _eid);

        let expn_id = expn_id.to_expn_id();

        let _old_id = hygiene_data.expn_hash_to_expn_id.insert(hash, expn_id);
        debug_assert!(_old_id.is_none());
        expn_id
    })
}

/// Register an expansion which has been decoded from the metadata of a foreign crate.
pub fn register_expn_id(
    krate: CrateNum,
    local_id: ExpnIndex,
    data: ExpnData,
    hash: ExpnHash,
) -> ExpnId {
    debug_assert!(data.parent == ExpnId::root() || krate == data.parent.krate);
    let expn_id = ExpnId { krate, local_id };
    HygieneData::with(|hygiene_data| {
        let _old_data = hygiene_data.foreign_expn_data.insert(expn_id, data);
        let _old_hash = hygiene_data.foreign_expn_hashes.insert(expn_id, hash);
        debug_assert!(_old_hash.is_none() || _old_hash == Some(hash));
        let _old_id = hygiene_data.expn_hash_to_expn_id.insert(hash, expn_id);
        debug_assert!(_old_id.is_none() || _old_id == Some(expn_id));
    });
    expn_id
}

/// Decode an expansion from the metadata of a foreign crate.
pub fn decode_expn_id(
    krate: CrateNum,
    index: u32,
    decode_data: impl FnOnce(ExpnId) -> (ExpnData, ExpnHash),
) -> ExpnId {
    if index == 0 {
        trace!("decode_expn_id: deserialized root");
        return ExpnId::root();
    }

    let index = ExpnIndex::from_u32(index);

    // This function is used to decode metadata, so it cannot decode information about LOCAL_CRATE.
    debug_assert_ne!(krate, LOCAL_CRATE);
    let expn_id = ExpnId { krate, local_id: index };

    // Fast path if the expansion has already been decoded.
    if HygieneData::with(|hygiene_data| hygiene_data.foreign_expn_data.contains_key(&expn_id)) {
        return expn_id;
    }

    // Don't decode the data inside `HygieneData::with`, since we need to recursively decode
    // other ExpnIds
    let (expn_data, hash) = decode_data(expn_id);

    register_expn_id(krate, index, expn_data, hash)
}

rustc_index::newtype_index! {
    /// A syntax context that is obtained from metadata of an external crate and
    /// was not yet remapped to local `SyntaxContext`.
    #[encodable]
    #[max = 0x1FFF_FFFF] // `u32::MAX` >> 3, as `SyntaxContext` should be fit in 29 bits (see `span_encoding`).
    #[debug_format = "#decoded{}"]
    pub struct DecodedSyntaxContext {}
}

impl DecodedSyntaxContext {
    #[inline(always)]
    fn is_root(self) -> bool {
        self.as_u32() == 0
    }
}

// Decodes `SyntaxContext`, using the provided `HygieneDecodeContext`
// to track which `SyntaxContext`s we have already decoded.
// The provided closure will be invoked to deserialize a `SyntaxContextData`
// if we haven't already seen the id of the `SyntaxContext` we are deserializing.
pub fn decode_syntax_context<D: Decoder>(
    d: &mut D,
    context: &HygieneDecodeContext,
    decode_data: impl FnOnce(&mut D, DecodedSyntaxContext) -> SyntaxContextKey,
) -> SyntaxContext {
    let decoded_ctxt: DecodedSyntaxContext = Decodable::decode(d);
    syntax_context_from_decoded(d, decoded_ctxt, context, decode_data)
}

/// Like `decode_syntax_context`, for a context whose number was already read.
pub fn syntax_context_from_decoded<D>(
    d: &mut D,
    decoded_ctxt: DecodedSyntaxContext,
    context: &HygieneDecodeContext,
    decode_data: impl FnOnce(&mut D, DecodedSyntaxContext) -> SyntaxContextKey,
) -> SyntaxContext {
    if decoded_ctxt.is_root() {
        trace!("decode_syntax_context: deserialized root");
        // The root is special
        return SyntaxContext::root();
    }

    // Look into the cache first.
    // Reminder: `HygieneDecodeContext` is per-crate, so there are no collisions between
    // raw ids from different crate metadatas.
    if let Some(Some(ctxt)) = context.remapped_ctxts.lock().get(decoded_ctxt) {
        return *ctxt;
    }

    // Don't try to decode data while holding the lock, since we need to
    // be able to recursively decode a SyntaxContext
    let (parent, expn_id, transparency) = decode_data(d, decoded_ctxt);
    let remapped_ctxt =
        HygieneData::with(|hygiene_data| hygiene_data.alloc_ctxt(parent, expn_id, transparency));

    context.remapped_ctxts.lock().insert(decoded_ctxt, remapped_ctxt);

    remapped_ctxt
}

impl<E: SpanEncoder> Encodable<E> for LocalExpnId {
    fn encode(&self, e: &mut E) {
        self.to_expn_id().encode(e);
    }
}

impl<D: SpanDecoder> Decodable<D> for LocalExpnId {
    fn decode(d: &mut D) -> Self {
        ExpnId::expect_local(ExpnId::decode(d))
    }
}

/// Updates the `disambiguator` field of the corresponding `ExpnData`
/// such that the `Fingerprint` of the `ExpnData` does not collide with
/// any other `ExpnIds`.
///
/// This method is called only when an `ExpnData` is first associated
/// with an `ExpnId` (when the `ExpnId` is initially constructed, or via
/// `set_expn_data`). It is *not* called for foreign `ExpnId`s deserialized
/// from another crate's metadata - since `ExpnHash` includes the stable crate id,
/// collisions are only possible between `ExpnId`s within the same crate.
/// Experiment switch: hash expansion call sites relative to their enclosing definition.
pub fn expn_rel_enabled() -> bool {
    rustc_data_structures::incr_experiments::relative_expn_hash()
}

fn update_disambiguator(
    expn_data: &mut ExpnData,
    call_site_parent: Option<CallSiteBase>,
    mut hcx: impl StableHashCtxt,
) -> ExpnHash {
    // This disambiguator should not have been set yet.
    assert_eq!(expn_data.disambiguator, 0, "Already set disambiguator for ExpnData: {expn_data:?}");
    hcx.assert_default_stable_hash_controls("ExpnData (disambiguator)");
    let mut expn_hash = expn_data.hash_expn(call_site_parent, &mut hcx);

    let disambiguator = HygieneData::with(|data| {
        // If this is the first ExpnData with a given hash, then keep our
        // disambiguator at 0 (the default u32 value)
        let disambig = data.expn_data_disambiguators.entry(expn_hash).or_default();
        let disambiguator = *disambig;
        *disambig += 1;
        disambiguator
    });

    if disambiguator != 0 {
        debug!("Set disambiguator for expn_data={:?} expn_hash={:?}", expn_data, expn_hash);

        expn_data.disambiguator = disambiguator;
        expn_hash = expn_data.hash_expn(call_site_parent, &mut hcx);

        // Verify that the new disambiguator makes the hash unique
        #[cfg(debug_assertions)]
        HygieneData::with(|data| {
            assert_eq!(
                data.expn_data_disambiguators.get(&expn_hash),
                None,
                "Hash collision after disambiguator update!",
            );
        });
    }

    ExpnHash::new(LOCAL_CRATE.as_def_id().to_stable_hash_key(&mut hcx).stable_crate_id(), expn_hash)
}

impl SyntaxContext {
    #[inline]
    fn stable_hash_internal(
        self,
        data: Option<&mut HygieneData>,
        hcx: &mut impl StableHashCtxt,
        hasher: &mut StableHasher,
    ) {
        if self.is_root() {
            const TAG_NO_EXPANSION: u8 = 1;
            TAG_NO_EXPANSION.stable_hash(hcx, hasher);
        } else {
            let hash = match data {
                Some(data) => self.get_or_calculate_hash(data, hcx),
                None => HygieneData::with(|data| self.get_or_calculate_hash(data, hcx)),
            };

            hash.stable_hash(hcx, hasher);
        }
    }

    fn get_or_calculate_hash(
        self,
        data: &mut HygieneData,
        hcx: &mut impl StableHashCtxt,
    ) -> Fingerprint {
        let hash = {
            let self_data = &data.syntax_context_data[self];
            if let Some(hash) = self_data.hash {
                return hash;
            }

            let mut hasher = StableHasher::new();

            hcx.assert_default_stable_hash_controls("SyntaxContext");

            const TAG_EXPANSION: u8 = 0;
            TAG_EXPANSION.stable_hash(hcx, &mut hasher);

            self_data.parent.stable_hash_internal(Some(data), hcx, &mut hasher);
            let (expn_id, transparency) = data.outer_mark(self);
            data.expn_hash(expn_id).0.stable_hash(hcx, &mut hasher);
            transparency.stable_hash(hcx, &mut hasher);

            hasher.finish()
        };

        data.syntax_context_data[self].hash = Some(hash);

        hash
    }
}

impl StableHash for SyntaxContext {
    #[inline]
    fn stable_hash<Hcx: StableHashCtxt>(&self, hcx: &mut Hcx, hasher: &mut StableHasher) {
        self.stable_hash_internal(None, hcx, hasher);
    }
}

impl ExpnId {
    fn stable_hash_internal(
        self,
        data: Option<&HygieneData>,
        hcx: &mut impl StableHashCtxt,
        hasher: &mut StableHasher,
    ) {
        hcx.assert_default_stable_hash_controls("ExpnId");
        let hash = if self == ExpnId::root() {
            // Avoid fetching TLS storage for a trivial often-used value.
            Fingerprint::ZERO
        } else {
            let get_hashing_data = |data: &HygieneData| data.expn_hash(self).0;

            match data {
                Some(data) => get_hashing_data(data),
                None => HygieneData::with(|data| get_hashing_data(data)),
            }
        };

        hash.stable_hash(hcx, hasher);
    }
}

impl StableHash for ExpnId {
    #[inline]
    fn stable_hash<Hcx: StableHashCtxt>(&self, hcx: &mut Hcx, hasher: &mut StableHasher) {
        self.stable_hash_internal(None, hcx, hasher)
    }
}

impl StableHash for LocalExpnId {
    #[inline]
    fn stable_hash<Hcx: StableHashCtxt>(&self, hcx: &mut Hcx, hasher: &mut StableHasher) {
        self.to_expn_id().stable_hash_internal(None, hcx, hasher);
    }
}
