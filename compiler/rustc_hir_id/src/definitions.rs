//! For each definition, we track the following data. A definition
//! here is defined somewhat circularly as "something with a `DefId`",
//! but it generally corresponds to things like structs, enums, etc.
//! There are also some rather random cases (like const initializer
//! expressions) that are mostly just leftovers.

use std::fmt::{self, Write};
use std::hash::Hash;

use rustc_data_structures::fx::FxHashMap;
use rustc_data_structures::stable_hash::StableHasher;
use rustc_data_structures::sync::FreezeLock;
use rustc_hashes::Hash64;
use rustc_macros::{BlobDecodable, Decodable, Encodable, extension};
use rustc_serialize::Encodable;
pub use rustc_span::def_id::DefPathHash;
use rustc_span::def_id::{
    CRATE_DEF_INDEX, CrateNum, DefIndex, LOCAL_CRATE, LocalDefId, LocalDefIdMap, StableCrateId,
};
use rustc_span::hygiene::{HygieneRemapper, LocalExpnIdRemapper, SyntaxContextRemapper};
use rustc_span::{SpanEncoder, Symbol, kw, sym};
use tracing::{debug, instrument};

use crate::def_path_hash_map::DefPathHashMap;

#[derive(Debug, Default, Clone)]
pub struct PerParentDisambiguatorState {
    #[cfg(debug_assertions)]
    parent: Option<LocalDefId>,
    next: FxHashMap<DefPathData, u32>,
}

impl PerParentDisambiguatorState {
    #[inline(always)]
    pub fn new(_parent: LocalDefId) -> PerParentDisambiguatorState {
        PerParentDisambiguatorState {
            #[cfg(debug_assertions)]
            parent: Some(_parent),
            next: Default::default(),
        }
    }
}

#[extension(pub trait PerParentDisambiguatorsMap)]
impl LocalDefIdMap<PerParentDisambiguatorState> {
    fn get_or_create(&mut self, parent: LocalDefId) -> &mut PerParentDisambiguatorState {
        self.entry(parent).or_insert_with(|| PerParentDisambiguatorState::new(parent))
    }
}

#[derive(Debug, Default)]
pub struct DefPathToIndexMap {
    /// Stores mapping from local hash to def indices which are allocated when the order
    /// of their allocation is deterministic (see where `commit_end_of_determinism` is called,
    /// at the moment of writing it is after prefetch of `hir_crate_items` in `run_required_analysis`).
    pub before_parallel_alloc: DefPathHashMap,

    /// Stores the same mapping as previous map but is used after the allocation order of def indices
    /// is not deterministic, so when serializing metadata we have a ready to use sorted by stable local
    /// hash (which does not change between compiler invocations) mapping. We use it for relatively small number
    /// of definitions, so the majority of them would be stored in `DefPathHashMap`, which makes insertion
    /// and serialization costs of `SortedMap` acceptable.
    pub after_parallel_alloc: Option<FxHashMap<Hash64, LocalDefId>>,
}

impl DefPathToIndexMap {
    #[inline]
    pub fn get(&self, hash: Hash64) -> Option<DefIndex> {
        self.before_parallel_alloc.get(&hash).or_else(|| {
            self.after_parallel_alloc
                .as_ref()
                .and_then(|map| map.get(&hash).map(|id| id.local_def_index))
        })
    }

    /// This insert function does not behave like regular `insert` of a `HashMap`,
    /// as the return value is used only for printing information about existing
    /// def index for local hash before panicking. So we can do not actually insert
    /// def index into `det_part` when we are in non-deterministic mode.
    #[inline]
    pub fn insert(&mut self, hash: Hash64, index: DefIndex) -> Option<DefIndex> {
        match self.after_parallel_alloc.as_mut() {
            None => self.before_parallel_alloc.insert(&hash, &index),
            Some(map) => {
                if let Some(existing) = self.before_parallel_alloc.get(&hash) {
                    return Some(existing);
                }

                map.insert(hash, LocalDefId { local_def_index: index }).map(|id| id.local_def_index)
            }
        }
    }
}

pub struct DefinitionsHolder {
    stable_crate_id: StableCrateId,
    data: boxcar::Vec<(Hash64, DefKey)>,
    inner: FreezeLock<Definitions>,
}

#[derive(Debug)]
pub struct Definitions {
    // The first non deterministic def index, may correspond to non-allocated
    // def id, in this case `first_non_det_index.as_usize() == num_definitions`.
    first_non_det_index: Option<DefIndex>,
    def_path_hash_to_index: DefPathToIndexMap,
}

/// A unique identifier that we can use to lookup a definition
/// precisely. It combines the index of the definition's parent (if
/// any) with a `DisambiguatedDefPathData`.
#[derive(Copy, Clone, PartialEq, Debug, BlobDecodable)]
pub struct DefKey {
    /// The parent path.
    pub parent: Option<DefIndex>,

    /// The identifier of this node.
    pub disambiguated_data: DisambiguatedDefPathData,
}

impl<E: SpanEncoder> Encodable<E> for DefKey {
    #[inline]
    fn encode(&self, e: &mut E) {
        e.encode_def_key(self.parent, self.disambiguated_data);
    }
}

impl DefKey {
    pub(crate) fn compute_stable_hash(&self, parent: DefPathHash) -> DefPathHash {
        let mut hasher = StableHasher::new();

        // The new path is in the same crate as `parent`, and will contain the stable_crate_id.
        // Therefore, we only need to include information of the parent's local hash.
        parent.local_hash().hash(&mut hasher);

        let DisambiguatedDefPathData { ref data, disambiguator } = self.disambiguated_data;

        std::mem::discriminant(data).hash(&mut hasher);
        if let Some(name) = data.hashed_symbol() {
            // Get a stable hash by considering the symbol chars rather than
            // the symbol index.
            name.as_str().hash(&mut hasher);
        }

        disambiguator.hash(&mut hasher);

        let local_hash = hasher.finish();

        // Construct the new DefPathHash, making sure that the `crate_id`
        // portion of the hash is properly copied from the parent. This way the
        // `crate_id` part will be recursively propagated from the root to all
        // DefPathHashes in this Definitions.
        DefPathHash::new(parent.stable_crate_id(), local_hash)
    }

    #[inline]
    pub fn get_opt_name(&self) -> Option<Symbol> {
        self.disambiguated_data.data.get_opt_name()
    }
}

/// A pair of `DefPathData` and an integer disambiguator. The integer is
/// normally `0`, but in the event that there are multiple defs with the
/// same `parent` and `data`, we use this field to disambiguate
/// between them. This introduces some artificial ordering dependency
/// but means that if you have, e.g., two impls for the same type in
/// the same module, they do get distinct `DefId`s.
#[derive(Copy, Clone, PartialEq, Debug, Encodable, BlobDecodable)]
pub struct DisambiguatedDefPathData {
    pub data: DefPathData,
    pub disambiguator: u32,
}

impl DisambiguatedDefPathData {
    pub fn as_sym(&self, verbose: bool) -> Symbol {
        match self.data.name() {
            DefPathDataName::Named(name) => {
                if verbose && self.disambiguator != 0 {
                    Symbol::intern(&format!("{}#{}", name, self.disambiguator))
                } else {
                    name
                }
            }
            DefPathDataName::Anon { namespace } => {
                if let DefPathData::AnonAssocTy(method) = self.data {
                    Symbol::intern(&format!("{}::{{{}#{}}}", method, namespace, self.disambiguator))
                } else {
                    Symbol::intern(&format!("{{{}#{}}}", namespace, self.disambiguator))
                }
            }
        }
    }
}

#[derive(Clone, Debug, Encodable, Decodable)]
pub struct DefPath {
    /// The path leading from the crate root to the item.
    pub data: Vec<DisambiguatedDefPathData>,

    /// The crate root this path is relative to.
    pub krate: CrateNum,
}

impl DefPath {
    pub fn make<FN>(krate: CrateNum, start_index: DefIndex, mut get_key: FN) -> DefPath
    where
        FN: FnMut(DefIndex) -> DefKey,
    {
        let mut data = vec![];
        let mut index = Some(start_index);
        loop {
            debug!("DefPath::make: krate={:?} index={:?}", krate, index);
            let p = index.unwrap();
            let key = get_key(p);
            debug!("DefPath::make: key={:?}", key);
            match key.disambiguated_data.data {
                DefPathData::CrateRoot => {
                    assert!(key.parent.is_none());
                    break;
                }
                _ => {
                    data.push(key.disambiguated_data);
                    index = key.parent;
                }
            }
        }
        data.reverse();
        DefPath { data, krate }
    }

    /// Returns a string representation of the `DefPath` without
    /// the crate-prefix. This method is useful if you don't have
    /// a `TyCtxt` available.
    pub fn to_string_no_crate_verbose(&self) -> String {
        let mut s = String::with_capacity(self.data.len() * 16);

        for component in &self.data {
            write!(s, "::{}", component.as_sym(true)).unwrap();
        }

        s
    }

    /// Returns a filename-friendly string of the `DefPath`, without
    /// the crate-prefix. This method is useful if you don't have
    /// a `TyCtxt` available.
    pub fn to_filename_friendly_no_crate(&self) -> String {
        let mut s = String::with_capacity(self.data.len() * 16);

        let mut opt_delimiter = None;
        for component in &self.data {
            s.extend(opt_delimiter);
            opt_delimiter = Some('-');
            write!(s, "{}", component.as_sym(true)).unwrap();
        }

        s
    }
}

/// New variants should only be added in synchronization with `enum DefKind`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Encodable, BlobDecodable)]
pub enum DefPathData {
    // Root: these should only be used for the root nodes, because
    // they are treated specially by the `def_path` function.
    /// The crate root (marker).
    CrateRoot,

    // Different kinds of items and item-like things:
    /// An impl.
    Impl,
    /// An `extern` block.
    ForeignMod,
    /// A `use` item.
    Use,
    /// A global asm item.
    GlobalAsm,
    /// Something in the type namespace.
    TypeNs(Symbol),
    /// Something in the value namespace.
    ValueNs(Symbol),
    /// Something in the macro namespace.
    MacroNs(Symbol),
    /// Something in the lifetime namespace.
    LifetimeNs(Symbol),
    /// A closure expression.
    Closure,
    TestBinderConstraints,

    // Subportions of items:
    /// Implicit constructor for a unit or tuple-like struct or enum variant.
    Ctor,
    /// A constant expression (see `{ast,hir}::AnonConst`).
    AnonConst,
    /// An existential `impl Trait` type node.
    /// Argument position `impl Trait` have a `TypeNs` with their pretty-printed name.
    OpaqueTy,
    /// Used for remapped captured lifetimes in an existential `impl Trait` type node.
    OpaqueLifetime(Symbol),
    /// An anonymous associated type from an RPITIT. The symbol refers to the name of the method
    /// that defined the type.
    AnonAssocTy(Symbol),
    /// A synthetic body for a coroutine's by-move body.
    SyntheticCoroutineBody,
    /// Additional static data referred to by a static.
    NestedStatic,
}

impl DefinitionsHolder {
    /// This function indicates that the def id allocations
    /// may be non-deterministic after it was called.
    pub fn commit_end_of_determinism(&self) {
        let mut inner = self.inner.write();
        let prev = inner.def_path_hash_to_index.after_parallel_alloc.replace(Default::default());
        assert!(prev.is_none(), "this function should be called only once");

        let def_index = DefIndex::from_usize(self.data.count());
        inner.first_non_det_index.replace(def_index);

        SyntaxContextRemapper::with(|mut r| r.commit_end_of_determinism());
        LocalExpnIdRemapper::with(|mut r| r.commit_end_of_determinism());
    }

    pub fn num_definitions(&self) -> usize {
        self.data.count()
    }

    #[inline]
    pub fn freeze(&self) {
        self.inner.freeze();
    }

    #[inline]
    pub fn first_non_det_index(&self) -> DefIndex {
        self.inner.freeze().first_non_det_index.expect("must contain index")
    }

    #[inline(always)]
    pub fn def_key(&self, id: LocalDefId) -> DefKey {
        self.data[id.local_def_index.as_usize()].1
    }

    // Log debug version of `local_def_index` (just a number), as tracing of this function
    // is called too early and cause errors if `LocalDefId` is logged (#157238).
    #[instrument(level = "trace", skip(self, id), fields(def_index=?id.local_def_index), ret)]
    #[inline(always)]
    pub fn def_path_hash(&self, id: LocalDefId) -> DefPathHash {
        DefPathHash::new(
            self.stable_crate_id,
            self.data.get(id.local_def_index.as_usize()).expect("must be allocated").0,
        )
    }

    /// Returns the path from the crate root to `index`. The root
    /// nodes are not included in the path (i.e., this will be an
    /// empty vector for the crate root). For an inlined item, this
    /// will be the path of the item in the external crate (but the
    /// path will begin with the path to the external crate).
    #[inline]
    pub fn def_path(&self, id: LocalDefId) -> DefPath {
        DefPath::make(LOCAL_CRATE, id.local_def_index, |index| {
            self.def_key(LocalDefId { local_def_index: index })
        })
    }

    /// Adds a root definition (no parent) and a few other reserved definitions.
    pub fn new(stable_crate_id: StableCrateId) -> DefinitionsHolder {
        let key = DefKey {
            parent: None,
            disambiguated_data: DisambiguatedDefPathData {
                data: DefPathData::CrateRoot,
                disambiguator: 0,
            },
        };

        // We want *both* halves of a DefPathHash to depend on the crate-id of the defining crate.
        // The crate-id can be more easily changed than the DefPath of an item, so, in the case of
        // a crate-local DefPathHash collision, the user can simply "roll the dice again" for all
        // DefPathHashes in the crate by changing the crate disambiguator (e.g. via bumping the
        // crate's version number).
        //
        // Children paths will only hash the local portion, and still inherit the change to the
        // root hash.
        let def_path_hash =
            DefPathHash::new(stable_crate_id, Hash64::new(stable_crate_id.as_u64()));

        let defs = DefinitionsHolder {
            stable_crate_id,
            data: Default::default(),
            inner: FreezeLock::new(Definitions {
                def_path_hash_to_index: Default::default(),
                first_non_det_index: Default::default(),
            }),
        };

        // Create the root definition.
        let root = defs.allocate(key, def_path_hash);
        assert_eq!(root.local_def_index, CRATE_DEF_INDEX);

        defs
    }

    fn allocate(&self, key: DefKey, def_path_hash: DefPathHash) -> LocalDefId {
        // Assert that all DefPathHashes correctly contain the local crate's StableCrateId.
        debug_assert_eq!(self.stable_crate_id, def_path_hash.stable_crate_id());
        let local_hash = def_path_hash.local_hash();

        let def_id =
            LocalDefId { local_def_index: DefIndex::from_usize(self.data.push((local_hash, key))) };

        debug!("def_id_to_key.push() - {key:?} <-> {:?}", def_id.local_def_index);

        let mut inner = self.inner.write();
        // Check for hash collisions of DefPathHashes. These should be
        // exceedingly rare.
        if let Some(existing) =
            inner.def_path_hash_to_index.insert(local_hash, def_id.local_def_index)
        {
            let def_path1 = self.def_path(LocalDefId { local_def_index: existing });
            let def_path2 = self.def_path(def_id);

            // Continuing with colliding DefPathHashes can lead to correctness
            // issues. We must abort compilation.
            //
            // The likelihood of such a collision is very small, so actually
            // running into one could be indicative of a poor hash function
            // being used.
            //
            // See the documentation for DefPathHash for more information.
            panic!(
                "found DefPathHash collision between {def_path1:#?} and {def_path2:#?}. \
                    Compilation cannot continue."
            );
        }

        def_id
    }

    pub fn enumerated_keys_and_path_hashes(
        &self,
    ) -> impl Iterator<Item = (DefIndex, &DefKey, DefPathHash)> {
        assert!(self.inner.is_frozen());
        self.data.iter().map(move |(index, (_, key))| {
            (
                DefIndex::from_usize(index),
                key,
                self.def_path_hash(LocalDefId { local_def_index: DefIndex::from_usize(index) }),
            )
        })
    }

    /// Creates a definition with a parent definition.
    /// If there are multiple definitions with the same DefPathData and the same parent, use
    /// `disambiguator` to differentiate them. Distinct `DisambiguatorState` instances are not
    /// guaranteed to generate unique disambiguators and should instead ensure that the `parent`
    /// and `data` pair is distinct from other instances.
    pub fn create_def(
        &self,
        parent: LocalDefId,
        data: DefPathData,
        disambiguator: &mut PerParentDisambiguatorState,
    ) -> LocalDefId {
        // We can't use `Debug` implementation for `LocalDefId` here, since it tries to acquire a
        // reference to `Definitions` and we're already holding a mutable reference.
        debug!(
            "create_def(parent={}, data={data:?})",
            self.def_path(parent).to_string_no_crate_verbose(),
        );

        // The root node must be created in `new()`.
        assert!(data != DefPathData::CrateRoot);

        // Find the next free disambiguator for this key.
        let disambiguator = {
            #[cfg(debug_assertions)]
            debug_assert_eq!(
                parent,
                disambiguator.parent.expect("must be set"),
                "provided parent and parent in disambiguator must be the same"
            );

            let next_disamb = disambiguator.next.entry(data).or_insert(0);
            let disambiguator = *next_disamb;
            *next_disamb = next_disamb.checked_add(1).expect("disambiguator overflow");
            disambiguator
        };
        let key = DefKey {
            parent: Some(parent.local_def_index),
            disambiguated_data: DisambiguatedDefPathData { data, disambiguator },
        };

        let parent_hash = self.def_path_hash(parent);
        let def_path_hash = key.compute_stable_hash(parent_hash);

        debug!("create_def: after disambiguation, key = {:?}", key);

        // Create the definition.
        self.allocate(key, def_path_hash)
    }

    #[inline(always)]
    /// Returns `None` if the `DefPathHash` does not correspond to a `LocalDefId`
    /// in the current compilation session. This can legitimately happen if the
    /// `DefPathHash` is from a `DefId` in an upstream crate or, during incr. comp.,
    /// if the `DefPathHash` is from a previous compilation session and
    /// the def-path does not exist anymore.
    pub fn local_def_path_hash_to_def_id(&self, hash: DefPathHash) -> Option<LocalDefId> {
        debug_assert!(hash.stable_crate_id() == self.stable_crate_id);
        let inner = self.inner.read();
        inner
            .def_path_hash_to_index
            .get(hash.local_hash())
            .map(|local_def_index| LocalDefId { local_def_index })
    }

    pub fn def_path_hash_to_def_index_map(&self) -> &DefPathToIndexMap {
        let inner = self.inner.freeze();
        &inner.def_path_hash_to_index
    }
}

#[derive(Copy, Clone, PartialEq, Debug)]
pub enum DefPathDataName {
    Named(Symbol),
    Anon { namespace: Symbol },
}

impl DefPathData {
    pub fn get_opt_name(&self) -> Option<Symbol> {
        use self::DefPathData::*;
        match *self {
            TypeNs(name) | ValueNs(name) | MacroNs(name) | LifetimeNs(name)
            | OpaqueLifetime(name) => Some(name),

            Impl
            | ForeignMod
            | CrateRoot
            | Use
            | GlobalAsm
            | Closure
            | Ctor
            | AnonConst
            | OpaqueTy
            | AnonAssocTy(..)
            | SyntheticCoroutineBody
            | NestedStatic
            | TestBinderConstraints => None,
        }
    }

    fn hashed_symbol(&self) -> Option<Symbol> {
        use self::DefPathData::*;
        match *self {
            TypeNs(name) | ValueNs(name) | MacroNs(name) | LifetimeNs(name) | AnonAssocTy(name)
            | OpaqueLifetime(name) => Some(name),

            Impl
            | ForeignMod
            | CrateRoot
            | Use
            | GlobalAsm
            | Closure
            | Ctor
            | AnonConst
            | OpaqueTy
            | SyntheticCoroutineBody
            | NestedStatic
            | TestBinderConstraints => None,
        }
    }

    pub fn name(&self) -> DefPathDataName {
        use self::DefPathData::*;
        match *self {
            TypeNs(name) | ValueNs(name) | MacroNs(name) | LifetimeNs(name)
            | OpaqueLifetime(name) => DefPathDataName::Named(name),
            // Note that this does not show up in user print-outs.
            CrateRoot => DefPathDataName::Anon { namespace: kw::Crate },
            Impl => DefPathDataName::Anon { namespace: kw::Impl },
            ForeignMod => DefPathDataName::Anon { namespace: kw::Extern },
            Use => DefPathDataName::Anon { namespace: kw::Use },
            GlobalAsm => DefPathDataName::Anon { namespace: sym::global_asm },
            Closure => DefPathDataName::Anon { namespace: sym::closure },
            Ctor => DefPathDataName::Anon { namespace: sym::constructor },
            AnonConst => DefPathDataName::Anon { namespace: sym::constant },
            OpaqueTy => DefPathDataName::Anon { namespace: sym::opaque },
            AnonAssocTy(..) => DefPathDataName::Anon { namespace: sym::anon_assoc },
            SyntheticCoroutineBody => DefPathDataName::Anon { namespace: sym::synthetic },
            NestedStatic => DefPathDataName::Anon { namespace: sym::nested },
            TestBinderConstraints => {
                DefPathDataName::Anon { namespace: sym::test_binder_constraints }
            }
        }
    }
}

impl fmt::Display for DefPathData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.name() {
            DefPathDataName::Named(name) => f.write_str(name.as_str()),
            // FIXME(#70334): this will generate legacy {{closure}}, {{impl}}, etc
            DefPathDataName::Anon { namespace } => write!(f, "{{{{{namespace}}}}}"),
        }
    }
}
