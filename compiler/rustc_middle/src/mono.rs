use std::borrow::Cow;
use std::fmt;
use std::hash::Hash;
use std::sync::OnceLock;

use rustc_attr_ir::{InlineAttr, Linkage};
use rustc_data_structures::base_n::{BaseNString, CASE_INSENSITIVE, ToBaseN};
use rustc_data_structures::fingerprint::Fingerprint;
use rustc_data_structures::fx::{FxHashMap, FxIndexMap};
use rustc_data_structures::stable_hash::{
    StableHash, StableHashCtxt, StableHasher, ToStableHashKey,
};
use rustc_data_structures::unord::UnordSet;
use rustc_hashes::Hash128;
use rustc_hir::ItemId;
use rustc_hir::def_id::{CrateNum, DefId, DefIdSet, DefPathHash, LOCAL_CRATE};
use rustc_macros::{StableHash, TyDecodable, TyEncodable};
use rustc_serialize::{Decodable, Encodable};
use rustc_session::config::OptLevel;
use rustc_span::{OrdSpan, Span, Symbol, bug};
use rustc_target::spec::SymbolVisibility;
use tracing::debug;

use crate::dep_graph::dep_node::{make_compile_codegen_unit, make_compile_mono_item};
use crate::dep_graph::{DepKind, DepNode, WorkProduct, WorkProductId};
use crate::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use crate::middle::exported_symbols::{
    ExportedSymbol, SymbolExportInfo, SymbolExportKind, SymbolExportLevel,
};
use crate::query::on_disk_cache::{CacheDecoder, CacheEncoder, cache_delta_enabled};
use crate::ty::codec::TyEncoder;
use crate::ty::{self, GenericArgs, Instance, InstanceKind, ShimKind, SymbolName, Ty, TyCtxt};

/// Describes how a monomorphization will be instantiated in object files.
#[derive(PartialEq)]
pub enum InstantiationMode {
    /// There will be exactly one instance of the given MonoItem. It will have
    /// external linkage so that it can be linked to from other codegen units.
    GloballyShared {
        /// In some compilation scenarios we may decide to take functions that
        /// are typically `LocalCopy` and instead move them to `GloballyShared`
        /// to avoid codegenning them a bunch of times. In this situation,
        /// however, our local copy may conflict with other crates also
        /// inlining the same function.
        ///
        /// This flag indicates that this situation is occurring, and informs
        /// symbol name calculation that some extra mangling is needed to
        /// avoid conflicts. Note that this may eventually go away entirely if
        /// ThinLTO enables us to *always* have a globally shared instance of a
        /// function within one crate's compilation.
        may_conflict: bool,
    },

    /// Each codegen unit containing a reference to the given MonoItem will
    /// have its own private copy of the function (with internal linkage).
    LocalCopy,
}

#[derive(PartialEq, Eq, Clone, Copy, Debug, Hash, StableHash, TyEncodable, TyDecodable)]
pub struct NormalizationErrorInMono;

#[derive(PartialEq, Eq, Clone, Copy, Debug, Hash, StableHash, TyEncodable, TyDecodable)]
pub enum MonoItem<'tcx> {
    Fn(Instance<'tcx>),
    Static(DefId),
    GlobalAsm(ItemId),
}

fn opt_incr_drop_glue_mode<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> InstantiationMode {
    // Non-ADTs can't have a Drop impl. This case is mostly hit by closures whose captures require
    // dropping.
    let ty::Adt(adt_def, _) = ty.kind() else {
        return InstantiationMode::LocalCopy;
    };

    // Types that don't have a direct Drop impl, but have fields that require dropping.
    let Some(dtor) = adt_def.destructor(tcx) else {
        // We use LocalCopy for drops of enums only; this code is inherited from
        // https://github.com/rust-lang/rust/pull/67332 and the theory is that we get to optimize
        // out code like `drop_glue(&mut Option::None)` before crate-local ThinLTO, which improves
        // compile time. At the time of writing, simply removing this entire check does seem to
        // regress incr-opt compile times. But it sure seems like a more sophisticated check could
        // do better here.
        if adt_def.is_enum() {
            return InstantiationMode::LocalCopy;
        } else {
            return InstantiationMode::GloballyShared { may_conflict: true };
        }
    };

    // We've gotten to a `drop_glue` for a type that directly implements Drop.
    // The drop glue is a wrapper for the `Drop::drop` impl, and we are an optimized build, so in an
    // effort to coordinate with the mode that the actual impl will get, we make the glue also
    // LocalCopy.
    if tcx.cross_crate_inlinable(dtor.did) {
        InstantiationMode::LocalCopy
    } else {
        InstantiationMode::GloballyShared { may_conflict: true }
    }
}

impl<'tcx> MonoItem<'tcx> {
    /// Returns `true` if the mono item is user-defined (i.e. not compiler-generated, like shims).
    pub fn is_user_defined(&self) -> bool {
        match *self {
            MonoItem::Fn(instance) => matches!(instance.def, InstanceKind::Item(..)),
            MonoItem::Static(..) | MonoItem::GlobalAsm(..) => true,
        }
    }

    // Note: if you change how item size estimates work, you might need to
    // change NON_INCR_MIN_CGU_SIZE as well.
    pub fn size_estimate(&self, tcx: TyCtxt<'tcx>) -> usize {
        match *self {
            MonoItem::Fn(instance) => tcx.size_estimate(instance),
            // Conservatively estimate the size of a static declaration or
            // assembly item to be 1.
            MonoItem::Static(_) | MonoItem::GlobalAsm(_) => 1,
        }
    }

    pub fn is_generic_fn(&self) -> bool {
        match self {
            MonoItem::Fn(instance) => instance.args.non_erasable_generics().next().is_some(),
            MonoItem::Static(..) | MonoItem::GlobalAsm(..) => false,
        }
    }

    pub fn symbol_name(&self, tcx: TyCtxt<'tcx>) -> SymbolName<'tcx> {
        match *self {
            MonoItem::Fn(instance) => tcx.symbol_name(instance),
            MonoItem::Static(def_id) => tcx.symbol_name(Instance::mono(tcx, def_id)),
            MonoItem::GlobalAsm(item_id) => {
                tcx.symbol_name(Instance::mono(tcx, item_id.owner_id.to_def_id()))
            }
        }
    }

    pub fn instantiation_mode(&self, tcx: TyCtxt<'tcx>) -> InstantiationMode {
        // The case handling here is written in the same style as cross_crate_inlinable, we first
        // handle the cases where we must use a particular instantiation mode, then cascade down
        // through a sequence of heuristics.

        // The first thing we do is detect MonoItems which we must instantiate exactly once in the
        // whole program.

        // Statics and global_asm! must be instantiated exactly once.
        let instance = match *self {
            MonoItem::Fn(instance) => instance,
            MonoItem::Static(..) | MonoItem::GlobalAsm(..) => {
                return InstantiationMode::GloballyShared { may_conflict: false };
            }
        };

        // Similarly, the executable entrypoint must be instantiated exactly once.
        if tcx.is_entrypoint(instance.def_id()) {
            return InstantiationMode::GloballyShared { may_conflict: false };
        }

        // If the function is #[naked] or contains any other attribute that requires exactly-once
        // instantiation:
        // We emit an unused_attributes lint for this case, which should be kept in sync if possible.
        let codegen_fn_attrs = tcx.codegen_instance_attrs(instance.def);
        if codegen_fn_attrs.contains_extern_indicator()
            || codegen_fn_attrs.flags.contains(CodegenFnAttrFlags::NAKED)
        {
            return InstantiationMode::GloballyShared { may_conflict: false };
        }

        // This is technically a heuristic even though it's in the "not a heuristic" part of
        // instantiation mode selection.
        // It is surely possible to untangle this; the root problem is that the way we instantiate
        // InstanceKind other than Item is very complicated.
        //
        // The fallback case is to give everything else GloballyShared at OptLevel::No and
        // LocalCopy at all other opt levels. This is a good default, except for one specific build
        // configuration: Optimized incremental builds.
        // In the current compiler architecture there is a fundamental tension between
        // optimizations (which want big CGUs with as many things LocalCopy as possible) and
        // incrementality (which wants small CGUs with as many things GloballyShared as possible).
        // The heuristics implemented here do better than a completely naive approach in the
        // compiler benchmark suite, but there is no reason to believe they are optimal.
        if let InstanceKind::Shim(ShimKind::DropGlue(_, Some(ty))) = instance.def {
            if tcx.sess.opts.optimize == OptLevel::No {
                return InstantiationMode::GloballyShared { may_conflict: false };
            }
            if tcx.sess.opts.incremental.is_none() {
                return InstantiationMode::LocalCopy;
            }
            return opt_incr_drop_glue_mode(tcx, ty);
        }

        // We need to ensure that we do not decide the InstantiationMode of an exported symbol is
        // LocalCopy. Since exported symbols are computed based on the output of
        // cross_crate_inlinable, we are beholden to our previous decisions.
        //
        // Note that just like above, this check for requires_inline is technically a heuristic
        // even though it's in the "not a heuristic" part of instantiation mode selection.
        if !tcx.cross_crate_inlinable(instance.def_id()) && !instance.def.requires_inline(tcx) {
            return InstantiationMode::GloballyShared { may_conflict: false };
        }

        // Beginning of heuristics. The handling of link-dead-code and inline(always) are QoL only,
        // the compiler should not crash and linkage should work, but codegen may be undesirable.

        // -Clink-dead-code was given an unfortunate name; the point of the flag is to assist
        // coverage tools which rely on having every function in the program appear in the
        // generated code. If we select LocalCopy, functions which are not used because they are
        // missing test coverage will disappear from such coverage reports, defeating the point.
        // Note that -Cinstrument-coverage does not require such assistance from us, only coverage
        // tools implemented without compiler support ironically require a special compiler flag.
        if tcx.sess.link_dead_code() {
            return InstantiationMode::GloballyShared { may_conflict: true };
        }

        // To ensure that #[inline(always)] can be inlined as much as possible, especially in unoptimized
        // builds, we always select LocalCopy.
        if codegen_fn_attrs.inline.always() {
            return InstantiationMode::LocalCopy;
        }

        // #[inline(never)] functions in general are poor candidates for inlining and thus since
        // LocalCopy generally increases code size for the benefit of optimizations from inlining,
        // we want to give them GloballyShared codegen.
        // The slight problem is that generic functions need to always support cross-crate
        // compilation, so all previous stages of the compiler are obligated to treat generic
        // functions the same as those that unconditionally get LocalCopy codegen. It's only when
        // we get here that we can at least not codegen a #[inline(never)] generic function in all
        // of our CGUs.
        if let InlineAttr::Never = codegen_fn_attrs.inline
            && self.is_generic_fn()
        {
            return InstantiationMode::GloballyShared { may_conflict: true };
        }

        // The fallthrough case is to generate LocalCopy for all optimized builds, and
        // GloballyShared with conflict prevention when optimizations are disabled.
        match tcx.sess.opts.optimize {
            OptLevel::No => InstantiationMode::GloballyShared { may_conflict: true },
            _ => InstantiationMode::LocalCopy,
        }
    }

    pub fn explicit_linkage(&self, tcx: TyCtxt<'tcx>) -> Option<Linkage> {
        let instance_kind = match *self {
            MonoItem::Fn(ref instance) => instance.def,
            MonoItem::Static(def_id) => InstanceKind::Item(def_id),
            MonoItem::GlobalAsm(..) => return None,
        };

        tcx.codegen_instance_attrs(instance_kind).linkage
    }

    /// Returns `true` if this instance is instantiable - whether it has no unsatisfied
    /// predicates.
    ///
    /// In order to codegen an item, all of its predicates must hold, because
    /// otherwise the item does not make sense. Type-checking ensures that
    /// the predicates of every item that is *used by* a valid item *do*
    /// hold, so we can rely on that.
    ///
    /// However, we codegen collector roots (reachable items) and functions
    /// in vtables when they are seen, even if they are not used, and so they
    /// might not be instantiable. For example, a programmer can define this
    /// public function:
    ///
    ///     pub fn foo<'a>(s: &'a mut ()) where &'a mut (): Clone {
    ///         <&mut () as Clone>::clone(&s);
    ///     }
    ///
    /// That function can't be codegened, because the method `<&mut () as Clone>::clone`
    /// does not exist. Luckily for us, that function can't ever be used,
    /// because that would require for `&'a mut (): Clone` to hold, so we
    /// can just not emit any code, or even a linker reference for it.
    ///
    /// Similarly, if a vtable method has such a signature, and therefore can't
    /// be used, we can just not emit it and have a placeholder (a null pointer,
    /// which will never be accessed) in its place.
    pub fn is_instantiable(&self, tcx: TyCtxt<'tcx>) -> bool {
        debug!("is_instantiable({:?})", self);
        let (def_id, args) = match *self {
            MonoItem::Fn(ref instance) => (instance.def_id(), instance.args),
            MonoItem::Static(def_id) => (def_id, GenericArgs::empty()),
            // global asm never has predicates
            MonoItem::GlobalAsm(..) => return true,
        };

        !tcx.instantiate_and_check_impossible_clauses((def_id, args))
    }

    pub fn local_span(&self, tcx: TyCtxt<'tcx>) -> Option<Span> {
        match *self {
            MonoItem::Fn(Instance { def, .. }) => def.def_id().as_local(),
            MonoItem::Static(def_id) => def_id.as_local(),
            MonoItem::GlobalAsm(item_id) => Some(item_id.owner_id.def_id),
        }
        .map(|def_id| tcx.def_span(def_id))
    }

    // Only used by rustc_codegen_cranelift
    pub fn codegen_dep_node(&self, tcx: TyCtxt<'tcx>) -> DepNode {
        make_compile_mono_item(tcx, self)
    }

    /// Returns the item's `CrateNum`
    pub fn krate(&self) -> CrateNum {
        match self {
            MonoItem::Fn(instance) => instance.def_id().krate,
            MonoItem::Static(def_id) => def_id.krate,
            MonoItem::GlobalAsm(..) => LOCAL_CRATE,
        }
    }

    /// Returns the item's `DefId`
    pub fn def_id(&self) -> DefId {
        match *self {
            MonoItem::Fn(Instance { def, .. }) => def.def_id(),
            MonoItem::Static(def_id) => def_id,
            MonoItem::GlobalAsm(item_id) => item_id.owner_id.to_def_id(),
        }
    }
}

impl<'tcx> MonoItem<'tcx> {
    /// Whether downstream crates can use this instance instead of their own. This does not look at
    /// the linkage and visibility.
    pub fn is_exportable_generic(&self, tcx: TyCtxt<'tcx>) -> bool {
        let MonoItem::Fn(instance) = *self else { return false };
        // `inline(never)` functions are shared even without share-generics.
        if !tcx.sess.opts.share_generics()
            && tcx.codegen_fn_attrs(instance.def_id()).inline != InlineAttr::Never
        {
            return false;
        }

        // Types that downstream crates cannot name are a reason not to export an instance.
        let is_local_to_current_crate = |ty: Ty<'tcx>| {
            let root_def_id = match ty.peel_refs().kind() {
                ty::Closure(def_id, _)
                | ty::FnDef(def_id, _)
                | ty::Coroutine(def_id, _)
                | ty::CoroutineClosure(def_id, _)
                | ty::CoroutineWitness(def_id, _) => def_id,
                _ => return false,
            };
            root_def_id.as_local().is_some_and(|def_id| tcx.is_unreachable_local_definition(def_id))
        };
        let is_instantiable = |ty: Ty<'tcx>| {
            ty.walk().all(|arg| arg.as_type().is_none_or(|ty| !is_local_to_current_crate(ty)))
        };
        let args = instance.args;
        match instance.def {
            InstanceKind::Item(def_id) => {
                args.non_erasable_generics().next().is_some()
                    && args.types().all(is_instantiable)
                    && is_instantiable(tcx.type_of(def_id).skip_binder())
            }
            // The definition of drop glue is in libcore.
            InstanceKind::Shim(ShimKind::DropGlue(_, Some(ty))) => match ty.kind() {
                ty::Adt(_, args) | ty::Closure(_, args) => args.types().all(is_instantiable),
                _ => true,
            },
            InstanceKind::Shim(ShimKind::AsyncDropGlueCtor(..) | ShimKind::AsyncDropGlue(..)) => {
                true
            }
            _ => false,
        }
    }

    /// How an item for which `is_exportable_generic` is true is exported.
    pub fn exported_generic_symbol(&self) -> (ExportedSymbol<'tcx>, SymbolExportInfo) {
        let MonoItem::Fn(instance) = *self else { bug!("{self:?} is not generic") };
        let symbol = match instance.def {
            InstanceKind::Item(def_id) => ExportedSymbol::Generic(def_id, instance.args),
            InstanceKind::Shim(ShimKind::DropGlue(_, Some(ty))) => ExportedSymbol::DropGlue(ty),
            InstanceKind::Shim(ShimKind::AsyncDropGlueCtor(_, ty)) => {
                ExportedSymbol::AsyncDropGlueCtorShim(ty)
            }
            InstanceKind::Shim(ShimKind::AsyncDropGlue(def_id, ty)) => {
                ExportedSymbol::AsyncDropGlue(def_id, ty)
            }
            _ => bug!("{self:?} is not an exported generic symbol"),
        };
        // `rustc_std_internal_symbol` is false, generic functions must not be marked with this
        // attribute.
        let info = SymbolExportInfo {
            level: SymbolExportLevel::Rust,
            kind: SymbolExportKind::Text,
            used: false,
            rustc_std_internal_symbol: false,
        };
        (symbol, info)
    }
}

impl<'tcx> fmt::Display for MonoItem<'tcx> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            MonoItem::Fn(instance) => write!(f, "fn {instance}"),
            MonoItem::Static(def_id) => {
                write!(f, "static {}", Instance::new_raw(def_id, GenericArgs::empty()))
            }
            MonoItem::GlobalAsm(..) => write!(f, "global_asm"),
        }
    }
}

impl ToStableHashKey for MonoItem<'_> {
    type KeyType = Fingerprint;

    fn to_stable_hash_key<Hcx: StableHashCtxt>(&self, hcx: &mut Hcx) -> Self::KeyType {
        let mut hasher = StableHasher::new();
        self.stable_hash(hcx, &mut hasher);
        hasher.finish()
    }
}

#[derive(Debug, StableHash, Copy, Clone)]
pub struct MonoItemPartitions<'tcx> {
    pub codegen_units: &'tcx [CodegenUnit<'tcx>],
    pub all_mono_items: &'tcx CodegenedDefs,
}

/// The definitions of all mono items that are functions or statics.
#[derive(Debug, StableHash)]
pub enum CodegenedDefs {
    DefIds(DefIdSet),
    /// Incremental collection does not need the `DefId`s.
    Hashes(UnordSet<DefPathHash>),
}

impl CodegenedDefs {
    pub fn contains(&self, tcx: TyCtxt<'_>, def_id: DefId) -> bool {
        match self {
            CodegenedDefs::DefIds(set) => set.contains(&def_id),
            CodegenedDefs::Hashes(set) => set.contains(&tcx.def_path_hash(def_id)),
        }
    }
}

pub struct CodegenUnit<'tcx> {
    /// A name for this CGU. Incremental compilation requires that
    /// name be unique amongst **all** crates. Therefore, it should
    /// contain something unique to this crate (e.g., a module path)
    /// as well as the crate name and disambiguator.
    name: Symbol,

    /// Symbol name for this CGU. Backend may emit symbols prefixed with this name
    /// and assume uniqueness.
    symbol_name: Option<Symbol>,

    items: OnceLock<FxIndexMap<MonoItem<'tcx>, MonoItemData>>,
    /// Incremental partitioning: what `items` is built from when it is needed.
    lazy_items: Option<LazyCguItems<'tcx>>,
    /// Computed on first use, after the CGU is finished.
    stable_hash: OnceLock<Fingerprint>,
    size_estimate: usize,
    primary: bool,
    /// True if this is CGU is used to hold code coverage information for dead code,
    /// false otherwise.
    is_code_coverage_dead_code_cgu: bool,
}

struct LazyCguItems<'tcx> {
    items: &'tcx LazyMonoItems<'tcx>,
    members: Vec<(u32, MonoItemData)>,
}

impl fmt::Debug for CodegenUnit<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CodegenUnit")
            .field("name", &self.name)
            .field("items", &self.item_count())
            .field("size_estimate", &self.size_estimate)
            .finish_non_exhaustive()
    }
}

impl StableHash for CodegenUnit<'_> {
    fn stable_hash<Hcx: StableHashCtxt>(&self, hcx: &mut Hcx, hasher: &mut StableHasher) {
        let CodegenUnit {
            name,
            symbol_name,
            ref items,
            ref lazy_items,
            ref stable_hash,
            size_estimate,
            primary,
            is_code_coverage_dead_code_cgu,
        } = *self;
        let hash = stable_hash.get_or_init(|| {
            let mut hasher = StableHasher::new();
            name.stable_hash(hcx, &mut hasher);
            symbol_name.stable_hash(hcx, &mut hasher);
            if let Some(lazy) = lazy_items {
                lazy.members.len().stable_hash(hcx, &mut hasher);
                for &(node, data) in &lazy.members {
                    lazy.items.key(node).stable_hash(hcx, &mut hasher);
                    data.stable_hash(hcx, &mut hasher);
                }
            } else {
                items.get().stable_hash(hcx, &mut hasher);
            }
            size_estimate.stable_hash(hcx, &mut hasher);
            primary.stable_hash(hcx, &mut hasher);
            is_code_coverage_dead_code_cgu.stable_hash(hcx, &mut hasher);
            hasher.finish()
        });
        hash.stable_hash(hcx, hasher);
    }
}

/// Auxiliary info about a `MonoItem`.
#[derive(Copy, Clone, PartialEq, Debug, StableHash, TyEncodable, TyDecodable)]
pub struct MonoItemData {
    /// A cached copy of the result of `MonoItem::instantiation_mode`, where
    /// `GloballyShared` maps to `false` and `LocalCopy` maps to `true`.
    pub inlined: bool,

    pub linkage: Linkage,
    pub visibility: Visibility,

    /// A cached copy of the result of `MonoItem::size_estimate`.
    pub size_estimate: usize,

    /// Hash of the symbol name, or 0 if incremental collection is off.
    pub symbol_hash: u64,
}

/// Specifies the symbol visibility with regards to dynamic linking.
///
/// Visibility doesn't have any effect when linkage is internal.
///
/// DSO means dynamic shared object, that is a dynamically linked executable or dylib.
#[derive(Copy, Clone, PartialEq, Hash, Debug, StableHash, TyEncodable, TyDecodable)]
pub enum Visibility {
    /// Export the symbol from the DSO and apply overrides of the symbol by outside DSOs to within
    /// the DSO if the object file format supports this.
    Default,
    /// Hide the symbol outside of the defining DSO even when external linkage is used to export it
    /// from the object file.
    Hidden,
    /// Export the symbol from the DSO, but don't apply overrides of the symbol by outside DSOs to
    /// within the DSO. Equivalent to default visibility with object file formats that don't support
    /// overriding exported symbols by another DSO.
    Protected,
}

impl From<SymbolVisibility> for Visibility {
    fn from(value: SymbolVisibility) -> Self {
        match value {
            SymbolVisibility::Hidden => Visibility::Hidden,
            SymbolVisibility::Protected => Visibility::Protected,
            SymbolVisibility::Interposable => Visibility::Default,
        }
    }
}

impl<'tcx> CodegenUnit<'tcx> {
    #[inline]
    pub fn new(name: Symbol) -> CodegenUnit<'tcx> {
        CodegenUnit {
            name,
            symbol_name: None,
            items: OnceLock::from(FxIndexMap::default()),
            lazy_items: None,
            stable_hash: OnceLock::new(),
            size_estimate: 0,
            primary: false,
            is_code_coverage_dead_code_cgu: false,
        }
    }

    pub fn name(&self) -> Symbol {
        self.name
    }

    pub fn set_name(&mut self, name: Symbol) {
        self.name = name;
    }

    pub fn is_primary(&self) -> bool {
        self.primary
    }

    pub fn make_primary(&mut self) {
        self.primary = true;
    }

    /// A codegen unit whose items are only known by their number in the mono item graph.
    pub fn new_lazy(
        name: Symbol,
        items: &'tcx LazyMonoItems<'tcx>,
        members: Vec<(u32, MonoItemData)>,
        size_estimate: usize,
    ) -> CodegenUnit<'tcx> {
        CodegenUnit {
            items: OnceLock::new(),
            lazy_items: Some(LazyCguItems { items, members }),
            size_estimate,
            ..CodegenUnit::new(name)
        }
    }

    /// Only good for its name and size, see the `codegen_unit_list` query.
    pub fn new_without_items(name: Symbol, size_estimate: usize) -> CodegenUnit<'tcx> {
        CodegenUnit { size_estimate, ..CodegenUnit::new(name) }
    }

    pub fn items(&self) -> &FxIndexMap<MonoItem<'tcx>, MonoItemData> {
        self.items.get_or_init(|| {
            let lazy = self.lazy_items.as_ref().unwrap();
            lazy.members.iter().map(|&(node, data)| (lazy.items.get(node), data)).collect()
        })
    }

    pub fn items_mut(&mut self) -> &mut FxIndexMap<MonoItem<'tcx>, MonoItemData> {
        self.items();
        self.lazy_items = None;
        self.items.get_mut().unwrap()
    }

    pub fn item_count(&self) -> usize {
        match &self.lazy_items {
            Some(lazy) => lazy.members.len(),
            None => self.items().len(),
        }
    }

    /// The items of a lazy unit, by their number in the mono item graph.
    pub fn graph_nodes(&self) -> Option<&[(u32, MonoItemData)]> {
        self.lazy_items.as_ref().map(|lazy| &lazy.members[..])
    }

    /// Calls `f` for the items that `filter` accepts, without decoding other items.
    pub fn for_each_item(
        &self,
        filter: impl Fn(&MonoItemData) -> bool,
        mut f: impl FnMut(MonoItem<'tcx>, MonoItemData),
    ) {
        match &self.lazy_items {
            Some(lazy) => {
                for &(node, data) in &lazy.members {
                    if filter(&data) {
                        f(lazy.items.get(node), data);
                    }
                }
            }
            None => {
                for (&item, &data) in self.items() {
                    if filter(&data) {
                        f(item, data);
                    }
                }
            }
        }
    }

    pub fn is_code_coverage_dead_code_cgu(&self) -> bool {
        self.is_code_coverage_dead_code_cgu
    }

    /// Marks this CGU as the one used to contain code coverage information for dead code.
    pub fn make_code_coverage_dead_code_cgu(&mut self) {
        self.is_code_coverage_dead_code_cgu = true;
    }

    pub fn symbol_name(&self) -> Symbol {
        self.symbol_name.expect("CGU symbol name accessed before setting")
    }

    pub fn set_symbol_name(&mut self, name: Symbol) {
        self.symbol_name = Some(name);
    }

    pub fn mangle_name(human_readable_name: &str) -> BaseNString {
        let mut hasher = StableHasher::new();
        human_readable_name.hash(&mut hasher);
        let hash: Hash128 = hasher.finish();
        hash.as_u128().to_base_fixed_len(CASE_INSENSITIVE)
    }

    pub fn shorten_name(human_readable_name: &str) -> Cow<'_, str> {
        // Set a limit a somewhat below the common platform limits for file names.
        const MAX_CGU_NAME_LENGTH: usize = 200;
        const TRUNCATED_NAME_PREFIX: &str = "-trunc-";
        if human_readable_name.len() > MAX_CGU_NAME_LENGTH {
            let mangled_name = Self::mangle_name(human_readable_name);
            // Determine a safe byte offset to truncate the name to
            let truncate_to = human_readable_name.floor_char_boundary(
                MAX_CGU_NAME_LENGTH - TRUNCATED_NAME_PREFIX.len() - mangled_name.len(),
            );
            format!(
                "{}{}{}",
                &human_readable_name[..truncate_to],
                TRUNCATED_NAME_PREFIX,
                mangled_name
            )
            .into()
        } else {
            // If the name is short enough, we can just return it as is.
            human_readable_name.into()
        }
    }

    pub fn compute_size_estimate(&mut self) {
        // The size of a codegen unit as the sum of the sizes of the items
        // within it.
        self.size_estimate = self.items().values().map(|data| data.size_estimate).sum();
    }

    /// Should only be called if [`compute_size_estimate`] has previously been called.
    ///
    /// [`compute_size_estimate`]: Self::compute_size_estimate
    #[inline]
    pub fn size_estimate(&self) -> usize {
        // Items are never zero-sized, so if we have items the estimate must be
        // non-zero, unless we forgot to call `compute_size_estimate` first.
        assert!(self.item_count() == 0 || self.size_estimate != 0);
        self.size_estimate
    }

    pub fn contains_item(&self, item: &MonoItem<'tcx>) -> bool {
        self.items().contains_key(item)
    }

    pub fn work_product_id(&self) -> WorkProductId {
        WorkProductId::from_cgu_name(self.name().as_str())
    }

    pub fn previous_work_product(&self, tcx: TyCtxt<'_>) -> WorkProduct {
        let work_product_id = self.work_product_id();
        tcx.dep_graph
            .previous_work_product(&work_product_id)
            .unwrap_or_else(|| panic!("Could not find work-product for CGU `{}`", self.name()))
    }

    pub fn items_in_deterministic_order(
        &self,
        tcx: TyCtxt<'tcx>,
    ) -> Vec<(MonoItem<'tcx>, MonoItemData)> {
        // The codegen tests rely on items being process in the same order as
        // they appear in the file, so for local items, we sort by span first
        #[derive(PartialEq, Eq, PartialOrd, Ord)]
        struct ItemSortKey<'tcx>(Option<OrdSpan>, SymbolName<'tcx>);

        // We only want to take HirIds of user-defines instances into account.
        // The others don't matter for the codegen tests and can even make item
        // order unstable.
        fn local_item_id<'tcx>(item: MonoItem<'tcx>) -> Option<DefId> {
            match item {
                MonoItem::Fn(ref instance) => match instance.def {
                    InstanceKind::Item(def) => def.as_local().map(|_| def),
                    InstanceKind::Intrinsic(..)
                    | InstanceKind::LlvmIntrinsic(..)
                    | InstanceKind::Virtual(..)
                    | InstanceKind::Shim(ShimKind::VTable(..))
                    | InstanceKind::Shim(ShimKind::Reify(..))
                    | InstanceKind::Shim(ShimKind::FnPtr(..))
                    | InstanceKind::Shim(ShimKind::ClosureOnce { .. })
                    | InstanceKind::Shim(ShimKind::ConstructCoroutineInClosure { .. })
                    | InstanceKind::Shim(ShimKind::DropGlue(..))
                    | InstanceKind::Shim(ShimKind::Clone(..))
                    | InstanceKind::Shim(ShimKind::ThreadLocal(..))
                    | InstanceKind::Shim(ShimKind::FnAddrAsPtr(..))
                    | InstanceKind::Shim(ShimKind::FnPtrFromPtr(..))
                    | InstanceKind::Shim(ShimKind::FnStaticInstance(..))
                    | InstanceKind::Shim(ShimKind::FnStaticAsPtr(..))
                    | InstanceKind::Shim(ShimKind::AsyncDropGlue(..))
                    | InstanceKind::Shim(ShimKind::FutureDropPoll(..))
                    | InstanceKind::Shim(ShimKind::AsyncDropGlueCtor(..)) => None,
                },
                MonoItem::Static(def_id) => def_id.as_local().map(|_| def_id),
                MonoItem::GlobalAsm(item_id) => Some(item_id.owner_id.def_id.to_def_id()),
            }
        }
        fn item_sort_key<'tcx>(tcx: TyCtxt<'tcx>, item: MonoItem<'tcx>) -> ItemSortKey<'tcx> {
            ItemSortKey(
                local_item_id(item).and_then(|def_id| {
                    tcx.def_span(def_id).find_ancestor_not_from_macro().map(OrdSpan)
                }),
                item.symbol_name(tcx),
            )
        }

        let mut items: Vec<_> = self.items().iter().map(|(&i, &data)| (i, data)).collect();
        if !tcx.sess.opts.unstable_opts.codegen_source_order {
            // In this case, we do not need to keep the items in any specific order, as the input
            // is already deterministic.
            //
            // However, it seems that moving related things (such as different
            // monomorphizations of the same function) close to one another is actually beneficial
            // for LLVM performance.
            // LLVM will codegen the items in the order we pass them to it, and when it handles
            // similar things in succession, it seems that it leads to better cache utilization,
            // less branch mispredictions and in general to better performance.
            // For example, if we have functions `a`, `c::<u32>`, `b`, `c::<i16>`, `d` and
            // `c::<bool>`, it seems that it helps LLVM's performance to codegen the three `c`
            // instantiations right after one another, as they will likely reference similar types,
            // call similar functions, etc.
            //
            // See https://github.com/rust-lang/rust/pull/145358 for more details.
            //
            // Sorting by symbol name should not incur any new non-determinism.
            items.sort_by_cached_key(|&(i, _)| i.symbol_name(tcx));
        } else {
            items.sort_by_cached_key(|&(i, _)| item_sort_key(tcx, i));
        }
        items
    }

    pub fn codegen_dep_node(&self, tcx: TyCtxt<'tcx>) -> DepNode {
        make_compile_codegen_unit(tcx, self.name())
    }
}

impl ToStableHashKey for CodegenUnit<'_> {
    type KeyType = String;

    fn to_stable_hash_key<Hcx>(&self, _: &mut Hcx) -> Self::KeyType {
        // Codegen unit names are conceptually required to be stable across
        // compilation session so that object file names match up.
        self.name.to_string()
    }
}

impl<'tcx> TyCtxt<'tcx> {
    /// Experimental incremental mono item collection, enabled with `-Zincremental-mono-items` in
    /// incremental builds.
    pub fn mono_incr_enabled(self) -> bool {
        self.sess.opts.incremental.is_some()
            && rustc_data_structures::incr_experiments::mono_items()
    }

    /// The result of collecting and partitioning mono items. Incremental collection has its own
    /// query, because it tracks its dependencies.
    pub fn mono_item_partitions(self) -> MonoItemPartitions<'tcx> {
        if self.mono_incr_enabled() {
            self.mono_item_partitions_incr(())
        } else {
            self.collect_and_partition_mono_items(())
        }
    }

    /// CGU names should fulfill the following requirements:
    /// - They should be able to act as a file name on any kind of file system
    /// - They should not collide with other CGU names, even for different versions
    ///   of the same crate.
    ///
    /// Consequently, we don't use special characters except for '.' and '-' and we
    /// prefix each name with the crate-name and crate-disambiguator.
    ///
    /// This function will build CGU names of the form:
    ///
    /// ```text
    /// <crate-name>.<crate-disambiguator>[-in-<local-crate-id>](-<component>)*[.<special-suffix>]
    /// <local-crate-id> = <local-crate-name>.<local-crate-disambiguator>
    /// ```
    ///
    /// The '.' before `<special-suffix>` makes sure that names with a special
    /// suffix can never collide with a name built out of regular Rust
    /// identifiers (e.g., module paths).
    pub fn build_cgu_name<I, C, S>(
        self,
        cnum: CrateNum,
        components: I,
        special_suffix: Option<S>,
    ) -> Symbol
    where
        I: IntoIterator<Item = C>,
        C: fmt::Display,
        S: fmt::Display,
    {
        let cgu_name = self.build_cgu_name_no_mangle(cnum, components, special_suffix);

        if self.sess.opts.unstable_opts.human_readable_cgu_names {
            Symbol::intern(&CodegenUnit::shorten_name(cgu_name.as_str()))
        } else {
            Symbol::intern(&CodegenUnit::mangle_name(cgu_name.as_str()))
        }
    }

    /// Same as `CodegenUnit::build_cgu_name()` but will never mangle the
    /// resulting name.
    pub fn build_cgu_name_no_mangle<I, C, S>(
        self,
        cnum: CrateNum,
        components: I,
        special_suffix: Option<S>,
    ) -> Symbol
    where
        I: IntoIterator<Item = C>,
        C: fmt::Display,
        S: fmt::Display,
    {
        use std::fmt::Write;

        let mut cgu_name = String::with_capacity(128);

        // Start out with the crate name and disambiguator

        // Whenever the cnum is not LOCAL_CRATE we also mix in the
        // local crate's ID. Otherwise there can be collisions between CGUs
        // instantiating stuff for upstream crates.
        let stable_crate_id = self.stable_crate_id(LOCAL_CRATE);
        let local_crate_id = if cnum != LOCAL_CRATE {
            format_args!("-in-{}.{stable_crate_id:08x}", self.crate_name(LOCAL_CRATE))
        } else {
            format_args!("")
        };

        let crate_prefix =
            format_args!("{}.{stable_crate_id:08x}{local_crate_id}", self.crate_name(cnum));

        write!(cgu_name, "{crate_prefix}").unwrap();

        // Add the components
        for component in components {
            write!(cgu_name, "-{component}").unwrap();
        }

        if let Some(special_suffix) = special_suffix {
            // We add a dot in here so it cannot clash with anything in a regular
            // Rust identifier
            write!(cgu_name, ".{special_suffix}").unwrap();
        }

        Symbol::intern(&cgu_name)
    }
}

/// See module-level docs of `rustc_monomorphize::collector` on some context for "mentioned" items.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, StableHash, TyEncodable, TyDecodable)]
pub enum CollectionMode {
    /// Collect items that are used, i.e., actually needed for codegen.
    ///
    /// Which items are used can depend on optimization levels, as MIR optimizations can remove
    /// uses.
    UsedItems,
    /// Collect items that are mentioned. The goal of this mode is that it is independent of
    /// optimizations: the set of "mentioned" items is computed before optimizations are run.
    ///
    /// The exact contents of this set are *not* a stable guarantee. (For instance, it is currently
    /// computed after drop-elaboration. If we ever do some optimizations even in debug builds, we
    /// might decide to run them before computing mentioned items.) The key property of this set is
    /// that it is optimization-independent.
    MentionedItems,
}

/// Experimental incremental mono item collection (`-Zincremental-mono-items`): the mono item graph
/// of a session, persisted in the incremental cache so that the next session can reuse the edges of
/// every node whose `items_of_instance` result is unchanged (green) instead of loading or
/// recomputing them.
#[derive(Debug, Default)]
pub struct MonoGraph<'tcx> {
    /// Node table. Edges are indices into this table.
    pub items: LazyMonoItems<'tcx>,
    /// The nodes collected in "used" mode, in a deterministic order: first those the previous
    /// session had, in the same order, then new ones sorted by stable hash.
    pub used: Vec<u32>,
    /// One entry per `(node, mode)` pair the collector processed.
    pub slots: Vec<MonoGraphSlot>,
    /// Indexed by node: the placement info of used items. `None` for nodes that are only
    /// mentioned.
    pub info: Vec<Option<MonoItemPlacementInfo>>,
    /// The codegen units before merging, sorted by name, with their items (nodes) in order.
    pub cgus: Vec<(Symbol, Vec<u32>)>,
    /// What the previous session stored.
    old: StoredMonoGraph,
    new: OnceLock<StoredMonoGraph>,
}

/// Where the parts of a [`MonoGraph`] are in the cache file.
#[derive(Debug, Default, TyEncodable, TyDecodable)]
struct StoredMonoGraph {
    nodes: StoredTable,
    used: StoredTable,
    slots: StoredTable,
    cgus: StoredTable,
}

/// A table that is stored in chunks, so that a session that appends to the previous cache file only
/// writes the chunks that changed.
#[derive(Debug, Default, TyEncodable, TyDecodable)]
struct StoredTable {
    len: usize,
    /// Hash of the contents and position of every chunk.
    chunks: Vec<(Fingerprint, u64)>,
}

impl StoredTable {
    const NODES: usize = 64;
    const USED: usize = 512;
    const SLOTS: usize = 32;
    const CGUS: usize = 2;

    /// Writes `len` values. `self` is the table of the previous session.
    fn update<'tcx>(
        &self,
        e: &mut CacheEncoder<'tcx>,
        len: usize,
        chunk_len: usize,
        mut hash: impl FnMut(usize, &mut StableHasher),
        mut encode: impl FnMut(usize, &mut CacheEncoder<'tcx>),
    ) -> StoredTable {
        let chunks = (0..len)
            .step_by(chunk_len)
            .enumerate()
            .map(|(chunk, start)| {
                let values = start..len.min(start + chunk_len);
                let mut hasher = StableHasher::new();
                values.len().hash(&mut hasher);
                values.clone().for_each(|i| hash(i, &mut hasher));
                let fingerprint: Fingerprint = hasher.finish();
                if e.is_append()
                    && let Some(&old) = self.chunks.get(chunk)
                    && old.0 == fingerprint
                {
                    return old;
                }
                let position = e.position() as u64;
                values.for_each(|i| encode(i, e));
                (fingerprint, position)
            })
            .collect();
        StoredTable { len, chunks }
    }

    fn decode<'tcx, T>(&self, tcx: TyCtxt<'tcx>, chunk_len: usize, mut f: impl FnMut(T))
    where
        T: for<'a> Decodable<CacheDecoder<'a, 'tcx>>,
    {
        let cache = tcx.query_system.on_disk_cache.as_ref().unwrap();
        for (chunk, &(_, position)) in self.chunks.iter().enumerate() {
            let len = chunk_len.min(self.len - chunk * chunk_len);
            cache.decode_many_at(tcx, position, len, &mut f);
        }
    }
}

impl<'tcx> MonoGraph<'tcx> {
    /// Writes everything that is not in the file that `e` continues. This has to happen before the
    /// graph itself is encoded, which only stores where the parts are.
    pub fn encode_parts(&self, e: &mut CacheEncoder<'tcx>) {
        let MonoGraph { items, used, slots, info, cgus, old, new } = self;
        let positions = items.encode_items(e);

        // Symbols have different numbers in every session.
        let mut names: FxHashMap<Symbol, Fingerprint> = Default::default();
        let mut name_hash = |name: Symbol| {
            *names.entry(name).or_insert_with(|| {
                let mut hasher = StableHasher::new();
                name.as_str().hash(&mut hasher);
                hasher.finish()
            })
        };

        let stored = StoredMonoGraph {
            nodes: old.nodes.update(
                e,
                items.len(),
                StoredTable::NODES,
                |i, hasher| {
                    (items.keys[i], items.defs[i], positions[i]).hash(hasher);
                    info[i].is_some().hash(hasher);
                    if let Some(info) = info[i] {
                        let MonoItemPlacementInfo {
                            inlined,
                            cgu_name,
                            linkage,
                            visibility,
                            can_be_internalized,
                            size_estimate,
                            symbol_hash,
                            exportable_generic,
                        } = info;
                        cgu_name.map(&mut name_hash).hash(hasher);
                        (inlined, linkage, visibility, can_be_internalized).hash(hasher);
                        (size_estimate, symbol_hash, exportable_generic).hash(hasher);
                    }
                },
                |i, e| {
                    items.keys[i].encode(e);
                    items.defs[i].encode(e);
                    positions[i].encode(e);
                    info[i].encode(e);
                },
            ),
            used: old.used.update(
                e,
                used.len(),
                StoredTable::USED,
                |i, hasher| used[i].hash(hasher),
                |i, e| used[i].encode(e),
            ),
            slots: old.slots.update(
                e,
                slots.len(),
                StoredTable::SLOTS,
                |i, hasher| slots[i].hash(hasher),
                |i, e| slots[i].encode(e),
            ),
            cgus: old.cgus.update(
                e,
                cgus.len(),
                StoredTable::CGUS,
                |i, hasher| {
                    name_hash(cgus[i].0).hash(hasher);
                    cgus[i].1.hash(hasher);
                },
                |i, e| cgus[i].encode(e),
            ),
        };
        new.set(stored).unwrap();
    }
}

impl<'tcx> Encodable<CacheEncoder<'tcx>> for MonoGraph<'tcx> {
    fn encode(&self, e: &mut CacheEncoder<'tcx>) {
        self.new.get().expect("the parts are encoded before the graph").encode(e);
    }
}

impl<'tcx> Decodable<CacheDecoder<'_, 'tcx>> for MonoGraph<'tcx> {
    fn decode(d: &mut CacheDecoder<'_, 'tcx>) -> Self {
        let tcx = rustc_type_ir::InternerDecoder::interner(d);
        let old: StoredMonoGraph = Decodable::decode(d);
        let n = old.nodes.len;
        let mut items = LazyMonoItems {
            tcx: Some(tcx),
            keys: Vec::with_capacity(n),
            defs: Vec::with_capacity(n),
            positions: Vec::with_capacity(n),
            values: (0..n).map(|_| OnceLock::new()).collect(),
        };
        let mut info = Vec::with_capacity(n);
        old.nodes.decode(tcx, StoredTable::NODES, |(key, def, position, node_info)| {
            items.keys.push(key);
            items.defs.push(def);
            items.positions.push(position);
            info.push(node_info);
        });
        let mut used = Vec::with_capacity(old.used.len);
        old.used.decode(tcx, StoredTable::USED, |node| used.push(node));
        let mut slots = Vec::with_capacity(old.slots.len);
        old.slots.decode(tcx, StoredTable::SLOTS, |slot| slots.push(slot));
        let mut cgus = Vec::with_capacity(old.cgus.len);
        old.cgus.decode(tcx, StoredTable::CGUS, |cgu| cgus.push(cgu));
        if !cache_delta_enabled(tcx) {
            // The old cache file is closed before the new one is written.
            items.decode_all();
        }
        MonoGraph { items, used, slots, info, cgus, old, new: OnceLock::new() }
    }
}

/// The items of a [`MonoGraph`]. Those that come from the previous session are only decoded when
/// they are needed. An item that does not exist anymore cannot be decoded, but then nothing that
/// is still valid refers to it.
#[derive(Default)]
pub struct LazyMonoItems<'tcx> {
    tcx: Option<TyCtxt<'tcx>>,
    /// Stable hash of the item, which is the key fingerprint of its `mono_item_placement_info` dep
    /// node. The result hash of a query that returns an item covers it, so an item that was
    /// reached through a green node still has the same hash.
    keys: Vec<Fingerprint>,
    /// The definition of functions and statics, 0 for `global_asm!`.
    defs: Vec<DefPathHash>,
    /// Position in the previous session's cache file, or 0.
    positions: Vec<u64>,
    values: Vec<OnceLock<MonoItem<'tcx>>>,
}

impl fmt::Debug for LazyMonoItems<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "LazyMonoItems({})", self.len())
    }
}

impl<'tcx> LazyMonoItems<'tcx> {
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn key_of(tcx: TyCtxt<'tcx>, item: MonoItem<'tcx>) -> Fingerprint {
        DepNode::construct(tcx, DepKind::mono_item_placement_info, &item).key_fingerprint.into()
    }

    pub fn push(&mut self, tcx: TyCtxt<'tcx>, key: Fingerprint, item: MonoItem<'tcx>) {
        self.keys.push(key);
        self.defs.push(match item {
            MonoItem::Fn(instance) => tcx.def_path_hash(instance.def_id()),
            MonoItem::Static(def_id) => tcx.def_path_hash(def_id),
            MonoItem::GlobalAsm(_) => DefPathHash::default(),
        });
        self.positions.push(0);
        self.values.push(OnceLock::from(item));
    }

    pub fn key(&self, node: u32) -> Fingerprint {
        self.keys[node as usize]
    }

    pub fn keys(&self) -> &[Fingerprint] {
        &self.keys
    }

    pub fn def(&self, node: u32) -> Option<DefPathHash> {
        Some(self.defs[node as usize]).filter(|&def| def != DefPathHash::default())
    }

    pub fn get(&self, node: u32) -> MonoItem<'tcx> {
        *self.values[node as usize].get_or_init(|| {
            let tcx = self.tcx.unwrap();
            let pos = self.positions[node as usize];
            tcx.dep_graph.with_query_deserialization(|| {
                tcx.query_system.on_disk_cache.as_ref().unwrap().decode_at(tcx, pos)
            })
        })
    }

    /// Like `get`, but for an item that is known already.
    pub fn set(&self, node: u32, item: MonoItem<'tcx>) {
        let _ = self.values[node as usize].set(item);
    }

    fn decode_all(&self) {
        for node in 0..self.len() {
            self.get(node as u32);
        }
    }

    /// Keeps the nodes that have a new number, which have to be in order.
    pub fn retain(&mut self, keep: impl Fn(usize) -> bool) {
        fn retain<T>(v: &mut Vec<T>, keep: &impl Fn(usize) -> bool) {
            let mut i = 0;
            v.retain(|_| {
                i += 1;
                keep(i - 1)
            });
        }
        retain(&mut self.keys, &keep);
        retain(&mut self.defs, &keep);
        retain(&mut self.positions, &keep);
        retain(&mut self.values, &keep);
    }

    /// Writes the items that are not in the file that `e` continues. Returns the positions of all.
    fn encode_items(&self, e: &mut CacheEncoder<'tcx>) -> Vec<u64> {
        (0..self.len())
            .map(|i| {
                if e.is_append() && self.positions[i] != 0 {
                    return self.positions[i];
                }
                let position = e.position() as u64;
                self.get(i as u32).encode(e);
                position
            })
            .collect()
    }
}

/// Everything CGU placement needs to know about a single mono item. Result of the
/// `mono_item_placement_info` query.
#[derive(Copy, Clone, PartialEq, Debug, StableHash, TyEncodable, TyDecodable)]
pub struct MonoItemPlacementInfo {
    /// `instantiation_mode` is `LocalCopy`.
    pub inlined: bool,
    /// The CGU a root (not inlined) item is placed in before merging.
    pub cgu_name: Option<Symbol>,
    pub linkage: Linkage,
    pub visibility: Visibility,
    pub can_be_internalized: bool,
    pub size_estimate: usize,
    /// Hash of the symbol name. Never 0.
    pub symbol_hash: u64,
    /// See `MonoItem::is_exportable_generic`. False for items without external linkage.
    pub exportable_generic: bool,
}

impl MonoItemPlacementInfo {
    pub fn is_internalization_candidate(&self) -> bool {
        !self.inlined && self.visibility == Visibility::Hidden && self.can_be_internalized
    }

    /// The data of this item in the CGUs it is placed in, before internalization.
    pub fn data(&self) -> MonoItemData {
        if self.inlined {
            MonoItemData {
                inlined: true,
                linkage: Linkage::Internal,
                visibility: Visibility::Default,
                size_estimate: self.size_estimate,
                symbol_hash: self.symbol_hash,
            }
        } else {
            MonoItemData {
                inlined: false,
                linkage: self.linkage,
                visibility: self.visibility,
                size_estimate: self.size_estimate,
                symbol_hash: self.symbol_hash,
            }
        }
    }
}

/// The result of processing one mono item in one collection mode.
#[derive(Debug, PartialEq, Hash, TyEncodable, TyDecodable)]
pub struct MonoGraphSlot {
    pub node: u32,
    pub mode: CollectionMode,
    /// Key fingerprint of the `items_of_instance` dep node that produced the edges, so the next
    /// session can try to mark it green without rehashing the key. `None` for statics and
    /// `global_asm!`, whose edges are not cached by a query and are always recomputed.
    pub dep_fingerprint: Option<Fingerprint>,
    /// The index of that dep node, as a guess for the next session, see
    /// [`crate::dep_graph::DepGraph::try_mark_green_at`]. `u32::MAX` if not known.
    pub dep_index: u32,
    /// Used items, in the order the collector found them.
    pub used: Vec<u32>,
    /// Mentioned items, in the order the collector found them (before filtering out items that
    /// were already visited).
    pub mentioned: Vec<u32>,
}
