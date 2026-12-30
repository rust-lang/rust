use std::any::Any;
use std::mem;
use std::sync::Arc;

use rustc_attr_ir::Deprecation;
use rustc_crate_store::{CrateStore, ExternCrate};
use rustc_data_structures::fx::FxHashMap;
use rustc_hir::def::{CtorKind, DefKind};
use rustc_hir::def_id::{CrateNum, DefId, DefIdMap, LOCAL_CRATE};
use rustc_hir::definitions::{DefKey, DefPath, DefPathHash};
use rustc_middle::arena::ArenaAllocatable;
use rustc_middle::middle::exported_symbols::ExportedSymbol;
use rustc_middle::middle::resolve::{AmbigModChild, ModChild};
use rustc_middle::middle::stability::DeprecationEntry;
use rustc_middle::queries::ExternProviders;
use rustc_middle::query::LocalCrate;
use rustc_middle::ty::fast_reject::SimplifiedType;
use rustc_middle::ty::{self, TyCtxt, TypeVisitable};
use rustc_middle::util::Providers;
use rustc_serialize::Decoder;
use rustc_session::StableCrateId;
use rustc_span::def_id::ModId;
use rustc_span::hygiene::ExpnId;
use rustc_span::{Span, Symbol, bug, kw};

use super::{Decodable, DecodeIterator};
use crate::creader::{CStore, LoadedMacro};
use crate::rmeta::table::IsDefault;
use crate::rmeta::{AttrFlags, CRATE_DEF_INDEX};
use crate::{eii, foreign_modules, native_libs};

trait ProcessQueryValue<'tcx, T> {
    /// Whether `process_decoded` fails for a missing table entry.
    const FAILS_ON_NONE: bool = false;

    fn process_decoded(self, _tcx: TyCtxt<'tcx>, _err: impl Fn() -> !) -> T;

    /// Whether `process_decoded` would fail.
    fn fails(&self) -> bool {
        false
    }
}

impl<T> ProcessQueryValue<'_, T> for T {
    #[inline(always)]
    fn process_decoded(self, _tcx: TyCtxt<'_>, _err: impl Fn() -> !) -> T {
        self
    }
}

// The `TypeVisitable` bound here is merely for `EarlyBinder`'s rigidness check.
impl<'tcx, T: TypeVisitable<TyCtxt<'tcx>>> ProcessQueryValue<'tcx, ty::EarlyBinder<'tcx, T>> for T {
    #[inline(always)]
    fn process_decoded(self, _tcx: TyCtxt<'_>, _err: impl Fn() -> !) -> ty::EarlyBinder<'tcx, T> {
        ty::EarlyBinder::bind_no_rigid_aliases(self)
    }
}

impl<T> ProcessQueryValue<'_, T> for Option<T> {
    const FAILS_ON_NONE: bool = true;

    fn fails(&self) -> bool {
        self.is_none()
    }

    #[inline(always)]
    fn process_decoded(self, _tcx: TyCtxt<'_>, err: impl Fn() -> !) -> T {
        if let Some(value) = self { value } else { err() }
    }
}

impl<'tcx, T: ArenaAllocatable<'tcx>> ProcessQueryValue<'tcx, &'tcx T> for Option<T> {
    const FAILS_ON_NONE: bool = true;

    fn fails(&self) -> bool {
        self.is_none()
    }

    #[inline(always)]
    fn process_decoded(self, tcx: TyCtxt<'tcx>, err: impl Fn() -> !) -> &'tcx T {
        if let Some(value) = self { tcx.arena.alloc(value) } else { err() }
    }
}

impl<T, E> ProcessQueryValue<'_, Result<Option<T>, E>> for Option<T> {
    #[inline(always)]
    fn process_decoded(self, _tcx: TyCtxt<'_>, _err: impl Fn() -> !) -> Result<Option<T>, E> {
        Ok(self)
    }
}

impl<'tcx, D: Decoder, T: Copy + Decodable<D>> ProcessQueryValue<'tcx, &'tcx [T]>
    for Option<DecodeIterator<T, D>>
{
    const FAILS_ON_NONE: bool = true;

    fn fails(&self) -> bool {
        self.is_none()
    }

    #[inline(always)]
    fn process_decoded(self, tcx: TyCtxt<'tcx>, err: impl Fn() -> !) -> &'tcx [T] {
        if let Some(iter) = self { tcx.arena.alloc_from_iter(iter) } else { err() }
    }
}

impl<'tcx, D: Decoder, T: Copy + Decodable<D>> ProcessQueryValue<'tcx, Option<&'tcx [T]>>
    for Option<DecodeIterator<T, D>>
{
    #[inline(always)]
    fn process_decoded(self, tcx: TyCtxt<'tcx>, _err: impl Fn() -> !) -> Option<&'tcx [T]> {
        if let Some(iter) = self { Some(&*tcx.arena.alloc_from_iter(iter)) } else { None }
    }
}

impl ProcessQueryValue<'_, Option<DeprecationEntry>> for Option<Deprecation> {
    #[inline(always)]
    fn process_decoded(self, _tcx: TyCtxt<'_>, _err: impl Fn() -> !) -> Option<DeprecationEntry> {
        self.map(DeprecationEntry::external)
    }
}

macro_rules! provide_one {
    ($tcx:ident, $def_id:ident, $other:ident, $cdata:ident, $name:ident => { table }) => {
        provide_one! {
            $tcx, $def_id, $other, $cdata, $name => {
                $cdata
                    .root
                    .tables
                    .$name
                    .get($cdata, $def_id.index)
                    .map(|lazy| lazy.decode(($cdata, $tcx)))
                    .process_decoded($tcx, || panic!("{:?} does not have a {:?}", $def_id, stringify!($name)))
            }
        }
    };
    ($tcx:ident, $def_id:ident, $other:ident, $cdata:ident, $name:ident => { table_defaulted_array }) => {
        provide_one! {
            $tcx, $def_id, $other, $cdata, $name => {
                let lazy = $cdata.root.tables.$name.get($cdata, $def_id.index);
                let value = if lazy.is_default() {
                    &[] as &[_]
                } else {
                    $tcx.arena.alloc_from_iter(lazy.decode(($cdata, $tcx)))
                };
                value.process_decoded($tcx, || panic!("{:?} does not have a {:?}", $def_id, stringify!($name)))
            }
        }
    };
    ($tcx:ident, $def_id:ident, $other:ident, $cdata:ident, $name:ident => { table_direct }) => {
        provide_one! {
            $tcx, $def_id, $other, $cdata, $name => {
                // We don't decode `table_direct`, since it's not a Lazy, but an actual value
                $cdata
                    .root
                    .tables
                    .$name
                    .get($cdata, $def_id.index)
                    .process_decoded($tcx, || panic!("{:?} does not have a {:?}", $def_id, stringify!($name)))
            }
        }
    };
    ($tcx:ident, $def_id:ident, $other:ident, $cdata:ident, $name:ident => $compute:block) => {
        fn $name<'tcx>(
            $tcx: TyCtxt<'tcx>,
            def_id_arg: rustc_middle::queries::$name::Key<'tcx>,
        ) -> rustc_middle::queries::$name::ProvidedValue<'tcx> {
            let _prof_timer =
                $tcx.prof.generic_activity(concat!("metadata_decode_entry_", stringify!($name)));

            #[allow(unused_variables)]
            let ($def_id, $other) = def_id_arg.into_args();
            assert!(!$def_id.is_local());

            // External query providers call `crate_hash` in order to register a dependency
            // on the crate metadata. The exception is `crate_hash` itself, which obviously
            // doesn't need to do this (and can't, as it would cause a query cycle).
            use rustc_middle::dep_graph::DepKind;
            if DepKind::$name != DepKind::crate_hash
                && DepKind::$name != DepKind::implementations_of_trait
                && DepKind::$name != DepKind::crate_incoherent_impls
                && $tcx.dep_graph.is_fully_enabled()
            {
                $tcx.ensure_ok().crate_hash($def_id.krate);
            }

            let cstore = CStore::from_tcx($tcx);
            let $cdata = cstore.get_crate_data($def_id.krate);

            $compute
        }
    };
}

/// Whether a value of type `V` from the tables makes `process_decoded` fail when it is missing.
fn fails_on_none<'tcx, T, V: ProcessQueryValue<'tcx, T>>(_: &V) -> bool {
    V::FAILS_ON_NONE
}

/// Whether the provider of `$name` can decode the value for `$def_id`, by looking at the tables.
/// Providers that compute their value in other ways are not checked.
macro_rules! decodes_one {
    ($tcx:ident, $def_id:ident, $name:ident => { table }) => {{
        let cstore = CStore::from_tcx($tcx);
        let cdata = cstore.get_crate_data($def_id.krate);
        let entry = cdata.root.tables.$name.get(cdata, $def_id.index);
        let present = entry.is_some();
        // Only for its type: nothing is decoded.
        let value = if false { entry.map(|lazy| lazy.decode((cdata, $tcx))) } else { None };
        present || !fails_on_none::<rustc_middle::queries::$name::ProvidedValue<'_>, _>(&value)
    }};
    ($tcx:ident, $def_id:ident, $name:ident => { table_defaulted_array }) => {
        true
    };
    ($tcx:ident, $def_id:ident, $name:ident => { table_direct }) => {{
        let cstore = CStore::from_tcx($tcx);
        let cdata = cstore.get_crate_data($def_id.krate);
        let value = cdata.root.tables.$name.get(cdata, $def_id.index);
        !ProcessQueryValue::<rustc_middle::queries::$name::ProvidedValue<'_>>::fails(&value)
    }};
    ($tcx:ident, $def_id:ident, $name:ident => { $($compute:tt)* }) => {
        false
    };
}

macro_rules! provide {
    ($tcx:ident, $def_id:ident, $other:ident, $cdata:ident,
      $($name:ident => { $($compute:tt)* })*) => {
        fn extern_query_decodes_from_tables(
            tcx: TyCtxt<'_>,
            kind: rustc_middle::dep_graph::DepKind,
            def_id: DefId,
        ) -> bool {
            $(
                if kind == rustc_middle::dep_graph::DepKind::$name {
                    return decodes_one!(tcx, def_id, $name => { $($compute)* });
                }
            )*
            false
        }

        fn provide_extern(providers: &mut ExternProviders) {
            $(provide_one! {
                $tcx, $def_id, $other, $cdata, $name => { $($compute)* }
            })*

            *providers = ExternProviders {
                $($name,)*
                ..*providers
            };
        }
    }
}

// small trait to work around different signature queries all being defined via
// the macro above.
trait IntoArgs {
    type Other;
    fn into_args(self) -> (DefId, Self::Other);
}

impl IntoArgs for DefId {
    type Other = ();
    fn into_args(self) -> (DefId, ()) {
        (self, ())
    }
}

impl IntoArgs for ModId {
    type Other = ();
    fn into_args(self) -> (DefId, ()) {
        (self.to_def_id(), ())
    }
}

impl IntoArgs for CrateNum {
    type Other = ();
    fn into_args(self) -> (DefId, ()) {
        (self.as_def_id(), ())
    }
}

impl IntoArgs for (CrateNum, DefId) {
    type Other = DefId;
    fn into_args(self) -> (DefId, DefId) {
        (self.0.as_def_id(), self.1)
    }
}

impl<'tcx> IntoArgs for ty::InstanceKind<'tcx> {
    type Other = ();
    fn into_args(self) -> (DefId, ()) {
        (self.def_id(), ())
    }
}

impl IntoArgs for (CrateNum, SimplifiedType) {
    type Other = SimplifiedType;
    fn into_args(self) -> (DefId, SimplifiedType) {
        (self.0.as_def_id(), self.1)
    }
}

provide! { tcx, def_id, other, cdata,
    explicit_item_bounds => { table_defaulted_array }
    explicit_item_self_bounds => { table_defaulted_array }
    explicit_clauses_of => { table }
    generics_of => { table }
    inferred_outlives_of => { table_defaulted_array }
    explicit_super_clauses_of => { table_defaulted_array }
    explicit_implied_clauses_of => { table_defaulted_array }
    type_of => { table }
    type_alias_is_checked => { table_direct }
    variances_of => { table }
    fn_sig => { table }
    codegen_fn_attrs => { table }
    impl_trait_header => { table }
    impl_is_fully_generic_for_reflection => { table_direct }
    const_param_default => { table }
    object_lifetime_default => { table }
    thir_abstract_const => { table }
    optimized_mir => { table }
    mir_for_ctfe => { table }
    trivial_const => { table }
    closure_saved_names_of_captured_variables => { table }
    mir_coroutine_witnesses => { table }
    promoted_mir => { table }
    def_span => { table }
    def_ident_span => { table }
    foreign_span_parent => { cdata.foreign_span_parent(tcx, def_id.index) }
    lookup_stability => { table }
    lookup_const_stability => { table }
    lookup_default_body_stability => { table }
    lookup_deprecation_entry => { table }
    params_in_repr => { table }
    def_kind => { cdata.def_kind(def_id.index) }
    impl_parent => { table }
    defaultness => { table_direct }
    constness => { table_direct }
    const_conditions => { table }
    explicit_implied_const_bounds => { table_defaulted_array }
    coerce_unsized_info => {
        Ok(cdata
            .root
            .tables
            .coerce_unsized_info
            .get(cdata, def_id.index)
            .map(|lazy| lazy.decode((cdata, tcx)))
            .process_decoded(tcx, || panic!("{def_id:?} does not have coerce_unsized_info")))
    }
    mir_const_qualif => { table }
    rendered_const => { table }
    rendered_precise_capturing_args => { table }
    asyncness => { table_direct }
    fn_arg_idents => { table }
    coroutine_kind => { table_direct }
    coroutine_for_closure => { table }
    coroutine_by_move_body_def_id => { table }
    eval_static_initializer => {
        Ok(cdata
            .root
            .tables
            .eval_static_initializer
            .get(cdata, def_id.index)
            .map(|lazy| lazy.decode((cdata, tcx)))
            .unwrap_or_else(|| panic!("{def_id:?} does not have eval_static_initializer")))
    }
    trait_def => { table }
    deduced_param_attrs => {
        // FIXME: `deduced_param_attrs` has some sketchy encoding settings,
        // where we don't encode unless we're optimizing, doing codegen,
        // and not incremental (see `encoder.rs`). I don't think this is right!
        cdata
            .root
            .tables
            .deduced_param_attrs
            .get(cdata, def_id.index)
            .map(|lazy| {
                &*tcx.arena.alloc_from_iter(lazy.decode((cdata, tcx)))
            })
            .unwrap_or_default()
    }
    opaque_ty_origin => { table }
    assumed_wf_types_for_rpitit => { table }
    collect_return_position_impl_trait_in_trait_tys => {
        Ok(cdata
            .root
            .tables
            .collect_return_position_impl_trait_in_trait_tys
            .get(cdata, def_id.index)
            .map(|lazy| lazy.decode((cdata, tcx)))
            .process_decoded(tcx, || panic!("{def_id:?} does not have collect_return_position_impl_trait_in_trait_tys")))
    }

    associated_types_for_impl_traits_in_trait_or_impl => { table }

    visibility => { cdata.get_visibility(tcx, def_id.index) }
    adt_def => { cdata.get_adt_def(tcx, def_id.index) }
    adt_destructor => { table }
    adt_async_destructor => { table }
    associated_item_def_ids => {
        tcx.arena.alloc_from_iter(cdata.get_associated_item_or_field_def_ids(tcx, def_id.index))
    }
    associated_item => { cdata.get_associated_item(tcx, def_id.index) }
    inherent_impls => { cdata.get_inherent_implementations_for_type(tcx, def_id.index) }
    attrs_for_def => { tcx.arena.alloc_from_iter(cdata.get_item_attrs(tcx, def_id.index)) }
    is_mir_available => { cdata.is_item_mir_available(def_id.index) }
    cross_crate_inlinable => { table_direct }
    body_is_nounwind => { table_direct }

    dylib_dependency_formats => { cdata.get_dylib_dependency_formats(tcx) }
    is_private_dep => { cdata.private_dep }
    is_panic_runtime => { cdata.root.panic_runtime }
    is_compiler_builtins => { cdata.root.compiler_builtins }

    // FIXME: to be replaced with externally_implementable_items below
    has_global_allocator => { cdata.root.has_global_allocator }
    // FIXME: to be replaced with externally_implementable_items below
    has_alloc_error_handler => { cdata.root.has_alloc_error_handler }
    // FIXME: to be replaced with externally_implementable_items below
    has_panic_handler => { cdata.root.has_panic_handler }

    externally_implementable_items => {
        cdata.get_externally_implementable_items(tcx)
            .map(|(decl_did, (decl, impls))| (
                decl_did,
                (decl, impls.into_iter().collect())
            )).collect()
    }

    is_profiler_runtime => { cdata.root.profiler_runtime }
    required_panic_strategy => { cdata.root.required_panic_strategy }
    panic_in_drop_strategy => { cdata.root.panic_in_drop_strategy }
    extern_crate => { cdata.extern_crate.map(|c| &*tcx.arena.alloc(c)) }
    is_no_builtins => { cdata.root.no_builtins }
    symbol_mangling_version => { cdata.root.symbol_mangling_version }
    specialization_enabled_in => { cdata.root.specialization_enabled_in }
    reachable_non_generics => {
        let reachable_non_generics = tcx
            .exported_non_generic_symbols(cdata.cnum)
            .iter()
            .filter_map(|&(exported_symbol, export_info)| {
                if let ExportedSymbol::NonGeneric(def_id) = exported_symbol {
                    Some((def_id, export_info))
                } else {
                    None
                }
            })
            .collect();

        reachable_non_generics
    }
    native_libraries => { cdata.get_native_libraries(tcx).collect() }
    foreign_modules => { cdata.get_foreign_modules(tcx).map(|m| (m.def_id, m)).collect() }
    crate_hash => { cdata.hash() }
    crate_host_hash => { cdata.host_hash }
    crate_name => { cdata.root.header.name }
    num_extern_def_ids => { cdata.num_def_ids() }

    extra_filename => { tcx.arena.alloc_str(&cdata.unhashed.extra_filename) }

    traits => { tcx.arena.alloc_from_iter(cdata.get_traits(tcx)) }
    trait_impls_in_crate => { tcx.arena.alloc_from_iter(cdata.get_trait_impls(tcx)) }
    implementations_of_trait => {
        // Instead of the crate hash: its key can't be recovered from the dep node, so it can only
        // be green if what it depends on is.
        tcx.ensure_ok().trait_impls_fingerprint(def_id.krate);
        cdata.get_implementations_of_trait(tcx, other)
    }
    trait_impls_fingerprint => { cdata.trait_impls_fingerprint(tcx) }
    crate_incoherent_impls => {
        // Like `implementations_of_trait`.
        tcx.ensure_ok().incoherent_impls_fingerprint(def_id.krate);
        cdata.get_incoherent_impls(tcx, other)
    }
    incoherent_impls_fingerprint => { cdata.incoherent_impls_fingerprint(tcx) }

    crate_dep_kind => { cdata.dep_kind }
    module_children => {
        tcx.arena.alloc_from_iter(cdata.get_module_children(tcx, def_id.index))
    }
    lib_features => { cdata.get_lib_features(tcx) }
    stability_implications => {
        cdata.get_stability_implications(tcx).iter().copied().collect()
    }
    stripped_cfg_items => { cdata.get_stripped_cfg_items(tcx, cdata.cnum) }
    intrinsic_raw => { cdata.get_intrinsic(tcx, def_id.index) }
    defined_lang_items => { cdata.get_lang_items(tcx) }
    diagnostic_items => { cdata.get_diagnostic_items(tcx) }
    canonical_symbols => { cdata.get_canonical_symbols(tcx) }
    fake_doc_items => { cdata.get_fake_doc_items(tcx) }
    missing_lang_items => { cdata.get_missing_lang_items(tcx) }

    missing_extern_crate_item => {
        matches!(cdata.extern_crate, Some(extern_crate) if !extern_crate.is_direct())
    }

    used_crate_source => { Arc::clone(&cdata.source) }
    used_crate_source_flags => { cdata.source.flags() }
    debugger_visualizers => { cdata.get_debugger_visualizers(tcx) }

    exportable_items => { tcx.arena.alloc_from_iter(cdata.get_exportable_items(tcx)) }
    stable_order_of_exportable_impls => {
        tcx.arena.alloc(cdata.get_stable_order_of_exportable_impls(tcx).collect())
    }
    exported_non_generic_symbols => { cdata.exported_non_generic_symbols(tcx) }
    exported_generic_symbols => { cdata.exported_generic_symbols(tcx) }

    crate_extern_paths => {
        tcx.arena.alloc_from_iter(cdata.source().paths().map(|p| tcx.arena.alloc_path(p)))
    }
    expn_that_defined => { cdata.get_expn_that_defined(tcx, def_id.index) }
    default_field => { cdata.get_default_field(tcx, def_id.index) }
    is_doc_hidden => { cdata.get_attr_flags(def_id.index).contains(AttrFlags::IS_DOC_HIDDEN) }
    doc_link_resolutions => { tcx.arena.alloc(cdata.get_doc_link_resolutions(tcx, def_id.index)) }
    doc_link_traits_in_scope => {
        tcx.arena.alloc_from_iter(cdata.get_doc_link_traits_in_scope(tcx, def_id.index))
    }
    anon_const_kind => { table }
    const_of_item => { table }
    live_args_for_alias_params => { table }
    captured_args_for_opaque => { table }
}

pub(in crate::rmeta) fn provide(providers: &mut Providers) {
    provide_cstore_hooks(providers);
    providers.queries = rustc_middle::query::Providers {
        allocator_kind: |tcx, ()| CStore::from_tcx(tcx).allocator_kind(),
        alloc_error_handler_kind: |tcx, ()| CStore::from_tcx(tcx).alloc_error_handler_kind(),
        is_private_dep: |_tcx, LocalCrate| false,
        native_library: |tcx, id| {
            tcx.native_libraries(id.krate)
                .iter()
                .filter(|lib| native_libs::relevant_lib(tcx.sess, lib))
                .find(|lib| {
                    let Some(fm_id) = lib.foreign_module else {
                        return false;
                    };
                    let map = tcx.foreign_modules(id.krate);
                    map.get(&fm_id)
                        .expect("failed to find foreign module")
                        .foreign_items
                        .contains(&id)
                })
        },
        native_libraries: native_libs::collect,
        foreign_modules: foreign_modules::collect,
        externally_implementable_items: eii::collect,

        // Returns a map from a sufficiently visible external item (i.e., an
        // external item that is visible from at least one local module) to a
        // sufficiently visible parent (considering modules that re-export the
        // external item to be parents).
        visible_parent_map: |tcx, ()| {
            use std::collections::hash_map::Entry;
            use std::collections::vec_deque::VecDeque;

            let mut visible_parent_map: DefIdMap<DefId> = Default::default();
            // This is a secondary visible_parent_map, storing the DefId of
            // parents that re-export the child as `_`, module parents
            // which are `#[doc(hidden)]`, or `use` items that are themselves
            // `#[doc(hidden)]`. Since we prefer paths that don't do this,
            // merge this map at the end, only if we're missing keys from
            // the former.
            // This is a rudimentary check that does not catch all cases,
            // just the easiest.
            let mut fallback_map: FxHashMap<DefId, DefId> = Default::default();

            // Issue 46112: We want the map to prefer the shortest
            // paths when reporting the path to an item. Therefore we
            // build up the map via a breadth-first search (BFS),
            // which naturally yields minimal-length paths.
            //
            // Note that it needs to be a BFS over the whole forest of
            // crates, not just each individual crate; otherwise you
            // only get paths that are locally minimal with respect to
            // whatever crate we happened to encounter first in this
            // traversal, but not globally minimal across all crates.
            let bfs_queue = &mut VecDeque::new();

            for &cnum in tcx.crates(()) {
                // Ignore crates without a corresponding local `extern crate` item.
                if tcx.missing_extern_crate_item(cnum) {
                    continue;
                }

                bfs_queue.push_back(cnum.as_def_id());
            }

            let mut add_child = |bfs_queue: &mut VecDeque<_>, child: &ModChild, parent: DefId| {
                if !child.vis.is_public() {
                    return;
                }

                if let Some(def_id) = child.res.opt_def_id() {
                    let mut fallback = false;

                    if child.ident.name == kw::Underscore {
                        fallback = true;
                    }

                    if tcx.is_doc_hidden(parent) {
                        fallback = true;
                    }

                    // If the re-export itself is `#[doc(hidden)]`, deprioritize it.
                    // See PR #99698 for the case where the *parent* is doc-hidden.
                    if child
                        .reexport_chain
                        .first()
                        .and_then(|r| r.id())
                        .is_some_and(|id| tcx.is_doc_hidden(id))
                    {
                        fallback = true;
                    }

                    match visible_parent_map.entry(def_id) {
                        Entry::Occupied(mut entry) => {
                            if !fallback {
                                // If `child` is defined in crate `cnum`, ensure
                                // that it is mapped to a parent in `cnum`.
                                if def_id.is_local() && entry.get().is_local() {
                                    entry.insert(parent);
                                }
                            }
                        }
                        Entry::Vacant(entry) => {
                            if !fallback {
                                entry.insert(parent);
                            }

                            // Make sure that we have not already explored this child
                            // through a previous fallback entry further up the BFS,
                            // in which case we do not want to put it back into the BFS queue,
                            // nor record a new fallback parent.
                            if fallback_map.contains_key(&def_id) {
                                return;
                            }

                            if fallback {
                                // We do all of the same steps to fallback entries as to
                                // preferred entries, except for recording them in a separate map.
                                // It is important to not return early in the fallback cases to
                                // ensure that we extend the BFS to the children of fallback items.
                                fallback_map.insert(def_id, parent);
                            }

                            if child.res.module_like_def_id().is_some() {
                                bfs_queue.push_back(def_id);
                            }
                        }
                    }
                }
            };

            while let Some(def) = bfs_queue.pop_front() {
                for child in tcx.module_children(def).iter() {
                    add_child(bfs_queue, child, def);
                }
            }

            // Fill in any missing entries with the less preferable path.
            // If this path re-exports the child as `_`, we still use this
            // path in a diagnostic that suggests importing `::*`.
            // We must extend the fallback map with items from the visible parent map
            // as the extend call overrides existing entries from the latter map,
            // which we prefer over fallback entries.
            // FIXME: The Unord* APIs lack an efficient way of merging
            //        the values of one map for only the missing keys of the other map,
            //        which is required to merge the fallback map into the visible parent map.
            //        In the meantime, use an "ordered" map internally for fallback entries.
            #[allow(rustc::potential_query_instability)]
            for (child, parent) in fallback_map {
                visible_parent_map.entry(child).or_insert(parent);
            }

            visible_parent_map
        },

        dependency_formats: |tcx, ()| Arc::new(crate::dependency_format::calculate(tcx)),
        has_global_allocator: |tcx, LocalCrate| CStore::from_tcx(tcx).has_global_allocator(),
        has_alloc_error_handler: |tcx, LocalCrate| CStore::from_tcx(tcx).has_alloc_error_handler(),
        postorder_cnums: |tcx, ()| {
            tcx.arena.alloc_from_iter(
                CStore::from_tcx(tcx).crate_dependencies_in_postorder(LOCAL_CRATE).into_iter(),
            )
        },
        crates: |tcx, ()| {
            // The loaded-crate list is now frozen in the query cache; stop
            // mutating the cstore and stable crate id map from here on.
            tcx.untracked().freeze_cstore();
            tcx.arena.alloc_from_iter(CStore::from_tcx(tcx).iter_crate_data().map(|(cnum, _)| cnum))
        },
        used_crates: |tcx, ()| {
            // The loaded-crate list is now frozen in the query cache; stop
            // mutating the cstore and stable crate id map from here on.
            tcx.untracked().freeze_cstore();
            tcx.arena.alloc_from_iter(
                CStore::from_tcx(tcx)
                    .iter_crate_data()
                    .filter_map(|(cnum, data)| data.used().then_some(cnum)),
            )
        },
        duplicate_crate_names: |tcx, c: CrateNum| {
            let name = tcx.crate_name(c);
            tcx.arena.alloc_from_iter(
                tcx.crates(())
                    .into_iter()
                    .filter(|k| tcx.crate_name(**k) == name && **k != c)
                    .map(|c| *c),
            )
        },
        crate_name_with_rename: |tcx, c: CrateNum| {
            CStore::from_tcx(tcx).opt_extern_crate_name(c).unwrap_or_else(|| tcx.crate_name(c))
        },
        ..providers.queries
    };
    provide_extern(&mut providers.extern_queries);
}

impl CStore {
    pub fn ctor_untracked(&self, tcx: TyCtxt<'_>, def: DefId) -> Option<(CtorKind, DefId)> {
        self.get_crate_data(def.krate).get_ctor(tcx, def.index)
    }

    pub fn load_macro_untracked(&self, tcx: TyCtxt<'_>, id: DefId) -> LoadedMacro {
        let sess = tcx.sess;
        let _prof_timer = sess.prof.generic_activity("metadata_load_macro");

        let cdata = self.get_crate_data(id.krate);
        if cdata.root.is_proc_macro_crate() {
            LoadedMacro::ProcMacro(cdata.load_proc_macro(tcx, id.index))
        } else {
            LoadedMacro::MacroDef {
                def: cdata.get_macro(tcx, id.index),
                ident: cdata.item_ident(tcx, id.index),
                attrs: cdata.get_item_attrs(tcx, id.index).collect(),
                span: cdata.get_span(tcx, id.index),
                edition: cdata.root.edition,
            }
        }
    }

    pub fn def_span_untracked(&self, tcx: TyCtxt<'_>, def_id: DefId) -> Span {
        self.get_crate_data(def_id.krate).get_span(tcx, def_id.index)
    }

    pub fn def_kind_untracked(&self, def: DefId) -> DefKind {
        self.get_crate_data(def.krate).def_kind(def.index)
    }

    pub fn expn_that_defined_untracked(&self, tcx: TyCtxt<'_>, def_id: DefId) -> ExpnId {
        self.get_crate_data(def_id.krate).get_expn_that_defined(tcx, def_id.index)
    }

    pub fn ambig_module_children_untracked(
        &self,
        tcx: TyCtxt<'_>,
        def_id: DefId,
    ) -> impl Iterator<Item = AmbigModChild> {
        self.get_crate_data(def_id.krate).get_ambig_module_children(tcx, def_id.index)
    }

    /// Only public-facing way to traverse all the definitions in a non-local crate.
    /// Critically useful for this third-party project: <https://github.com/hacspec/hacspec>.
    /// See <https://github.com/rust-lang/rust/pull/85889> for context.
    pub fn num_def_ids_untracked(&self, cnum: CrateNum) -> usize {
        self.get_crate_data(cnum).num_def_ids()
    }

    pub fn get_proc_macro_quoted_span_untracked(
        &self,
        tcx: TyCtxt<'_>,
        cnum: CrateNum,
        id: usize,
    ) -> Span {
        self.get_crate_data(cnum).get_proc_macro_quoted_span(tcx, id)
    }

    pub fn set_used_recursively(&mut self, cnum: CrateNum) {
        let cdata = self.get_crate_data_mut(cnum);
        if !cdata.used {
            cdata.used = true;
            let cnum_map = mem::take(&mut cdata.cnum_map);
            for &dep_cnum in cnum_map.iter() {
                self.set_used_recursively(dep_cnum);
            }
            self.get_crate_data_mut(cnum).cnum_map = cnum_map;
        }
    }

    /// Track how an extern crate has been loaded. Called after resolving an import in the local crate.
    ///
    /// * the `name` is for [`Self::set_resolved_extern_crate_name`] saving `--extern name=`
    /// * `extern_crate` is for diagnostics
    pub(crate) fn update_extern_crate(
        &mut self,
        cnum: CrateNum,
        name: Symbol,
        extern_crate: ExternCrate,
    ) {
        debug_assert_eq!(
            extern_crate.dependency_of, LOCAL_CRATE,
            "this function should not be called on transitive dependencies"
        );
        self.set_resolved_extern_crate_name(name, cnum);
        self.update_transitive_extern_crate_diagnostics(cnum, extern_crate);
    }

    /// `CrateMetadata` uses `ExternCrate` only for diagnostics
    fn update_transitive_extern_crate_diagnostics(
        &mut self,
        cnum: CrateNum,
        extern_crate: ExternCrate,
    ) {
        let cdata = self.get_crate_data_mut(cnum);
        if cdata.update_extern_crate_diagnostics(extern_crate) {
            // Propagate the extern crate info to dependencies if it was updated.
            let extern_crate = ExternCrate { dependency_of: cnum, ..extern_crate };
            let cnum_map = mem::take(&mut cdata.cnum_map);
            for &dep_cnum in cnum_map.iter() {
                self.update_transitive_extern_crate_diagnostics(dep_cnum, extern_crate);
            }
            self.get_crate_data_mut(cnum).cnum_map = cnum_map;
        }
    }
}

impl CrateStore for CStore {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn untracked_as_any(&mut self) -> &mut dyn Any {
        self
    }

    fn crate_name(&self, cnum: CrateNum) -> Symbol {
        self.get_crate_data(cnum).root.header.name
    }

    fn stable_crate_id(&self, cnum: CrateNum) -> StableCrateId {
        self.get_crate_data(cnum).root.stable_crate_id
    }

    /// Returns the `DefKey` for a given `DefId`. This indicates the
    /// parent `DefId` as well as some idea of what kind of data the
    /// `DefId` refers to.
    fn def_key(&self, def: DefId) -> DefKey {
        self.get_crate_data(def.krate).def_key(def.index)
    }

    fn def_path(&self, def: DefId) -> DefPath {
        self.get_crate_data(def.krate).def_path(def.index)
    }

    fn def_path_hash(&self, def: DefId) -> DefPathHash {
        self.get_crate_data(def.krate).def_path_hash(def.index)
    }
}

fn provide_cstore_hooks(providers: &mut Providers) {
    providers.hooks.extern_query_fingerprint = |tcx, kind, def_id| {
        use rustc_middle::dep_graph::DepKind;
        let cstore = CStore::from_tcx(tcx);
        let cdata = cstore.get_crate_data(def_id.krate);
        match kind {
            DepKind::exported_generic_symbols if def_id.index == CRATE_DEF_INDEX => {
                Some(cdata.root.exported_generic_symbols_hash)
            }
            _ => None,
        }
    };
    providers.hooks.extern_query_decodes = |tcx, kind, def_id| {
        use rustc_middle::dep_graph::DepKind;
        let cstore = CStore::from_tcx(tcx);
        let cdata = cstore.get_crate_data(def_id.krate);
        let tables = &cdata.root.tables;
        let index = def_id.index;
        let def_kind = || tables.def_kind.get(cdata, index);
        match kind {
            DepKind::def_kind => def_kind().is_some(),
            DepKind::visibility => tables.visibility.get(cdata, index).is_some(),
            DepKind::expn_that_defined => tables.expn_that_defined.get(cdata, index).is_some(),
            DepKind::associated_item => {
                matches!(
                    def_kind(),
                    Some(DefKind::AssocConst | DefKind::AssocFn | DefKind::AssocTy)
                ) && tables.assoc_container.get(cdata, index).is_some()
            }
            DepKind::associated_item_def_ids => {
                tables.associated_item_or_field_def_ids.get(cdata, index).is_some()
            }
            DepKind::adt_def => {
                matches!(def_kind(), Some(DefKind::Enum | DefKind::Struct | DefKind::Union))
                    && tables.repr_options.get(cdata, index).is_some()
            }
            // These don't fail.
            DepKind::attrs_for_def
            | DepKind::is_mir_available
            | DepKind::is_doc_hidden
            | DepKind::intrinsic_raw
            | DepKind::inherent_impls
            | DepKind::foreign_span_parent => true,
            // Keyed by the crate, which exists, and read from its root.
            DepKind::is_private_dep
            | DepKind::is_panic_runtime
            | DepKind::is_compiler_builtins
            | DepKind::has_global_allocator
            | DepKind::has_alloc_error_handler
            | DepKind::has_panic_handler
            | DepKind::is_profiler_runtime
            | DepKind::required_panic_strategy
            | DepKind::panic_in_drop_strategy
            | DepKind::extern_crate
            | DepKind::is_no_builtins
            | DepKind::symbol_mangling_version
            | DepKind::specialization_enabled_in
            | DepKind::reachable_non_generics
            | DepKind::native_libraries
            | DepKind::foreign_modules
            | DepKind::crate_host_hash
            | DepKind::crate_name
            | DepKind::num_extern_def_ids
            | DepKind::extra_filename
            | DepKind::traits
            | DepKind::trait_impls_in_crate
            | DepKind::crate_dep_kind
            | DepKind::lib_features
            | DepKind::stability_implications
            | DepKind::defined_lang_items
            | DepKind::diagnostic_items
            | DepKind::missing_lang_items
            | DepKind::missing_extern_crate_item
            | DepKind::used_crate_source
            | DepKind::used_crate_source_flags
            | DepKind::debugger_visualizers
            | DepKind::exported_non_generic_symbols
            | DepKind::exported_generic_symbols
            | DepKind::dylib_dependency_formats
            | DepKind::crate_extern_paths
            | DepKind::externally_implementable_items
            | DepKind::stripped_cfg_items
            | DepKind::canonical_symbols
            | DepKind::fake_doc_items
            | DepKind::exportable_items
            | DepKind::stable_order_of_exportable_impls
            | DepKind::trait_impls_fingerprint
            | DepKind::incoherent_impls_fingerprint => index == CRATE_DEF_INDEX,
            _ => extern_query_decodes_from_tables(tcx, kind, def_id),
        }
    };
    providers.hooks.def_path_hash_to_def_id_extern = |tcx, hash, stable_crate_id| {
        // If this is a DefPathHash from an upstream crate, let the CrateStore map
        // it to a DefId.
        let cstore = CStore::from_tcx(tcx);
        let cnum = *tcx
            .untracked()
            .stable_crate_ids
            .read()
            .get(&stable_crate_id)
            .unwrap_or_else(|| bug!("uninterned StableCrateId: {stable_crate_id:?}"));
        assert_ne!(cnum, LOCAL_CRATE);
        let def_index = cstore.get_crate_data(cnum).def_path_hash_to_def_index(hash)?;
        Some(DefId { krate: cnum, index: def_index })
    };

    providers.hooks.expn_hash_to_expn_id = |tcx, cnum, index_guess, hash| {
        let cstore = CStore::from_tcx(tcx);
        cstore.get_crate_data(cnum).expn_hash_to_expn_id(tcx, index_guess, hash)
    };
    providers.hooks.import_source_files = |tcx, cnum| {
        let cstore = CStore::from_tcx(tcx);
        let cdata = cstore.get_crate_data(cnum);
        for file_index in 0..cdata.root.source_map.size() {
            cdata.imported_source_file(tcx, file_index as u32);
        }
    };
}
