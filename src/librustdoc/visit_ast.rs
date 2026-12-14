//! The Rust AST Visitor. Extracts useful information and massages it into a form
//! usable for `clean`.

use std::mem;

use rustc_attr_ir::{DocInline, find_attr};
use rustc_data_structures::fx::{FxHashSet, FxIndexMap};
use rustc_hir::def::{DefKind, MacroKinds, Res};
use rustc_hir::def_id::{DefId, DefIdMap, LocalDefId, LocalDefIdSet};
use rustc_hir::intravisit::{Visitor, walk_body, walk_item};
use rustc_hir::{self as hir, HirId, Node};
use rustc_middle::hir::nested_filter;
use rustc_middle::ty::TyCtxt;
use rustc_span::Span;
use rustc_span::def_id::{CRATE_DEF_ID, LOCAL_CRATE, LocalModId};
use rustc_span::symbol::{Symbol, kw};
use tracing::{debug, instrument, trace};

use crate::clean::reexport_chain;
use crate::clean::utils::{inherits_doc_hidden, should_ignore_res};
use crate::core;

/// This module is used to store stuff from Rust's AST in a more convenient
/// manner (and with prettier names) before cleaning.
#[derive(Debug)]
pub(crate) struct Module<'hir> {
    pub(crate) name: Symbol,
    pub(crate) where_inner: Span,
    pub(crate) mods: Vec<Module<'hir>>,
    pub(crate) def_id: LocalDefId,
    pub(crate) renamed: Option<Symbol>,
    pub(crate) import_id: Option<LocalDefId>,
    /// The key is the item `ItemId`. We use `FxIndexMap` to keep the insert order.
    ///
    /// `import_id` needs to be a `Vec` because we live in a dark world where you can have code
    /// like:
    ///
    /// ```
    /// mod raw {
    ///     pub fn foo() {}
    /// }
    ///
    /// /// Foobar
    /// pub use raw::foo;
    ///
    /// pub use raw::*;
    /// ```
    ///
    /// So in this case, we don't want to have two items but just one with attributes from all
    /// non-glob imports to be merged. Glob imports attributes are always ignored, whether they're
    /// shadowed or not.
    pub(crate) items: FxIndexMap<(LocalDefId, Option<Symbol>), ItemEntry<'hir>>,

    /// The key is `(def_id, renamed)`.
    ///
    /// `inlined_foreigns` only contains `extern` items
    /// that are cross-crate inlined.
    ///
    /// Locally inlined `extern` items are
    /// stored in `foreigns` with the `import_id` set,
    /// analogous to how `items` is.
    pub(crate) inlined_foreigns: FxIndexMap<(DefId, Option<Symbol>), InlinedForeign>,
    /// (item, renamed, import_id)
    pub(crate) foreigns: Vec<Foreign<'hir>>,
}

#[derive(Debug)]
pub(crate) struct ItemEntry<'hir> {
    pub(crate) item: &'hir hir::Item<'hir>,
    pub(crate) renamed: Option<Symbol>,
    pub(crate) import_ids: Vec<LocalDefId>,
}

#[derive(Debug)]
pub(crate) struct InlinedForeign {
    pub(crate) res: Res,
    pub(crate) import_id: LocalDefId,
}

#[derive(Debug)]
pub(crate) struct Foreign<'hir> {
    pub(crate) item: &'hir hir::ForeignItem<'hir>,
    pub(crate) renamed: Option<Symbol>,
    pub(crate) import_id: Option<LocalDefId>,
}

impl Module<'_> {
    pub(crate) fn new(
        name: Symbol,
        def_id: LocalDefId,
        where_inner: Span,
        renamed: Option<Symbol>,
        import_id: Option<LocalDefId>,
    ) -> Self {
        Module {
            name,
            def_id,
            where_inner,
            renamed,
            import_id,
            mods: Vec::new(),
            items: FxIndexMap::default(),
            inlined_foreigns: FxIndexMap::default(),
            foreigns: Vec::new(),
        }
    }

    pub(crate) fn where_outer(&self, tcx: TyCtxt<'_>) -> Span {
        tcx.def_span(self.def_id)
    }
}

// FIXME: Should this be replaced with tcx.def_path_str?
fn def_id_to_path(tcx: TyCtxt<'_>, did: DefId) -> Vec<Symbol> {
    let crate_name = tcx.crate_name(did.krate);
    let relative = tcx.def_path(did).data.into_iter().filter_map(|elem| elem.data.get_opt_name());
    std::iter::once(crate_name).chain(relative).collect()
}

#[derive(Copy, Clone)]
enum GlobMode {
    // Globs and everything else
    Everything,
    // Skip all globs
    NoGlob,
    // Skip all items except for globs
    Only,
}

pub(crate) struct RustdocVisitor<'a, 'tcx> {
    cx: &'a mut core::DocContext<'tcx>,
    view_item_stack: LocalDefIdSet,
    inlining: bool,
    /// Are the current module and all of its parents public?
    inside_public_path: bool,
    exact_paths: DefIdMap<Vec<Symbol>>,
    modules: Vec<Module<'tcx>>,
    is_importable_from_parent: bool,
    inside_body: bool,
    glob_mode: GlobMode,
}

impl<'a, 'tcx> RustdocVisitor<'a, 'tcx> {
    pub(crate) fn new(cx: &'a mut core::DocContext<'tcx>) -> RustdocVisitor<'a, 'tcx> {
        // If the root is re-exported, terminate all recursion.
        let mut stack = LocalDefIdSet::default();
        stack.insert(CRATE_DEF_ID);
        let om = Module::new(
            cx.tcx.crate_name(LOCAL_CRATE),
            CRATE_DEF_ID,
            cx.tcx.hir_root_module().spans.inner_span,
            None,
            None,
        );

        RustdocVisitor {
            cx,
            view_item_stack: stack,
            inlining: false,
            inside_public_path: true,
            exact_paths: Default::default(),
            modules: vec![om],
            is_importable_from_parent: true,
            inside_body: false,
            glob_mode: GlobMode::Everything,
        }
    }

    fn store_path(&mut self, did: DefId) {
        let tcx = self.cx.tcx;
        self.exact_paths.entry(did).or_insert_with(|| def_id_to_path(tcx, did));
    }

    pub(crate) fn visit(mut self) -> Module<'tcx> {
        let root_module = self.cx.tcx.hir_root_module();
        self.visit_mod_contents(CRATE_DEF_ID, root_module);

        let mut top_level_module = self.modules.pop().unwrap();

        // `#[macro_export] macro_rules!` items are reexported at the top level of the
        // crate, regardless of where they're defined. We want to document the
        // top level re-export of the macro, not its original definition, since
        // the re-export defines the path that a user will actually see. Accordingly,
        // we add the re-export as an item here, and then skip over the original
        // definition in `visit_item()` below.
        //
        // We also skip `#[macro_export] macro_rules!` that have already been inserted,
        // it can happen if within the same module a `#[macro_export] macro_rules!`
        // is declared but also a reexport of itself producing two exports of the same
        // macro in the same module.
        let mut inserted = FxHashSet::default();
        for child in self.cx.tcx.module_children_local(CRATE_DEF_ID) {
            if !child.reexport_chain.is_empty()
                && let Res::Def(DefKind::Macro(_), def_id) = child.res
                && let Some(local_def_id) = def_id.as_local()
                && find_attr!(self.cx.tcx, def_id, MacroExport { .. })
                && inserted.insert(def_id)
            {
                let item = self.cx.tcx.hir_expect_item(local_def_id);
                let (ident, _, _) = item.expect_macro();
                top_level_module.items.insert(
                    (local_def_id, Some(ident.name)),
                    ItemEntry { item, renamed: None, import_ids: Vec::new() },
                );
            }
        }

        self.cx.cache.exact_paths = self.exact_paths;
        top_level_module
    }

    /// This method will go through the given module items in two passes:
    /// 1. The items which are not glob imports/reexports.
    /// 2. The glob imports/reexports.
    #[instrument(level = "debug", skip(self))]
    fn visit_mod_contents(&mut self, def_id: LocalDefId, m: &'tcx hir::Mod<'tcx>) {
        // Keep track of if there were any private modules in the path.
        let orig_inside_public_path = self.inside_public_path;
        self.inside_public_path &= self.cx.tcx.local_visibility(def_id).is_public();

        // Reimplementation of `walk_mod` because we need to do it in two passes (explanations in
        // the second loop):
        let old_glob_mode = mem::replace(&mut self.glob_mode, GlobMode::NoGlob);
        for &i in m.item_ids {
            let item = self.cx.tcx.hir_item(i);
            self.visit_item(item);
        }
        self.glob_mode = GlobMode::Only;
        for &i in m.item_ids {
            let item = self.cx.tcx.hir_item(i);
            // To match the way import precedence works, visit glob imports last.
            // Later passes in rustdoc will de-duplicate by name and kind, so if glob-
            // imported items appear last, then they'll be the ones that get discarded.
            if matches!(item.kind, hir::ItemKind::Use(..)) {
                self.visit_item_inner(item, None, None);
            }
        }
        self.glob_mode = old_glob_mode;
        self.inside_public_path = orig_inside_public_path;
    }

    /// Tries to resolve the target of a `pub use` statement and inlines the
    /// target if it is defined locally and would not be documented otherwise,
    /// or when it is specifically requested with `please_inline`.
    /// (the latter is the case when the import is marked `doc(inline)`)
    ///
    /// Cross-crate inlining occurs later on during crate cleaning
    /// and follows different rules.
    ///
    /// Returns `true` if the target has been inlined.
    #[instrument(level = "debug", skip(self), ret)]
    fn maybe_inline_local(
        &mut self,
        def_id: LocalDefId,
        res: Res,
        renamed: Option<Symbol>,
        please_inline: bool,
        import_id: Option<LocalDefId>,
    ) -> bool {
        fn inherits_hidden(tcx: TyCtxt<'_>, document_hidden: bool, res_did: LocalDefId) -> bool {
            let inherits_hidden = !document_hidden && inherits_doc_hidden(tcx, res_did, None);
            debug!(?inherits_hidden);
            inherits_hidden
        }

        if renamed == Some(kw::Underscore) {
            debug!("not inlining `_` reexports");
            // We never inline `_` reexports.
            return false;
        }

        if self.cx.is_json_output() {
            return false;
        }

        let tcx = self.cx.tcx;
        let Some(ori_res_did) = res.opt_def_id() else {
            debug!("no resolution");
            return false;
        };

        let document_hidden = self.cx.document_hidden();
        let use_attrs = tcx.hir_attrs(tcx.local_def_id_to_hir_id(def_id));
        // Don't inline `doc(hidden)` imports so they can be stripped at a later stage.
        let is_no_inline = find_attr!(
            use_attrs,
            Doc(d)
            if d.inline.is_some_and(|(inline, _)| inline == DocInline::NoInline)
        ) || (document_hidden
            && find_attr!(use_attrs, Doc(rustc_attr_ir::DocAttribute { hidden: Some(_), .. })));

        if is_no_inline {
            debug!("doc::no_inline or doc::hidden");
            return false;
        }

        let is_glob = renamed.is_none();
        let is_hidden = !document_hidden && tcx.is_doc_hidden(ori_res_did);
        debug!(?is_hidden, ?is_glob);
        let Some(res_did) = ori_res_did.as_local() else {
            // if we're `pub use`ing an extern crate root, don't inline it unless we
            // were specifically asked for it
            if ori_res_did.is_crate_root() && !please_inline {
                debug!("extern crate root");
                return false;
            }

            // For cross-crate impl inlining we need to know whether items are
            // reachable in documentation -- a previously unreachable item can be
            // made reachable by cross-crate inlining which we're checking here.
            // (this is done here because we need to know this upfront).
            crate::visit_lib::lib_embargo_visit_item(self.cx, ori_res_did);
            if is_hidden || is_glob {
                return false;
            }
            // We store inlined foreign items otherwise, it'd mean that the `use` item would be kept
            // around. It's not a problem unless this `use` imports both a local AND a foreign item.
            // If a local item is inlined, its `use` is not supposed to still be around in `clean`,
            // which would make appear the `use` in the generated documentation like the local item
            // was not inlined even though it actually was.
            self.modules
                .last_mut()
                .unwrap()
                .inlined_foreigns
                .insert((ori_res_did, renamed), InlinedForeign { res, import_id: def_id });
            return true;
        };
        let item = tcx.hir_node_by_def_id(res_did);

        if !please_inline {
            let is_private_and_should_be_inlined = (is_glob || !self.cx.document_private())
                && !self.cx.cache.effective_visibilities.is_directly_public(tcx, ori_res_did);
            debug!(?is_private_and_should_be_inlined);

            // Only inline if requested or if the item would otherwise be stripped.
            if (!is_private_and_should_be_inlined && !inherits_hidden(tcx, document_hidden, res_did)) || (
                is_hidden &&
                // If it's a doc hidden module, we need to keep it in case some of its inner items
                // are re-exported.
                !matches!(item, Node::Item(&hir::Item { kind: hir::ItemKind::Mod(..), .. }))
            ) ||
                // The imported item is public and not `doc(hidden)` so no need to inline it.
                self.reexport_public_and_not_hidden(def_id, res_did)
            {
                return false;
            }
        }

        let is_bang_macro = matches!(
            item,
            Node::Item(&hir::Item { kind: hir::ItemKind::Macro(_, _, kinds), .. }) if kinds.contains(MacroKinds::BANG)
        );

        if !self.view_item_stack.insert(res_did) && !is_bang_macro {
            return false;
        }

        trace!(?item);

        let inlined = match item {
            // Bang macros are handled a bit on their because of how they are handled by the
            // compiler. If they have `#[doc(hidden)]` and the re-export doesn't have
            // `#[doc(inline)]`, then we don't inline it.
            Node::NestedUseTree(..) | Node::Item(_)
                if is_bang_macro && !please_inline && !is_glob && is_hidden =>
            {
                return false;
            }
            Node::Item(&hir::Item { kind: hir::ItemKind::Mod(_, m), .. }) if is_glob => {
                let prev = mem::replace(&mut self.inlining, true);
                let prev_glob = mem::replace(&mut self.glob_mode, GlobMode::Everything);
                for &i in m.item_ids {
                    let i = tcx.hir_item(i);
                    self.visit_item_inner(i, None, Some(import_id.unwrap_or(def_id)));
                }
                self.glob_mode = prev_glob;
                self.inlining = prev;
                true
            }
            Node::Item(it) if !is_glob => {
                debug!("inlining item");
                let prev = mem::replace(&mut self.inlining, true);
                self.visit_item_inner(it, renamed, Some(import_id.unwrap_or(def_id)));
                self.inlining = prev;
                true
            }
            Node::ForeignItem(it) if !is_glob => {
                let prev = mem::replace(&mut self.inlining, true);
                self.visit_foreign_item_inner(it, renamed, Some(import_id.unwrap_or(def_id)));
                self.inlining = prev;
                true
            }
            _ => false,
        };
        self.view_item_stack.remove(&res_did);
        if inlined {
            self.cx.cache.inlined_items.insert(ori_res_did);
        }
        inlined
    }

    /// Returns `true` if the item is visible, meaning it's not `#[doc(hidden)]` or private.
    ///
    /// This function takes into account the entire re-export `use` chain, so it needs the
    /// ID of the "leaf" `use` and the ID of the "root" item.
    #[instrument(level = "debug", skip(self), ret)]
    fn reexport_public_and_not_hidden(
        &self,
        import_def_id: LocalDefId,
        target_def_id: LocalDefId,
    ) -> bool {
        if self.cx.document_hidden() {
            return true;
        }
        let tcx = self.cx.tcx;
        let item_def_id = reexport_chain(tcx, import_def_id, target_def_id.to_def_id())
            .iter()
            .flat_map(|reexport| reexport.id())
            .map(|id| id.expect_local())
            .nth(1)
            .unwrap_or(target_def_id);
        debug!(?item_def_id);

        item_def_id != import_def_id
            && self.cx.cache.effective_visibilities.is_directly_public(tcx, item_def_id.to_def_id())
            && !tcx.is_doc_hidden(item_def_id)
            && !inherits_doc_hidden(tcx, item_def_id, None)
    }

    #[inline]
    fn add_impl_to_current_mod(&mut self, item: &'tcx hir::Item<'_>, impl_: hir::Impl<'_>) {
        self.add_to_current_mod(
            item,
            // The symbol here is used as a "sentinel" value and has no meaning in
            // itself. It just tells that this is an inlined impl and that it should not
            // be cleaned as a normal `ImplItem` but instead as a `PlaceholderImplItem`.
            // It's to ensure that `doc_cfg` inheritance works as expected.
            if impl_.of_trait.is_none() { None } else { Some(rustc_span::symbol::kw::Impl) },
            None,
        );
    }

    #[inline]
    #[instrument(level = "debug", skip(self))]
    fn add_to_current_mod(
        &mut self,
        item: &'tcx hir::Item<'_>,
        mut renamed: Option<Symbol>,
        import_id: Option<LocalDefId>,
    ) {
        if self.is_importable_from_parent
            // If we're inside an item, only impl blocks and `macro_rules!` with the `macro_export`
            // attribute can still be visible.
            || match item.kind {
                hir::ItemKind::Impl(..) => true,
                hir::ItemKind::Macro(_, _, _) => {
                    find_attr!(self.cx.tcx, item.owner_id.def_id, MacroExport{..})
                }
                _ => false,
            }
        {
            if renamed == item.kind.ident().map(|ident| ident.name) {
                renamed = None;
            }
            let key = (item.owner_id.def_id, renamed);
            self.modules
                .last_mut()
                .unwrap()
                .items
                .entry(key)
                .or_insert_with(|| ItemEntry { item, renamed, import_ids: vec![] })
                .import_ids
                .extend(import_id);
        }
    }

    #[instrument(level = "debug", skip(self))]
    fn visit_item_inner(
        &mut self,
        item: &'tcx hir::Item<'_>,
        renamed: Option<Symbol>,
        import_id: Option<LocalDefId>,
    ) {
        if self.inside_body {
            // Only impls can be "seen" outside a body. For example:
            //
            // ```
            // struct Bar;
            //
            // fn foo() {
            //     impl Bar { fn bar() {} }
            // }
            // Bar::bar();
            // ```
            if let hir::ItemKind::Impl(impl_) = item.kind {
                self.add_impl_to_current_mod(item, impl_);
            }
            return;
        }
        let get_name = || renamed.unwrap_or(item.kind.ident().unwrap().name);
        let tcx = self.cx.tcx;

        let def_id = item.owner_id.to_def_id();
        // Explanations: if the item is public, nothing more to check. If not, then we check if
        // we're documenting private item. If we are, then we want all items, except if it's a
        // `use`. In this case, we want to check if it's a reexport.
        let is_pub = tcx.visibility(def_id).is_public()
            || (self.cx.document_private()
                && (!matches!(item.kind, hir::ItemKind::Use(..))
                    || def_id.as_local().is_some_and(|def_id| {
                        tcx.visibility(def_id).is_accessible_from(CRATE_DEF_ID, tcx)
                    })));

        if is_pub {
            self.store_path(item.owner_id.to_def_id());
        }

        match item.kind {
            hir::ItemKind::ForeignMod { items, .. } => {
                for &item in items {
                    let item = tcx.hir_foreign_item(item);
                    self.visit_foreign_item_inner(item, None, None);
                }
            }
            // If we're inlining, skip private items.
            _ if self.inlining && !is_pub => {}
            hir::ItemKind::GlobalAsm { .. } => {}
            hir::ItemKind::Use(ref tree) => {
                self.visit_use_inner(
                    item,
                    renamed,
                    import_id,
                    is_pub,
                    item.owner_id.def_id,
                    item.hir_id(),
                    tree,
                    None,
                );
            }
            hir::ItemKind::Macro(_, macro_def, _) => {
                // `#[macro_export] macro_rules!` items are handled separately in `visit()`,
                // above, since they need to be documented at the module top level. Accordingly,
                // we only want to handle macros if one of three conditions holds:
                //
                // 1. This macro was defined by `macro`, and thus isn't covered by the case
                //    above.
                // 2. This macro isn't marked with `#[macro_export]`, and thus isn't covered
                //    by the case above.
                // 3. We're inlining, since a reexport where inlining has been requested
                //    should be inlined even if it is also documented at the top level.

                let def_id = item.owner_id.to_def_id();
                let is_macro_2_0 = !macro_def.macro_rules;
                let nonexported = !find_attr!(tcx, def_id, MacroExport { .. });

                if is_macro_2_0 || nonexported || self.inlining {
                    self.add_to_current_mod(item, renamed, import_id);
                }
            }
            hir::ItemKind::Mod(_, m) => {
                self.enter_mod(item.owner_id.def_id, m, get_name(), renamed, import_id);
            }
            hir::ItemKind::Fn { .. }
            | hir::ItemKind::ExternCrate(..)
            | hir::ItemKind::Enum(..)
            | hir::ItemKind::Struct(..)
            | hir::ItemKind::Union(..)
            | hir::ItemKind::TyAlias(..)
            | hir::ItemKind::Static(..)
            | hir::ItemKind::Trait { .. }
            | hir::ItemKind::TraitAlias(..) => {
                self.add_to_current_mod(item, renamed, import_id);
            }
            hir::ItemKind::Const(..) => {
                // Underscore constants do not correspond to a nameable item and
                // so are never useful in documentation.
                if get_name() != kw::Underscore {
                    self.add_to_current_mod(item, renamed, import_id);
                }
            }
            hir::ItemKind::Impl(impl_) => {
                // Don't duplicate impls when inlining, we'll pick
                // them up regardless of where they're located.
                if !self.inlining {
                    self.add_impl_to_current_mod(item, impl_);
                }
            }
            hir::ItemKind::TestBinderConstraints { .. } => {}
        }
    }

    #[instrument(level = "debug", skip(self))]
    fn visit_use_inner(
        &mut self,
        item: &'tcx hir::Item<'tcx>,
        renamed: Option<Symbol>,
        import_id: Option<LocalDefId>,
        is_pub: bool,
        def_id: LocalDefId,
        hir_id: HirId,
        tree: &hir::UseTree<'tcx>,
        tree_parent: Option<Symbol>,
    ) {
        let tcx = self.cx.tcx;

        // The parent segment is the last non-`self` module in the prefix
        let tree_parent = tree
            .prefix
            .segments
            .iter()
            .map(|seg| seg.ident.name)
            .rfind(|sym| *sym != kw::SelfLower)
            .or(tree_parent);

        for res in tree.prefix.res.present_items() {
            // Struct and variant constructors and proc macro stubs always show up alongside
            // their definitions, we've already processed them so just discard these.
            if should_ignore_res(res) {
                continue;
            }

            let attrs = tcx.hir_attrs(hir_id);

            // If there was a private module in the current path then don't bother inlining
            // anything as it will probably be stripped anyway.
            if is_pub && (self.inside_public_path || self.cx.document_private()) {
                let please_inline = if let Some(res_did) = res.opt_def_id()
                    && matches!(tcx.def_kind(res_did), DefKind::Macro(MacroKinds::BANG))
                {
                    crate::clean::macro_reexport_is_inline(tcx, def_id, res_did)
                } else {
                    find_attr!(
                        attrs,
                        Doc(d)
                        if d.inline.is_some_and(|(inline, _)| inline == DocInline::Inline)
                    )
                };
                let ident = match (tree.kind, self.glob_mode) {
                    (hir::UseKind::Single(ident), GlobMode::NoGlob | GlobMode::Everything) => Some(
                        if ident.name == kw::SelfLower
                            && let Some(parent) = tree_parent
                        {
                            parent
                        } else {
                            ident.name
                        },
                    ),
                    (hir::UseKind::Glob, GlobMode::Only | GlobMode::Everything) => None,
                    (hir::UseKind::Single(_), GlobMode::Only)
                    | (hir::UseKind::Glob, GlobMode::NoGlob) => continue,
                    (hir::UseKind::Nested { items }, _) => {
                        for (tree, hir_id, def_id) in items {
                            self.visit_use_inner(
                                item,
                                renamed,
                                import_id,
                                is_pub,
                                *def_id,
                                *hir_id,
                                tree,
                                tree_parent,
                            );
                        }
                        continue;
                    }
                };
                if self.maybe_inline_local(def_id, res, ident, please_inline, import_id) {
                    debug!("Inlining {:?}", def_id);
                    continue;
                }
            }
            self.add_to_current_mod(item, renamed, import_id);
        }
    }

    fn visit_foreign_item_inner(
        &mut self,
        item: &'tcx hir::ForeignItem<'_>,
        renamed: Option<Symbol>,
        import_id: Option<LocalDefId>,
    ) {
        // If inlining we only want to include public functions.
        if !self.inlining || self.cx.tcx.visibility(item.owner_id).is_public() {
            self.modules.last_mut().unwrap().foreigns.push(Foreign { item, renamed, import_id });
        }
    }

    /// This method will create a new module and push it onto the "modules stack" then call
    /// `visit_mod_contents`. Once done, it'll remove it from the "modules stack" and instead
    /// add into the list of modules of the current module.
    fn enter_mod(
        &mut self,
        id: LocalDefId,
        m: &'tcx hir::Mod<'tcx>,
        name: Symbol,
        renamed: Option<Symbol>,
        import_id: Option<LocalDefId>,
    ) {
        self.modules.push(Module::new(name, id, m.spans.inner_span, renamed, import_id));

        self.visit_mod_contents(id, m);

        let last = self.modules.pop().unwrap();
        self.modules.last_mut().unwrap().mods.push(last);
    }
}

// We need to implement this visitor so it'll go everywhere and retrieve items we're interested in
// such as impl blocks in const blocks.
impl<'tcx> Visitor<'tcx> for RustdocVisitor<'_, 'tcx> {
    type NestedFilter = nested_filter::All;

    fn maybe_tcx(&mut self) -> Self::MaybeTyCtxt {
        self.cx.tcx
    }

    #[instrument(level = "debug", skip(self))]
    fn visit_item(&mut self, i: &'tcx hir::Item<'tcx>) {
        self.visit_item_inner(i, None, None);
        let new_value = self.is_importable_from_parent
            && matches!(
                i.kind,
                hir::ItemKind::Mod(..)
                    | hir::ItemKind::ForeignMod { .. }
                    | hir::ItemKind::Impl(..)
                    | hir::ItemKind::Trait { .. }
            );
        let prev = mem::replace(&mut self.is_importable_from_parent, new_value);
        walk_item(self, i);
        self.is_importable_from_parent = prev;
    }

    fn visit_mod(&mut self, _: &hir::Mod<'tcx>, _: Span, _: LocalModId) {
        // Handled in `visit_item_inner`
    }

    fn visit_use(
        &mut self,
        _: &hir::UseTree<'tcx>,
        _: hir::HirId,
        _: rustc_span::def_id::LocalDefId,
    ) {
        // Handled in `visit_item_inner`
    }

    fn visit_path(&mut self, _: &hir::Path<'tcx>, _: hir::HirId) {
        // Handled in `visit_item_inner`
    }

    fn visit_label(&mut self, _: &rustc_ast::Label) {
        // Unneeded.
    }

    fn visit_infer(
        &mut self,
        _inf_id: hir::HirId,
        _inf_span: Span,
        _kind: hir::intravisit::InferKind<'tcx>,
    ) -> Self::Result {
        // Unneeded
    }

    fn visit_lifetime(&mut self, _: &hir::Lifetime) {
        // Unneeded.
    }

    fn visit_body(&mut self, b: &hir::Body<'tcx>) {
        let prev = mem::replace(&mut self.inside_body, true);
        walk_body(self, b);
        self.inside_body = prev;
    }
}
