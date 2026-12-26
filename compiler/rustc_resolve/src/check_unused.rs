//
// Unused import checking
//
// Although this is mostly a lint pass, it lives in here because it depends on
// resolve data structures and because it finalises the privacy information for
// `use` items.
//
// Unused trait imports can't be checked until the method resolution. We save
// candidates here, and do the actual check in rustc_hir_analysis/check_unused.rs.
//
// Checking for unused imports is split into three steps:
//
//  - `UnusedImportCheckVisitor` visits the `use` items collected during late
//    resolution to find all the unused imports inside of `UseTree`s, recording
//    their `NodeId`s and grouping them by the parent `use` item
//
//  - `calc_unused_spans` then walks over all the `use` items marked in the
//    previous step to collect the spans associated with the `NodeId`s and to
//    calculate the spans that can be removed by rustfix; This is done in a
//    separate step to be able to collapse the adjacent spans that rustfix
//    will remove
//
//  - `check_unused` finally emits the diagnostics based on the data generated
//    in the last step

use std::borrow::Cow;

use rustc_ast::visit::{self, Visitor};
use rustc_ast::{self as ast, NodeId, UseTree};
use rustc_data_structures::fx::{FxHashMap, FxIndexMap, FxIndexSet};
use rustc_data_structures::unord::UnordSet;
use rustc_errors::{DiagArgValue, Diagnostic, LintBuffer, MultiSpan};
use rustc_hir::def::{DefKind, Res};
use rustc_hir::def_id::LocalDefId;
use rustc_lint_defs::builtin::{
    MACRO_USE_EXTERN_CRATE, UNUSED_EXTERN_CRATES, UNUSED_IMPORTS, UNUSED_QUALIFICATIONS,
};
use rustc_span::{DUMMY_SP, Ident, Span, kw};

use crate::imports::{Import, ImportKind};
use crate::{DeclKind, IdentKey, LateDecl, Resolver, diagnostics, module_to_string, with_owner};

struct UnusedImport {
    use_tree: ast::UseTree,
    use_tree_id: ast::NodeId,
    item_span: Span,
    unused: UnordSet<ast::NodeId>,
    use_tree_def_id: LocalDefId,
    contains_attributes: bool,
}

impl UnusedImport {
    fn add(&mut self, id: ast::NodeId) {
        self.unused.insert(id);
    }
}

struct UnusedImportCheckVisitor<'a, 'ra, 'tcx> {
    r: &'a mut Resolver<'ra, 'tcx>,
    /// All the (so far) unused imports, grouped path list
    unused_imports: FxIndexMap<ast::NodeId, UnusedImport>,
    extern_crate_items: Vec<ExternCrateToLint>,
    base_use_tree: Option<&'a ast::UseTree>,
    item_span: Span,
}

struct ExternCrateToLint {
    id: ast::NodeId,
    /// Span from the item
    span: Span,
    /// Span to use to suggest complete removal.
    span_with_attributes: Span,
    /// Span of the visibility, if any.
    vis_span: Span,
    /// Whether the item has attrs.
    has_attrs: bool,
    /// Name used to refer to the crate.
    ident: Ident,
    /// Whether the statement renames the crate `extern crate orig_name as new_name;`.
    renames: bool,
}

impl<'a, 'ra, 'tcx> UnusedImportCheckVisitor<'a, 'ra, 'tcx> {
    // We have information about whether `use` (import) items are actually
    // used now. If an import is not used at all, we signal a lint error.
    fn check_import(&mut self, id: ast::NodeId, def_id: LocalDefId) {
        let used = self.r.used_imports.contains(&id);
        if !used {
            if self.r.maybe_unused_trait_imports.contains(&def_id) {
                // Check later.
                return;
            }
            self.unused_import().add(id);
        } else {
            // This trait import is definitely used, in a way other than
            // method resolution.
            // FIXME(#120456) - is `swap_remove` correct?
            self.r.maybe_unused_trait_imports.swap_remove(&def_id);
            if let Some(i) = self.unused_imports.get_mut(&self.r.current_owner.id) {
                i.unused.remove(&id);
            }
        }
    }

    fn check_use_tree(&mut self, use_tree: &'a ast::UseTree, id: ast::NodeId, def_id: LocalDefId) {
        if self.r.effective_visibilities.is_exported(def_id) {
            self.check_import_as_underscore(use_tree, id);
            self.r.maybe_unused_trait_imports.swap_remove(&def_id);
            return;
        }

        if let ast::UseTreeKind::Nested { ref items, .. } = use_tree.kind {
            if items.is_empty() {
                self.unused_import().add(id);
            }
        } else {
            self.check_import(id, def_id);
        }
    }

    fn unused_import(&mut self) -> &mut UnusedImport {
        let use_tree_id = self.r.current_owner.id;
        let use_tree = self.base_use_tree.unwrap().clone();
        let item_span = self.item_span;

        self.unused_imports.entry(use_tree_id).or_insert_with(|| UnusedImport {
            use_tree,
            use_tree_id,
            item_span,
            unused: Default::default(),
            use_tree_def_id: self.r.current_owner.def_id,
            contains_attributes: false,
        })
    }

    fn check_import_as_underscore(&mut self, item: &ast::UseTree, id: ast::NodeId) {
        match item.kind {
            ast::UseTreeKind::Simple(Some(ident)) => {
                if ident.name == kw::Underscore
                    && !matches!(
                        self.r.current_owner.import_res.get(&id).and_then(|res| res.type_ns),
                        Some(Res::Def(DefKind::Trait | DefKind::TraitAlias, _))
                    )
                {
                    self.unused_import().add(id);
                }
            }
            ast::UseTreeKind::Nested { ref items, .. } => self.check_imports_as_underscore(items),
            _ => {}
        }
    }

    fn check_imports_as_underscore(&mut self, items: &[ast::AnnotatableUseTree]) {
        for use_tree in items {
            self.check_import_as_underscore(&use_tree.inner, use_tree.id);
        }
    }

    fn report_unused_extern_crate_items(
        &mut self,
        maybe_unused_extern_crates: FxHashMap<ast::NodeId, Span>,
    ) {
        let tcx = self.r.tcx();
        for extern_crate in &self.extern_crate_items {
            let warn_if_unused = !extern_crate.ident.name.as_str().starts_with('_');

            // If the crate is fully unused, we suggest removing it altogether.
            // We do this in any edition.
            if warn_if_unused {
                if let Some(&span) = maybe_unused_extern_crates.get(&extern_crate.id) {
                    self.r.lint_buffer.buffer_lint(
                        UNUSED_EXTERN_CRATES,
                        extern_crate.id,
                        span,
                        crate::diagnostics::UnusedExternCrate {
                            span: extern_crate.span,
                            removal_span: extern_crate.span_with_attributes,
                        },
                    );
                    continue;
                }
            }

            // If we are not in Rust 2018 edition, then we don't make any further
            // suggestions.
            if !tcx.sess.at_least_rust_2018() {
                continue;
            }

            // If the extern crate has any attributes, they may have funky
            // semantics we can't faithfully represent using `use` (most
            // notably `#[macro_use]`). Ignore it.
            if extern_crate.has_attrs {
                continue;
            }

            // If the extern crate is renamed, then we cannot suggest replacing it with a use as this
            // would not insert the new name into the prelude, where other imports in the crate may be
            // expecting it.
            if extern_crate.renames {
                continue;
            }

            // If the extern crate isn't in the extern prelude,
            // there is no way it can be written as a `use`.
            if self
                .r
                .extern_prelude
                .get(&IdentKey::new(extern_crate.ident))
                .is_none_or(|entry| entry.introduced_by_item())
            {
                continue;
            }

            let module = self
                .r
                .get_nearest_non_block_module(self.r.owner_def_id(extern_crate.id).to_def_id());
            if module.no_implicit_prelude {
                // If the module has `no_implicit_prelude`, then we don't suggest
                // replacing the extern crate with a use, as it would not be
                // inserted into the prelude. User writes `extern` style deliberately.
                continue;
            }

            let vis_span = extern_crate
                .vis_span
                .find_ancestor_inside(extern_crate.span)
                .unwrap_or(extern_crate.vis_span);
            let ident_span = extern_crate
                .ident
                .span
                .find_ancestor_inside(extern_crate.span)
                .unwrap_or(extern_crate.ident.span);

            self.r.lint_buffer.buffer_lint(
                UNUSED_EXTERN_CRATES,
                extern_crate.id,
                extern_crate.span,
                crate::diagnostics::ExternCrateNotIdiomatic {
                    span: vis_span.between(ident_span),
                    code: if vis_span.is_empty() { "use " } else { " use " },
                },
            );
        }
    }
}

impl<'a, 'ra, 'tcx> AsMut<Resolver<'ra, 'tcx>> for UnusedImportCheckVisitor<'a, 'ra, 'tcx> {
    fn as_mut(&mut self) -> &mut Resolver<'ra, 'tcx> {
        self.r
    }
}

impl<'a, 'ra, 'tcx> Visitor<'a> for UnusedImportCheckVisitor<'a, 'ra, 'tcx> {
    // Don't walk into attributes because imports can appear
    // inside (e.g #[doc = {use std::{io,fmt};}]). They have
    // a different owner, so they will cause an ICE if we visit
    // them. Note that this doc attribute is not valid and will
    // be rejected during AST lowering.
    fn visit_attribute(&mut self, _: &'a rustc_ast::Attribute) {}

    fn visit_item(&mut self, item: &'a ast::Item) {
        self.item_span = item.span_with_attributes();
        match &item.kind {
            // Ignore imports with a dummy span because this means that they
            // were generated in some fashion by the compiler and we don't need
            // to consider them.
            ast::ItemKind::Use(..) if item.span.is_dummy() => return,
            // Use the base UseTree's NodeId as the item id
            // This allows the grouping of all the lints in the same item
            ast::ItemKind::Use(use_tree) => {
                self.base_use_tree = Some(use_tree);
                self.check_use_tree(use_tree, item.id, self.r.current_owner.def_id);
            }
            &ast::ItemKind::ExternCrate(orig_name, ident) => {
                self.extern_crate_items.push(ExternCrateToLint {
                    id: item.id,
                    span: item.span,
                    vis_span: item.vis.span,
                    span_with_attributes: item.span_with_attributes(),
                    has_attrs: !item.attrs.is_empty(),
                    ident,
                    renames: orig_name.is_some(),
                });
            }
            _ => {}
        }

        visit::walk_item(self, item);
    }

    fn visit_annotatable_use_tree(&mut self, tree: &'a ast::AnnotatableUseTree) {
        if !tree.attrs.is_empty() {
            self.unused_import().contains_attributes = true;
        }
        self.check_use_tree(&tree.inner, tree.id, self.r.local_def_id(tree.id));
        visit::walk_annotatable_use_tree(self, tree);
    }
}

enum UnusedSpanResult {
    Used,
    Unused { spans: Vec<Span>, remove: Span },
    PartialUnused { spans: Vec<Span>, remove: Vec<Span> },
}

fn calc_unused_spans(
    unused_import: &UnusedImport,
    use_tree: &ast::UseTree,
    use_tree_id: ast::NodeId,
) -> UnusedSpanResult {
    // The full span is the whole item's span if this current tree is not nested inside another
    // This tells rustfix to remove the whole item if all the imports are unused
    let full_span = if unused_import.use_tree.span() == use_tree.span() {
        unused_import.item_span
    } else {
        use_tree.span()
    };
    match use_tree.kind {
        ast::UseTreeKind::Simple(..) | ast::UseTreeKind::Glob(_) => {
            if unused_import.unused.contains(&use_tree_id) {
                UnusedSpanResult::Unused { spans: vec![use_tree.span()], remove: full_span }
            } else {
                UnusedSpanResult::Used
            }
        }
        ast::UseTreeKind::Nested { items: ref nested, span: tree_span } => {
            if nested.is_empty() {
                return UnusedSpanResult::Unused {
                    spans: vec![use_tree.span()],
                    remove: full_span,
                };
            }

            let mut unused_spans = Vec::new();
            let mut to_remove = Vec::new();
            let mut used_children = 0;
            let mut contains_self = false;
            let mut previous_unused = false;
            for (pos, use_tree) in nested.iter().enumerate() {
                let remove = match calc_unused_spans(unused_import, &use_tree.inner, use_tree.id) {
                    UnusedSpanResult::Used => {
                        used_children += 1;
                        None
                    }
                    UnusedSpanResult::Unused { mut spans, remove } => {
                        unused_spans.append(&mut spans);
                        Some(remove)
                    }
                    UnusedSpanResult::PartialUnused { mut spans, remove: mut to_remove_extra } => {
                        used_children += 1;
                        unused_spans.append(&mut spans);
                        to_remove.append(&mut to_remove_extra);
                        None
                    }
                };
                if let Some(remove) = remove {
                    let remove_span = if nested.len() == 1 {
                        remove
                    } else if pos == nested.len() - 1 || used_children > 0 {
                        // Delete everything from the end of the last import, to delete the
                        // previous comma
                        nested[pos - 1].inner.hi_span().shrink_to_hi().to(use_tree.inner.hi_span())
                    } else {
                        // Delete everything until the next import, to delete the trailing commas
                        let inner = &nested[pos + 1].inner;
                        use_tree.inner.prefix.span.to(inner.prefix.span.shrink_to_lo())
                    };

                    // Try to collapse adjacent spans into a single one. This prevents all cases of
                    // overlapping removals, which are not supported by rustfix
                    if previous_unused && !to_remove.is_empty() {
                        let previous = to_remove.pop().unwrap();
                        to_remove.push(previous.to(remove_span));
                    } else {
                        to_remove.push(remove_span);
                    }
                }
                contains_self |= use_tree.inner.prefix == kw::SelfLower
                    && matches!(use_tree.inner.kind, ast::UseTreeKind::Simple(_))
                    && !unused_import.unused.contains(&use_tree.id);
                previous_unused = remove.is_some();
            }
            if unused_spans.is_empty() {
                UnusedSpanResult::Used
            } else if used_children == 0 {
                UnusedSpanResult::Unused { spans: unused_spans, remove: full_span }
            } else {
                // If there is only one remaining child that is used, the braces around the use
                // tree are not needed anymore. In that case, we determine the span of the left
                // brace and the right brace, and tell rustfix to remove them as well.
                //
                // This means that `use a::{B, C};` will be turned into `use a::B;` rather than
                // `use a::{B};`, removing a rustfmt roundtrip.
                //
                // Note that we cannot remove the braces if the only item inside the use tree is
                // `self`: `use foo::{self};` is valid Rust syntax, while `use foo::self;` errors
                // out. We also cannot turn `use foo::{self}` into `use foo`, as the former doesn't
                // import types with the same name as the module.
                if used_children == 1 && !contains_self {
                    // Left brace, from the start of the nested group to the first item.
                    to_remove.push(
                        tree_span.shrink_to_lo().to(nested
                            .first()
                            .unwrap()
                            .inner
                            .prefix
                            .span
                            .shrink_to_lo()),
                    );
                    // Right brace, from the end of the last item to the end of the nested group.
                    to_remove.push(
                        nested
                            .last()
                            .unwrap()
                            .inner
                            .hi_span()
                            .shrink_to_hi()
                            .to(tree_span.shrink_to_hi()),
                    );
                }

                UnusedSpanResult::PartialUnused { spans: unused_spans, remove: to_remove }
            }
        }
    }
}

impl Resolver<'_, '_> {
    pub(crate) fn check_unused(&mut self, use_items: Vec<&ast::Item>) {
        let tcx = self.tcx;
        let mut maybe_unused_extern_crates = FxHashMap::default();

        for import in self.potentially_unused_imports.iter() {
            match import.kind {
                _ if import.vis.is_public()
                    || import.span.is_dummy()
                    || self.import_use_map.contains_key(import) =>
                {
                    if let ImportKind::MacroUse { .. } = import.kind {
                        if !import.span.is_dummy() {
                            self.lint_buffer.buffer_lint(
                                MACRO_USE_EXTERN_CRATE,
                                import.root_id,
                                import.span,
                                crate::diagnostics::MacroUseDeprecated,
                            );
                        }
                    }
                }
                ImportKind::ExternCrate { id, def_id, .. } => {
                    if self.extern_crate_map.get(&def_id).is_none_or(|&cnum| {
                        !tcx.is_compiler_builtins(cnum)
                            && !tcx.is_panic_runtime(cnum)
                            && !tcx.has_global_allocator(cnum)
                            && !tcx.has_panic_handler(cnum)
                            && tcx
                                .externally_implementable_items(cnum)
                                .values()
                                .all(|(_, defs)| defs.is_empty())
                    }) {
                        maybe_unused_extern_crates.insert(id, import.span);
                    }
                }
                ImportKind::MacroUse { .. } => {
                    self.lint_buffer.buffer_lint(
                        UNUSED_IMPORTS,
                        import.root_id,
                        import.span,
                        crate::diagnostics::UnusedMacroUse,
                    );
                }
                _ => {}
            }
        }

        let mut visitor = UnusedImportCheckVisitor {
            r: self,
            unused_imports: Default::default(),
            extern_crate_items: Default::default(),
            base_use_tree: None,
            item_span: DUMMY_SP,
        };
        // `use_items` is in crate DFS order, so diagnostics and side effects are unchanged.
        for item in use_items {
            with_owner(&mut visitor, item.id, |visitor| visitor.visit_item(item))
        }

        visitor.report_unused_extern_crate_items(maybe_unused_extern_crates);

        for unused in visitor.unused_imports.values() {
            // FIXME: See `https://rust-lang.zulipchat.com/#narrow/channel/182449-
            // t-compiler.2Fhelp/topic/finding.20for.20a.20mentor/near/652110142`
            // This should be fixed before stabilizing the feature.
            if unused.contains_attributes && visitor.r.tcx.features().attrs_in_use_trees() {
                report_individuals_in_use_tree(
                    &mut visitor.r.lint_buffer,
                    unused,
                    &unused.use_tree,
                    unused.use_tree_id,
                    visitor.r.tcx.sess,
                );
            } else {
                report_clustering(unused, visitor.r);
            }
        }

        let unused_imports = visitor.unused_imports;
        let mut check_redundant_imports = FxIndexSet::default();
        for module in &self.local_modules {
            for (_key, resolution) in self.resolutions(module.to_module()).iter() {
                if let Some(decl) = resolution.borrow_checked(self).best_decl()
                    && let DeclKind::Import { import, .. } = decl.kind
                    && let ImportKind::Single { id, .. } = import.kind
                {
                    if let Some(unused_import) = unused_imports.get(&import.root_id)
                        && unused_import.unused.contains(&id)
                    {
                        continue;
                    }

                    check_redundant_imports.insert(import);
                }
            }
        }

        let mut redundant_imports = UnordSet::default();
        for import in check_redundant_imports {
            if self.check_for_redundant_imports(import)
                && let Some(id) = import.id()
            {
                redundant_imports.insert(id);
            }
        }

        // The lint fixes for unused_import and unnecessary_qualification may conflict.
        // Deleting both unused imports and unnecessary segments of an item may result
        // in the item not being found.
        for unn_qua in &self.potentially_unnecessary_qualifications {
            if let LateDecl::Decl(decl) = unn_qua.decl
                && let DeclKind::Import { import, .. } = decl.kind
                && (is_unused_import(import, &unused_imports)
                    || is_redundant_import(import, &redundant_imports))
            {
                continue;
            }

            self.lint_buffer.buffer_lint(
                UNUSED_QUALIFICATIONS,
                unn_qua.node_id,
                unn_qua.path_span,
                diagnostics::UnusedQualifications { removal_span: unn_qua.removal_span },
            );
        }

        fn is_redundant_import(
            import: Import<'_>,
            redundant_imports: &UnordSet<ast::NodeId>,
        ) -> bool {
            if let Some(id) = import.id()
                && redundant_imports.contains(&id)
            {
                return true;
            }
            false
        }

        fn is_unused_import(
            import: Import<'_>,
            unused_imports: &FxIndexMap<ast::NodeId, UnusedImport>,
        ) -> bool {
            if let Some(unused_import) = unused_imports.get(&import.root_id)
                && let Some(id) = import.id()
                && unused_import.unused.contains(&id)
            {
                return true;
            }
            false
        }

        fn report_individuals_in_use_tree(
            lint_buffer: &mut LintBuffer,
            unused_import: &UnusedImport,
            use_tree: &UseTree,
            use_tree_id: NodeId,
            sess: &rustc_session::Session,
        ) {
            match use_tree.kind {
                ast::UseTreeKind::Simple(..) | ast::UseTreeKind::Glob(_) => {
                    if unused_import.unused.contains(&use_tree_id) {
                        let snippet =
                            sess.source_map().span_to_snippet(use_tree.span()).unwrap_or_default();
                        lint_buffer.buffer_lint(
                            UNUSED_IMPORTS,
                            use_tree_id,
                            use_tree.span(),
                            diagnostics::UnusedImports {
                                sugg: None,
                                test_module_span: None,
                                span_snippets: DiagArgValue::Str(Cow::from(format!("`{snippet}`"))),
                                num_snippets: 1,
                            },
                        );
                    }
                }
                ast::UseTreeKind::Nested { ref items, span: _ } => {
                    if items.is_empty() {
                        let snippet =
                            sess.source_map().span_to_snippet(use_tree.span()).unwrap_or_default();
                        lint_buffer.buffer_lint(
                            UNUSED_IMPORTS,
                            use_tree_id,
                            use_tree.span(),
                            diagnostics::UnusedImports {
                                sugg: None,
                                test_module_span: None,
                                span_snippets: DiagArgValue::Str(Cow::from(format!("`{snippet}`"))),
                                num_snippets: 1,
                            },
                        );
                    } else {
                        for usetree in items.iter() {
                            report_individuals_in_use_tree(
                                lint_buffer,
                                unused_import,
                                &usetree.inner,
                                usetree.id,
                                sess,
                            );
                        }
                    }
                }
            }
        }

        fn report_clustering(unused: &UnusedImport, resolver: &mut Resolver<'_, '_>) {
            let tcx = resolver.tcx;
            let (spans, remove_spans) =
                match calc_unused_spans(unused, &unused.use_tree, unused.use_tree_id) {
                    UnusedSpanResult::Used => {
                        return;
                    }
                    UnusedSpanResult::Unused { spans, remove } => (spans, vec![remove]),
                    UnusedSpanResult::PartialUnused { spans, remove } => (spans, remove),
                };

            let ms = MultiSpan::from_spans(spans);

            let mut span_snippets = ms
                .primary_spans()
                .iter()
                .filter_map(|span| tcx.sess.source_map().span_to_snippet(*span).ok())
                .map(|s| format!("`{s}`"))
                .collect::<Vec<String>>();
            span_snippets.sort();

            let remove_whole_use = remove_spans.len() == 1 && remove_spans[0] == unused.item_span;
            let num_to_remove = ms.primary_spans().len();
            // Only offer rustfix suggestions for spans that point at directly editable code.
            let can_suggest_removal =
                remove_spans.iter().all(|span| span.can_be_used_for_suggestions());

            // If we are in the `--test` mode, suppress a help that adds the `#[cfg(test)]`
            // attribute; however, if not, suggest adding the attribute. There is no way to
            // retrieve attributes here because we do not have a `TyCtxt` yet.
            let test_module_span = if tcx.sess.is_test_crate() {
                None
            } else {
                let parent_module =
                    resolver.get_nearest_non_block_module(unused.use_tree_def_id.to_def_id());
                match module_to_string(parent_module) {
                    Some(module)
                        if module == "test"
                            || module == "tests"
                            || module.starts_with("test_")
                            || module.starts_with("tests_")
                            || module.ends_with("_test")
                            || module.ends_with("_tests") =>
                    {
                        Some(parent_module.span)
                    }
                    _ => None,
                }
            };

            resolver.lint_buffer.dyn_buffer_lint_any(
                UNUSED_IMPORTS,
                unused.use_tree_id,
                ms,
                move |dcx, level, sess| {
                    let sugg = can_suggest_removal.then(|| {
                        if remove_whole_use {
                            diagnostics::UnusedImportsSugg::RemoveWholeUse { span: remove_spans[0] }
                        } else {
                            diagnostics::UnusedImportsSugg::RemoveImports {
                                remove_spans,
                                num_to_remove,
                            }
                        }
                    });
                    let test_module_span = test_module_span.map(|span| {
                        sess.downcast_ref::<rustc_session::Session>()
                            .expect("expected a `Session`")
                            .source_map()
                            .guess_head_span(span)
                    });

                    diagnostics::UnusedImports {
                        sugg,
                        test_module_span,
                        num_snippets: span_snippets.len(),
                        span_snippets: DiagArgValue::StrListSepByAnd(
                            span_snippets.into_iter().map(Cow::Owned).collect(),
                        ),
                    }
                    .into_diag(dcx, level)
                },
            );
        }
    }
}
