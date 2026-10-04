//! Debugging code to test fingerprints computed for query results. For each node marked with
//! `#[rustc_clean]` we will compare the fingerprint from the current and from the previous
//! compilation session as appropriate:
//!
//! - `#[rustc_clean(cfg="rev2", except="typeck")]` if we are
//!   in `#[cfg(rev2)]`, then the fingerprints associated with
//!   `DepNode::typeck(X)` must be DIFFERENT (`X` is the `DefId` of the
//!   current node).
//! - `#[rustc_clean(cfg="rev2")]` same as above, except that the
//!   fingerprints must be the SAME (along with all other fingerprints).
//!
//! - `#[rustc_clean(cfg="rev2", loaded_from_disk="typeck")]` asserts that
//!   the query result for `DepNode::typeck(X)` was actually
//!   loaded from disk (not just marked green). This can be useful
//!   to ensure that a test is actually exercising the deserialization
//!   logic for a particular query result. This can be combined with
//!   `except`
//!
//! Errors are reported if we are in the suitable configuration but
//! the required condition is not met.

use rustc_attr_ir::{
    Attribute, AttributeKind, IncrementalStateAssertion, MetadataStateExpectation,
    RustcCleanAttribute, find_attr,
};
use rustc_data_structures::fx::FxHashSet;
use rustc_data_structures::unord::UnordSet;
use rustc_hir::def_id::{LOCAL_CRATE, LocalDefId};
use rustc_hir::{
    CRATE_HIR_ID, ImplItemKind, ItemKind as HirItem, Node as HirNode, TraitItemKind, intravisit,
};
use rustc_middle::dep_graph::{DepKind, DepNode, IncrCompSession, OldSession, dep_kind_from_label};
use rustc_middle::hir::nested_filter;
use rustc_middle::ty::TyCtxt;
use rustc_span::{Span, Symbol};
use tracing::debug;

use crate::diagnostics;

// Base and Extra labels to build up the labels

/// For typedef, constants, and statics
const BASE_CONST: &[DepKind] = &[DepKind::type_of];

/// DepNodes for functions + methods
const BASE_FN: &[DepKind] = &[
    // Callers will depend on the signature of these items, so we better test
    DepKind::fn_sig,
    DepKind::generics_of,
    DepKind::clauses_of,
    DepKind::type_of,
    // And a big part of compilation (that we eventually want to cache) is type inference
    // information:
    DepKind::typeck_root,
];

/// DepNodes for Hir, which is pretty much everything
const BASE_HIR: &[DepKind] = &[
    // hir_owner should be computed for all nodes
    DepKind::hir_owner,
];

/// `impl` implementation of struct/trait
const BASE_IMPL: &[DepKind] =
    &[DepKind::associated_item_def_ids, DepKind::generics_of, DepKind::impl_trait_header];

/// DepNodes for exported mir bodies, which is relevant in "executable"
/// code, i.e., functions+methods
const BASE_MIR: &[DepKind] = &[DepKind::optimized_mir, DepKind::promoted_mir];

/// Struct, Enum and Union DepNodes
///
/// Note that changing the type of a field does not change the type of the struct or enum, but
/// adding/removing fields or changing a fields name or visibility does.
const BASE_STRUCT: &[DepKind] = &[DepKind::generics_of, DepKind::clauses_of, DepKind::type_of];

/// Trait definition `DepNode`s.
/// Extra `DepNode`s for functions and methods.
const EXTRA_ASSOCIATED: &[DepKind] = &[DepKind::associated_item];

const EXTRA_TRAIT: &[DepKind] = &[];

// Fully Built Labels

const LABELS_CONST: &[&[DepKind]] = &[BASE_HIR, BASE_CONST];

/// Constant/Typedef in an impl
const LABELS_CONST_IN_IMPL: &[&[DepKind]] = &[BASE_HIR, BASE_CONST, EXTRA_ASSOCIATED];

/// Trait-Const/Typedef DepNodes
const LABELS_CONST_IN_TRAIT: &[&[DepKind]] = &[BASE_HIR, BASE_CONST, EXTRA_ASSOCIATED, EXTRA_TRAIT];

/// Function `DepNode`s.
const LABELS_FN: &[&[DepKind]] = &[BASE_HIR, BASE_MIR, BASE_FN];

/// Method `DepNode`s.
const LABELS_FN_IN_IMPL: &[&[DepKind]] = &[BASE_HIR, BASE_MIR, BASE_FN, EXTRA_ASSOCIATED];

/// Trait method `DepNode`s.
const LABELS_FN_IN_TRAIT: &[&[DepKind]] =
    &[BASE_HIR, BASE_MIR, BASE_FN, EXTRA_ASSOCIATED, EXTRA_TRAIT];

/// For generic cases like inline-assembly, modules, etc.
const LABELS_HIR_ONLY: &[&[DepKind]] = &[BASE_HIR];

/// Impl `DepNode`s.
const LABELS_TRAIT: &[&[DepKind]] =
    &[BASE_HIR, &[DepKind::associated_item_def_ids, DepKind::clauses_of, DepKind::generics_of]];

/// Impl `DepNode`s.
const LABELS_IMPL: &[&[DepKind]] = &[BASE_HIR, BASE_IMPL];

/// Abstract data type (struct, enum, union) `DepNode`s.
const LABELS_ADT: &[&[DepKind]] = &[BASE_HIR, BASE_STRUCT];

// FIXME: Struct/Enum/Unions Fields (there is currently no way to attach these)
//
// Fields are kind of separate from their containers, as they can change independently from
// them. We should at least check
//
//     type_of for these.

type Labels = UnordSet<String>;

/// Represents the requested configuration by rustc_clean
struct Assertion {
    clean: Labels,
    dirty: Labels,
    loaded_from_disk: Labels,
}

#[derive(Clone, Copy, PartialEq)]
enum NodeState {
    Green,
    Red,
    Uncolored,
}

impl NodeState {
    fn of(tcx: TyCtxt<'_>, dep_node: &DepNode) -> Self {
        if tcx.dep_graph.is_green(dep_node) {
            NodeState::Green
        } else if tcx.dep_graph.is_red(dep_node) {
            NodeState::Red
        } else {
            NodeState::Uncolored
        }
    }
}

pub(crate) fn check_clean_annotations(tcx: TyCtxt<'_>) {
    if !tcx.sess.opts.unstable_opts.query_dep_graph {
        return;
    }

    // can't add `#[rustc_clean]` etc without opting into this feature
    if !tcx.features().rustc_attrs() {
        return;
    }

    let state_assertions = find_attr!(
        tcx.hir_attrs(CRATE_HIR_ID),
        RustcIncrementalStateAssertion(assertions) => assertions.as_slice()
    )
    .unwrap_or_default();

    let Some(incr_comp_session) = tcx.incr_comp_session else {
        report_assertions_without_session(tcx, state_assertions);
        return;
    };

    check_metadata_state(tcx, incr_comp_session, state_assertions);

    tcx.dep_graph.with_ignore(|| {
        let mut clean_visitor = CleanVisitor { tcx, checked_attrs: Default::default() };

        let crate_items = tcx.hir_crate_items(());

        for id in crate_items.free_items() {
            clean_visitor.check_item(id.owner_id.def_id);
        }

        for id in crate_items.trait_items() {
            clean_visitor.check_item(id.owner_id.def_id);
        }

        for id in crate_items.impl_items() {
            clean_visitor.check_item(id.owner_id.def_id);
        }

        for id in crate_items.foreign_items() {
            clean_visitor.check_item(id.owner_id.def_id);
        }

        let mut all_attrs = FindAllAttrs { tcx, found_attrs: vec![] };
        tcx.hir_walk_attributes(&mut all_attrs);

        // Note that we cannot use the existing "unused attribute"-infrastructure
        // here, since that is running before codegen. This is also the reason why
        // all codegen-specific attributes are `AssumedUsed` in rustc_ast::feature_gate.
        all_attrs.report_unchecked_attrs(clean_visitor.checked_attrs);
    })
}

fn report_assertions_without_session(
    tcx: TyCtxt<'_>,
    state_assertions: &[(Span, IncrementalStateAssertion)],
) {
    for &(span, IncrementalStateAssertion { cfg, state: _ }) in state_assertions {
        if tcx.sess.config.contains(&(cfg, None)) {
            tcx.dcx().emit_err(diagnostics::RequiresIncremental { span });
        }
    }

    let mut all_attrs = FindAllAttrs { tcx, found_attrs: vec![] };
    tcx.hir_walk_attributes(&mut all_attrs);
    for attr in all_attrs.found_attrs {
        tcx.dcx().emit_err(diagnostics::RequiresIncremental { span: attr.span });
    }
}

fn check_metadata_state(
    tcx: TyCtxt<'_>,
    incr_comp_session: &IncrCompSession,
    state_assertions: &[(Span, IncrementalStateAssertion)],
) {
    if state_assertions.is_empty() {
        return;
    }

    let metadata_hash = tcx.untracked().local_crate_hash.get();
    if metadata_hash.is_some() {
        tcx.ensure_ok().crate_hash(LOCAL_CRATE);
    }

    for &(span, IncrementalStateAssertion { cfg, state }) in state_assertions {
        if !tcx.sess.config.contains(&(cfg, None)) {
            continue;
        }

        if metadata_hash.is_none() {
            tcx.dcx().emit_err(diagnostics::MetadataNotEncoded { span });
            continue;
        }
        let required = match (&incr_comp_session.old_session, state) {
            (OldSession::Discarded, MetadataStateExpectation::Discarded) => continue,
            (
                OldSession::Discarded,
                MetadataStateExpectation::Reused | MetadataStateExpectation::Changed,
            ) => {
                tcx.dcx().emit_err(diagnostics::PreviousSessionDiscarded { span });
                continue;
            }
            (OldSession::NotFound, _) => {
                tcx.dcx().emit_err(diagnostics::NoPreviousSession { span });
                continue;
            }
            (OldSession::Found(_), MetadataStateExpectation::Discarded) => {
                tcx.dcx().emit_err(diagnostics::PreviousSessionLoaded { span });
                continue;
            }
            (OldSession::Found(_), MetadataStateExpectation::Reused) => NodeState::Green,
            (OldSession::Found(_), MetadataStateExpectation::Changed) => NodeState::Red,
        };
        for (component, dep_node, red) in [
            (
                "metadata hash",
                DepNode::construct(tcx, DepKind::crate_hash, &LOCAL_CRATE),
                "changed",
            ),
            ("metadata", tcx.metadata_dep_node(), "rebuilt"),
        ] {
            let actual = NodeState::of(tcx, &dep_node);
            if actual == required {
                continue;
            }
            let describe = |node_state| match node_state {
                NodeState::Green => "reused",
                NodeState::Red => red,
                NodeState::Uncolored => "unavailable",
            };
            tcx.dcx().emit_err(diagnostics::UnexpectedIncrementalState {
                span,
                component,
                expected: describe(required),
                actual: describe(actual),
            });
        }
    }
}

struct CleanVisitor<'tcx> {
    tcx: TyCtxt<'tcx>,
    checked_attrs: FxHashSet<Span>,
}

impl<'tcx> CleanVisitor<'tcx> {
    /// Convert the attribute to an [`Assertion`] if the relevant cfg is active
    fn assertion_maybe(
        &mut self,
        item_id: LocalDefId,
        attr: &RustcCleanAttribute,
    ) -> Option<Assertion> {
        self.tcx.sess.config.contains(&(attr.cfg, None)).then(|| self.assertion_auto(item_id, attr))
    }

    /// Gets the "auto" assertion on pre-validated attr, along with the `except` labels.
    fn assertion_auto(&mut self, item_id: LocalDefId, attr: &RustcCleanAttribute) -> Assertion {
        let (name, mut auto) = self.auto_labels(item_id, attr.span);
        let except = self.except(attr);
        let loaded_from_disk = self.loaded_from_disk(attr);
        for e in except.items().into_sorted_stable_ord() {
            if !auto.remove(e) {
                self.tcx.dcx().emit_fatal(diagnostics::AssertionAuto { span: attr.span, name, e });
            }
        }
        Assertion { clean: auto, dirty: except, loaded_from_disk }
    }

    /// `loaded_from_disk=` attribute value
    fn loaded_from_disk(&self, attr: &RustcCleanAttribute) -> Labels {
        attr.loaded_from_disk
            .as_ref()
            .map(|queries| self.resolve_labels(&queries.entries, queries.span))
            .unwrap_or_default()
    }

    /// `except=` attribute value
    fn except(&self, attr: &RustcCleanAttribute) -> Labels {
        attr.except
            .as_ref()
            .map(|queries| self.resolve_labels(&queries.entries, queries.span))
            .unwrap_or_default()
    }

    /// Return all DepNode labels that should be asserted for this item.
    /// index=0 is the "name" used for error messages
    fn auto_labels(&mut self, item_id: LocalDefId, span: Span) -> (&'static str, Labels) {
        let node = self.tcx.hir_node_by_def_id(item_id);
        let (name, labels) = match node {
            HirNode::Item(item) => {
                match item.kind {
                    // note: these are in the same order as hir::Item_;
                    // FIXME(michaelwoerister): do commented out ones

                    // // An `extern crate` item, with optional original crate name,
                    // HirItem::ExternCrate(..),  // intentionally no assertions

                    // // `use foo::bar::*;` or `use foo::bar::baz as quux;`
                    // HirItem::Use(..),  // intentionally no assertions

                    // A `static` item
                    HirItem::Static(..) => ("ItemStatic", LABELS_CONST),

                    // A `const` item
                    HirItem::Const(..) => ("ItemConst", LABELS_CONST),

                    // A function declaration
                    HirItem::Fn { .. } => ("ItemFn", LABELS_FN),

                    // // A module
                    HirItem::Mod(..) => ("ItemMod", LABELS_HIR_ONLY),

                    // // An external module
                    HirItem::ForeignMod { .. } => ("ItemForeignMod", LABELS_HIR_ONLY),

                    // Module-level inline assembly (from global_asm!)
                    HirItem::GlobalAsm { .. } => ("ItemGlobalAsm", LABELS_HIR_ONLY),

                    // A type alias, e.g., `type Foo = Bar<u8>`
                    HirItem::TyAlias(..) => ("ItemTy", LABELS_HIR_ONLY),

                    // An enum definition, e.g., `enum Foo<A, B> {C<A>, D<B>}`
                    HirItem::Enum(..) => ("ItemEnum", LABELS_ADT),

                    // A struct definition, e.g., `struct Foo<A> {x: A}`
                    HirItem::Struct(..) => ("ItemStruct", LABELS_ADT),

                    // A union definition, e.g., `union Foo<A, B> {x: A, y: B}`
                    HirItem::Union(..) => ("ItemUnion", LABELS_ADT),

                    // Represents a Trait Declaration
                    HirItem::Trait { .. } => ("ItemTrait", LABELS_TRAIT),

                    // An implementation, eg `impl<A> Trait for Foo { .. }`
                    HirItem::Impl { .. } => ("ItemKind::Impl", LABELS_IMPL),

                    _ => self.tcx.dcx().emit_fatal(diagnostics::UndefinedCleanDirtyItem {
                        span,
                        kind: format!("{:?}", item.kind),
                    }),
                }
            }
            HirNode::TraitItem(item) => match item.kind {
                TraitItemKind::Fn(..) => ("Node::TraitItem", LABELS_FN_IN_TRAIT),
                TraitItemKind::Const(..) => ("NodeTraitConst", LABELS_CONST_IN_TRAIT),
                TraitItemKind::Type(..) => ("NodeTraitType", LABELS_CONST_IN_TRAIT),
            },
            HirNode::ImplItem(item) => match item.kind {
                ImplItemKind::Fn(..) => ("Node::ImplItem", LABELS_FN_IN_IMPL),
                ImplItemKind::Const(..) => ("NodeImplConst", LABELS_CONST_IN_IMPL),
                ImplItemKind::Type(..) => ("NodeImplType", LABELS_CONST_IN_IMPL),
            },
            _ => self
                .tcx
                .dcx()
                .emit_fatal(diagnostics::UndefinedCleanDirty { span, kind: format!("{node:?}") }),
        };
        let labels =
            Labels::from_iter(labels.iter().flat_map(|s| s.iter().map(|l| format!("{l:?}"))));
        (name, labels)
    }

    fn resolve_labels(&self, values: &[Symbol], span: Span) -> Labels {
        let mut out = Labels::default();
        for label in values {
            let label_str = label.as_str();
            if DepNode::has_label_string(label_str) {
                if out.contains(label_str) {
                    self.tcx
                        .dcx()
                        .emit_fatal(diagnostics::RepeatedDepNodeLabel { span, label: label_str });
                }
                out.insert(label_str.to_string());
            } else {
                self.tcx
                    .dcx()
                    .emit_fatal(diagnostics::UnrecognizedDepNodeLabel { span, label: label_str });
            }
        }
        out
    }

    fn dep_node_str(&self, dep_node: &DepNode) -> String {
        if let Some(def_id) = dep_node.extract_def_id(self.tcx) {
            format!("{:?}({})", dep_node.kind, self.tcx.def_path_str(def_id))
        } else {
            format!("{:?}({:?})", dep_node.kind, dep_node.key_fingerprint)
        }
    }

    fn assert_dirty(&self, item_span: Span, dep_node: DepNode) {
        debug!("assert_dirty({:?})", dep_node);

        if self.tcx.dep_graph.is_green(&dep_node) {
            let dep_node_str = self.dep_node_str(&dep_node);
            self.tcx
                .dcx()
                .emit_err(diagnostics::NotDirty { span: item_span, dep_node_str: &dep_node_str });
        }
    }

    fn assert_clean(&self, item_span: Span, dep_node: DepNode) {
        debug!("assert_clean({:?})", dep_node);

        if self.tcx.dep_graph.is_red(&dep_node) {
            let dep_node_str = self.dep_node_str(&dep_node);
            self.tcx
                .dcx()
                .emit_err(diagnostics::NotClean { span: item_span, dep_node_str: &dep_node_str });
        }
    }

    fn check_item(&mut self, item_id: LocalDefId) {
        let item_span = self.tcx.def_span(item_id.to_def_id());
        let def_path_hash = self.tcx.def_path_hash(item_id.to_def_id());

        let Some(clean_attrs) = find_attr!(self.tcx, item_id, RustcClean(attr) => attr) else {
            return;
        };

        for attr in clean_attrs {
            let Some(assertion) = self.assertion_maybe(item_id, attr) else {
                continue;
            };
            self.checked_attrs.insert(attr.span);
            for label in assertion.clean.items().into_sorted_stable_ord() {
                let dep_node = DepNode::from_label_string(self.tcx, label, def_path_hash).unwrap();
                self.assert_clean(item_span, dep_node);
            }
            for label in assertion.dirty.items().into_sorted_stable_ord() {
                let dep_node = DepNode::from_label_string(self.tcx, label, def_path_hash).unwrap();
                self.assert_dirty(item_span, dep_node);
            }
            for label in assertion.loaded_from_disk.items().into_sorted_stable_ord() {
                match DepNode::from_label_string(self.tcx, label, def_path_hash) {
                    Ok(dep_node) => {
                        if !self.tcx.dep_graph.debug_was_loaded_from_disk(dep_node) {
                            let dep_node_str = self.dep_node_str(&dep_node);
                            self.tcx.dcx().emit_err(diagnostics::NotLoaded {
                                span: item_span,
                                dep_node_str: &dep_node_str,
                            });
                        }
                    }
                    // Opaque/unit hash, we only know the dep kind
                    Err(()) => {
                        let dep_kind = dep_kind_from_label(label);
                        if !self.tcx.dep_graph.debug_dep_kind_was_loaded_from_disk(dep_kind) {
                            self.tcx.dcx().emit_err(diagnostics::NotLoaded {
                                span: item_span,
                                dep_node_str: &label,
                            });
                        }
                    }
                }
            }
        }
    }
}

/// A visitor that collects all `#[rustc_clean]` attributes from
/// the HIR. It is used to verify that we really ran checks for all annotated
/// nodes.
struct FindAllAttrs<'tcx> {
    tcx: TyCtxt<'tcx>,
    found_attrs: Vec<&'tcx RustcCleanAttribute>,
}

impl<'tcx> FindAllAttrs<'tcx> {
    fn is_active_attr(&self, attr: &RustcCleanAttribute) -> bool {
        self.tcx.sess.config.contains(&(attr.cfg, None))
    }

    fn report_unchecked_attrs(&self, mut checked_attrs: FxHashSet<Span>) {
        for attr in &self.found_attrs {
            if !checked_attrs.contains(&attr.span) {
                self.tcx.dcx().emit_err(diagnostics::UncheckedClean { span: attr.span });
                checked_attrs.insert(attr.span);
            }
        }
    }
}

impl<'tcx> intravisit::Visitor<'tcx> for FindAllAttrs<'tcx> {
    type NestedFilter = nested_filter::All;

    fn maybe_tcx(&mut self) -> Self::MaybeTyCtxt {
        self.tcx
    }

    fn visit_attribute(&mut self, attr: &'tcx Attribute) {
        if let Attribute::Parsed(AttributeKind::RustcClean(attrs)) = attr {
            for attr in attrs {
                if self.is_active_attr(attr) {
                    self.found_attrs.push(attr);
                }
            }
        }
    }
}
