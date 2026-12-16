// This implements the dead-code warning pass.
// All reachable symbols are live, code called from live code is live, code with certain lint
// expectations such as `#[expect(unused)]` and `#[expect(dead_code)]` is live, and everything else
// is dead.

use std::mem;
use std::ops::ControlFlow;
use std::sync::atomic::Ordering;

use hir::def_id::LocalDefIdSet;
use rustc_abi::FieldIdx;
use rustc_attr_ir::find_attr;
use rustc_data_structures::fx::{FxHashMap, FxHashSet, FxIndexSet};
use rustc_errors::{ErrorGuaranteed, MultiSpan};
use rustc_hir::def::{CtorOf, DefKind, Res};
use rustc_hir::def_id::{DefId, DefIdSet, LocalDefId, LocalDefIdMap, LocalModId};
use rustc_hir::intravisit::{self, Visitor};
use rustc_hir::{self as hir, ForeignItemId, ItemId, Node, PatKind, QPath};
use rustc_index::IndexVec;
use rustc_lint_defs::builtin::{DEAD_CODE, DEAD_CODE_PUB_IN_BINARY};
use rustc_lint_defs::{self as lint, Lint, StableLintExpectationId};
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_middle::middle::dead_code::{DeadCodeLivenessSnapshot, DeadCodeLivenessSummary};
use rustc_middle::middle::item_refs::DeadCodeRef;
use rustc_middle::middle::privacy::Level;
use rustc_middle::query::Providers;
use rustc_middle::ty::{self, AssocTag, TyCtxt};
use rustc_span::{ExpnKind, MacroKind, Symbol, bug, kw, span_bug};
use rustc_structures::CrateType;

use crate::diagnostics::{
    ChangeFields, DeadCodePubInBinaryNote, MultipleDeadCodes, ParentInfo, UselessAssignment,
};

/// Any local definition that may call something in its body block should be explored. For example,
/// if it's a live function, then we should explore its block to check for codes that may need to
/// be marked as live.
fn should_explore(tcx: TyCtxt<'_>, def_id: LocalDefId) -> bool {
    match tcx.def_kind(def_id) {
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
        | DefKind::Static { .. }
        | DefKind::AssocFn
        | DefKind::AssocConst
        | DefKind::Macro(_)
        | DefKind::GlobalAsm
        | DefKind::Impl { .. }
        | DefKind::OpaqueTy
        | DefKind::AnonConst
        | DefKind::ExternCrate
        | DefKind::Use
        | DefKind::Ctor(..)
        | DefKind::ForeignMod => true,

        DefKind::TyParam
        | DefKind::ConstParam
        | DefKind::Field
        | DefKind::LifetimeParam
        | DefKind::Closure
        | DefKind::SyntheticCoroutineBody
        | DefKind::TestBinderConstraints => false,
    }
}

/// Determine if a work from the worklist is coming from a `#[allow]`
/// or a `#[expect]` of `dead_code`
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, PartialOrd, Ord)]
enum ComesFromAllowExpect {
    Yes = 1,
    No = 2,
}

/// Carries both the propagated `allow/expect` context and the current item's
/// own `allow/expect` status.
///
/// For example:
///
/// ```rust
/// #[expect(dead_code)]
/// fn root() { middle() }
///
/// fn middle() { leaf() }
///
/// #[expect(dead_code)]
/// fn leaf() {}
/// ```
///
/// The seed for `root` starts as `propagated = Yes, own = Yes`.
///
/// When `root` reaches `middle`, the propagated context stays `Yes`, but
/// `middle` itself does not have `#[allow(dead_code)]` or `#[expect(dead_code)]`,
/// so its work item becomes `propagated = Yes, own = No`.
///
/// When `middle` reaches `leaf`, that same propagated `Yes` context is preserved,
/// and since `leaf` itself has `#[expect(dead_code)]`, its work item becomes
/// `propagated = Yes, own = Yes`.
///
/// In general, `propagated` controls whether descendants are still explored
/// under an `allow/expect` context, while `own` controls whether the current
/// item itself should be excluded from `live_symbols`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
struct WorkItem {
    id: LocalDefId,
    propagated: ComesFromAllowExpect,
    own: ComesFromAllowExpect,
    propagated_trivial_usage_site: Option<LocalDefId>,
}

enum ImplItemCheckResult {
    Live(ComesFromAllowExpect),
    Dead { require: LocalDefId },
}

#[derive(Default, Clone)]
struct LiveSymbols {
    live: LocalDefIdSet,
    sites_by_defid: LocalDefIdMap<FxHashSet<LocalDefId>>,
}

impl LiveSymbols {
    fn insert(&mut self, def_id: LocalDefId, trivial_usage_site: Option<LocalDefId>) {
        match trivial_usage_site {
            Some(site) => {
                // Only remember the trivial usage of the field
                // if it it is dead or has only used trivially before
                if !self.live.contains(&def_id) {
                    self.sites_by_defid.entry(def_id).or_default().insert(site);
                }
            }
            None => {
                self.live.insert(def_id);
                self.sites_by_defid.remove(&def_id);
            }
        }
    }

    fn make_snapshot(self, tcx: TyCtxt<'_>) -> DeadCodeLivenessSnapshot {
        let sites_by_defid = self
            .sites_by_defid
            .items()
            .map(|(def_id, site_ids)| {
                #[expect(rustc::potential_query_instability)]
                let mut site_ids = site_ids.iter().copied().collect::<Vec<_>>();
                site_ids.sort_unstable_by_key(|id| tcx.def_path_hash(id.to_def_id()));
                (*def_id, site_ids)
            })
            .collect();
        DeadCodeLivenessSnapshot { live: self.live, sites_by_defid }
    }
}

struct MarkSymbolVisitor<'tcx> {
    worklist: Vec<WorkItem>,
    tcx: TyCtxt<'tcx>,
    maybe_typeck_results: Option<&'tcx ty::TypeckResults<'tcx>>,
    scanned: IndexVec<LocalDefId, Option<ComesFromAllowExpect>>,
    scanned_by_trivial_site: FxHashMap<(LocalDefId, LocalDefId), Option<ComesFromAllowExpect>>,
    live_symbols: LiveSymbols,
    repr_unconditionally_treats_fields_as_live: bool,
    repr_has_repr_simd_or_scalable: bool,
    trivial_usage_sites: Vec<LocalDefId>,
    in_pat: bool,
    ignore_variant_stack: Vec<DefId>,
    propagated_comes_from_allow_expect: ComesFromAllowExpect,
    unsolved_items: Vec<LocalDefId>,
    /// For `dead_code_refs`: only record what is done.
    recorded: Option<FxIndexSet<DeadCodeRef>>,
    /// For verification: do not use `dead_code_refs`.
    classic: bool,
}

impl<'tcx> MarkSymbolVisitor<'tcx> {
    fn new(
        tcx: TyCtxt<'tcx>,
        worklist: Vec<WorkItem>,
        unsolved_items: Vec<LocalDefId>,
        scanned: IndexVec<LocalDefId, Option<ComesFromAllowExpect>>,
    ) -> Self {
        MarkSymbolVisitor {
            worklist,
            tcx,
            maybe_typeck_results: None,
            scanned,
            scanned_by_trivial_site: FxHashMap::default(),
            live_symbols: Default::default(),
            repr_unconditionally_treats_fields_as_live: false,
            repr_has_repr_simd_or_scalable: false,
            trivial_usage_sites: vec![],
            in_pat: false,
            ignore_variant_stack: vec![],
            propagated_comes_from_allow_expect: ComesFromAllowExpect::No,
            unsolved_items,
            recorded: None,
            classic: false,
        }
    }

    /// Does what `visit_node` does.
    fn replay_node(&mut self, id: LocalDefId) -> ControlFlow<ErrorGuaranteed> {
        // These have no HIR that `visit_node` would look at.
        if matches!(
            self.tcx.def_kind(id),
            DefKind::Field
                | DefKind::Variant
                | DefKind::Ctor(..)
                | DefKind::Closure
                | DefKind::SyntheticCoroutineBody
                | DefKind::AnonConst
                | DefKind::TyParam
                | DefKind::ConstParam
                | DefKind::LifetimeParam
        ) {
            return ControlFlow::Continue(());
        }
        let depth = self.trivial_usage_sites.len();
        for &r in self.tcx.dead_code_refs(id) {
            match r {
                DeadCodeRef::TrivialFieldReads => {
                    self.trivial_usage_sites.push(id);
                }
                DeadCodeRef::Visit(def_id) => self.check_def_id(def_id.to_def_id()),
                DeadCodeRef::Use(def_id) => self.insert_def_id(def_id.to_def_id()),
                DeadCodeRef::MarkLive(def_id) => self.mark_live_symbol(def_id),
                DeadCodeRef::Error => {
                    let span = self.tcx.def_span(id);
                    return ControlFlow::Break(
                        self.tcx.dcx().span_delayed_bug(span, "item has type errors"),
                    );
                }
            }
        }
        self.trivial_usage_sites.truncate(depth);
        ControlFlow::Continue(())
    }

    /// Gets the type-checking results for the current body.
    /// As this will ICE if called outside bodies, only call when working with
    /// `Expr` or `Pat` nodes (they are guaranteed to be found only in bodies).
    #[track_caller]
    fn typeck_results(&self) -> &'tcx ty::TypeckResults<'tcx> {
        self.maybe_typeck_results
            .expect("`MarkSymbolVisitor::typeck_results` called outside of body")
    }

    /// Returns whether `def_id` itself should be treated as coming from
    /// `#[allow(dead_code)]` or `#[expect(dead_code)]` in the current
    /// propagated work-item context.
    fn own_comes_from_allow_expect(&self, def_id: LocalDefId) -> ComesFromAllowExpect {
        if self.propagated_comes_from_allow_expect == ComesFromAllowExpect::Yes
            && let Some(ComesFromAllowExpect::Yes) =
                has_allow_dead_code_or_lang_attr(self.tcx, def_id)
        {
            ComesFromAllowExpect::Yes
        } else {
            ComesFromAllowExpect::No
        }
    }

    fn check_def_id(&mut self, def_id: DefId) {
        if let Some(def_id) = def_id.as_local() {
            if let Some(recorded) = &mut self.recorded {
                recorded.insert(DeadCodeRef::Visit(def_id));
                return;
            }
            let own_comes_from_allow_expect = self.own_comes_from_allow_expect(def_id);

            if should_explore(self.tcx, def_id) {
                self.worklist.push(WorkItem {
                    id: def_id,
                    propagated: self.propagated_comes_from_allow_expect,
                    own: own_comes_from_allow_expect,
                    propagated_trivial_usage_site: self.trivial_usage_sites.last().copied(),
                });
            }

            if own_comes_from_allow_expect == ComesFromAllowExpect::No {
                self.mark_live_symbol(def_id);
            }
        }
    }

    fn insert_def_id(&mut self, def_id: DefId) {
        if let Some(def_id) = def_id.as_local() {
            debug_assert!(!should_explore(self.tcx, def_id));
            if let Some(recorded) = &mut self.recorded {
                recorded.insert(DeadCodeRef::Use(def_id));
                return;
            }

            if self.own_comes_from_allow_expect(def_id) == ComesFromAllowExpect::No {
                self.mark_live_symbol(def_id);
            }
        }
    }

    fn handle_res(&mut self, res: Res) {
        match res {
            Res::PrimTy(..) | Res::SelfCtor(..) | Res::Local(..) => {}
            Res::Def(DefKind::Ctor(CtorOf::Variant, ..), ctor_def_id) => {
                // Using a variant in patterns should not make the variant live,
                // since we can just remove the match arm that matches the pattern
                if self.in_pat {
                    return;
                }
                let variant_id = self.tcx.parent(ctor_def_id);
                let enum_id = self.tcx.parent(variant_id);
                self.check_def_id(enum_id);
                if !self.ignore_variant_stack.contains(&ctor_def_id) {
                    self.check_def_id(variant_id);
                }
            }
            Res::Def(DefKind::Variant, variant_id) => {
                // Using a variant in patterns should not make the variant live,
                // since we can just remove the match arm that matches the pattern
                if self.in_pat {
                    return;
                }
                let enum_id = self.tcx.parent(variant_id);
                self.check_def_id(enum_id);
                if !self.ignore_variant_stack.contains(&variant_id) {
                    self.check_def_id(variant_id);
                }
            }
            Res::Def(_, def_id) => self.check_def_id(def_id),
            Res::SelfTyParam { trait_: t } => self.check_def_id(t),
            Res::SelfTyAlias { alias_to: i, .. } => self.check_def_id(i),
            Res::ToolMod | Res::NonMacroAttr(..) | Res::OpenMod(..) | Res::Err => {}
        }
    }

    fn lookup_and_handle_method(&mut self, id: hir::HirId) {
        if let Some(def_id) = self.typeck_results().type_dependent_def_id(id) {
            self.check_def_id(def_id);
        } else {
            assert!(
                self.typeck_results().tainted_by_errors.is_some(),
                "no type-dependent def for method"
            );
        }
    }

    fn handle_field_access(&mut self, lhs: &hir::Expr<'_>, hir_id: hir::HirId) {
        match self.typeck_results().expr_ty_adjusted(lhs).kind() {
            ty::Adt(def, _) | ty::View(def, _, _) => {
                let index = self.typeck_results().field_index(hir_id);
                self.insert_def_id(def.non_enum_variant().fields[index].did);
            }
            ty::Tuple(..) => {}
            ty::Error(_) => {}
            kind => span_bug!(lhs.span, "named field access on non-ADT: {kind:?}"),
        }
    }

    fn handle_assign(&mut self, expr: &'tcx hir::Expr<'tcx>) {
        if self
            .typeck_results()
            .expr_adjustments(expr)
            .iter()
            .any(|adj| matches!(adj.kind, ty::adjustment::Adjust::Deref(_)))
        {
            let _ = self.visit_expr(expr);
        } else if let hir::ExprKind::Field(base, ..) = expr.kind {
            // Ignore write to field
            self.handle_assign(base);
        } else {
            let _ = self.visit_expr(expr);
        }
    }

    fn check_for_self_assign(&mut self, assign: &'tcx hir::Expr<'tcx>) {
        fn check_for_self_assign_helper<'tcx>(
            typeck_results: &'tcx ty::TypeckResults<'tcx>,
            lhs: &'tcx hir::Expr<'tcx>,
            rhs: &'tcx hir::Expr<'tcx>,
        ) -> bool {
            match (&lhs.kind, &rhs.kind) {
                (hir::ExprKind::Path(qpath_l), hir::ExprKind::Path(qpath_r)) => {
                    if let (Res::Local(id_l), Res::Local(id_r)) = (
                        typeck_results.qpath_res(qpath_l, lhs.hir_id),
                        typeck_results.qpath_res(qpath_r, rhs.hir_id),
                    ) {
                        if id_l == id_r {
                            return true;
                        }
                    }
                    return false;
                }
                (hir::ExprKind::Field(lhs_l, ident_l), hir::ExprKind::Field(lhs_r, ident_r)) => {
                    if ident_l == ident_r {
                        return check_for_self_assign_helper(typeck_results, lhs_l, lhs_r);
                    }
                    return false;
                }
                _ => {
                    return false;
                }
            }
        }

        if let hir::ExprKind::Assign(lhs, rhs, _) = assign.kind
            && check_for_self_assign_helper(self.typeck_results(), lhs, rhs)
            && !assign.span.from_expansion()
        {
            let is_field_assign = matches!(lhs.kind, hir::ExprKind::Field(..));
            self.tcx.emit_node_span_lint(
                DEAD_CODE,
                assign.hir_id,
                assign.span,
                UselessAssignment { is_field_assign, ty: self.typeck_results().expr_ty(lhs) },
            )
        }
    }

    fn handle_field_pattern_match(
        &mut self,
        lhs: &hir::Pat<'_>,
        res: Res,
        pats: &[hir::PatField<'_>],
    ) {
        let variant = match self.typeck_results().node_type(lhs.hir_id).kind() {
            ty::Adt(adt, _) => {
                // Marks the ADT live if its variant appears as the pattern,
                // considering cases when we have `let T(x) = foo()` and `fn foo<T>() -> T;`,
                // we will lose the liveness info of `T` cause we cannot mark it live when visiting `foo`.
                // Related issue: https://github.com/rust-lang/rust/issues/120770
                self.check_def_id(adt.did());
                adt.variant_of_res(res)
            }
            _ => span_bug!(lhs.span, "non-ADT in struct pattern"),
        };
        for pat in pats {
            if let PatKind::Wild = pat.pat.kind {
                continue;
            }
            let index = self.typeck_results().field_index(pat.hir_id);
            self.insert_def_id(variant.fields[index].did);
        }
    }

    fn handle_tuple_field_pattern_match(
        &mut self,
        lhs: &hir::Pat<'_>,
        res: Res,
        pats: &[hir::Pat<'_>],
        dotdot: hir::DotDotPos,
    ) {
        let variant = match self.typeck_results().node_type(lhs.hir_id).kind() {
            ty::Adt(adt, _) => {
                // Marks the ADT live if its variant appears as the pattern
                self.check_def_id(adt.did());
                adt.variant_of_res(res)
            }
            _ => {
                self.tcx.dcx().span_delayed_bug(lhs.span, "non-ADT in tuple struct pattern");
                return;
            }
        };
        let dotdot = dotdot.as_opt_usize().unwrap_or(pats.len());
        let first_n = pats.iter().enumerate().take(dotdot);
        let missing = variant.fields.len() - pats.len();
        let last_n = pats.iter().enumerate().skip(dotdot).map(|(idx, pat)| (idx + missing, pat));
        for (idx, pat) in first_n.chain(last_n) {
            if let PatKind::Wild = pat.kind {
                continue;
            }
            self.insert_def_id(variant.fields[FieldIdx::from_usize(idx)].did);
        }
    }

    fn handle_offset_of(&mut self, expr: &'tcx hir::Expr<'tcx>) {
        let indices = self
            .typeck_results()
            .offset_of_data()
            .get(expr.hir_id)
            .expect("no offset_of_data for offset_of");

        for &(current_ty, variant, field) in indices {
            match current_ty.kind() {
                ty::Adt(def, _) => {
                    let field = &def.variant(variant).fields[field];
                    self.insert_def_id(field.did);
                }
                // we don't need to mark tuple fields as live,
                // but we may need to mark subfields
                ty::Tuple(_) => {}
                _ => span_bug!(expr.span, "named field access on non-ADT"),
            }
        }
    }

    fn handle_raw_handle(&mut self, expr: &'tcx hir::Expr<'tcx>, pe: &'tcx hir::PlaceExpr<'tcx>) {
        let typeck_results = self.typeck_results();
        if let QPath::TypeRelative(..) = pe.path {
            let res = typeck_results.qpath_res(&pe.path, expr.hir_id);
            self.handle_res(res);
        }
        let data = typeck_results
            .raw_handle_data()
            .get(expr.hir_id)
            .expect("no raw_handle_data for raw_handle");
        for &ty::RawHandleField { adjusted_base_ty, field_idx, .. } in &data.fields {
            match adjusted_base_ty.kind() {
                ty::Adt(def, _) => {
                    self.insert_def_id(def.non_enum_variant().fields[field_idx].did);
                }
                ty::Tuple(..) | ty::Error(_) => {}
                kind => span_bug!(expr.span, "named field access on non-ADT: {kind:?}"),
            }
        }
    }

    fn mark_live_symbols(&mut self) -> <MarkSymbolVisitor<'tcx> as Visitor<'tcx>>::Result {
        while let Some(work) = self.worklist.pop() {
            let WorkItem { mut id, propagated, own, propagated_trivial_usage_site } = work;
            self.propagated_comes_from_allow_expect = propagated;
            self.trivial_usage_sites.clear();
            self.trivial_usage_sites.extend(propagated_trivial_usage_site.into_iter());

            // in the case of tuple struct constructors we want to check the item,
            // not the generated tuple struct constructor function
            if let DefKind::Ctor(..) = self.tcx.def_kind(id) {
                id = self.tcx.local_parent(id);
            }

            // When using `#[allow]` or `#[expect]` of `dead_code`, we do a QOL improvement
            // by declaring fn calls, statics, ... within said items as live, as well as
            // the item itself, although technically this is not the case.
            //
            // This means that the lint for said items will never be fired.
            //
            // This doesn't make any difference for the item declared with `#[allow]`, as
            // the lint firing will be a nop, as it will be silenced by the `#[allow]` of
            // the item.
            //
            // However, for `#[expect]`, the presence or absence of the lint is relevant,
            // so we don't add it to the list of live symbols when it comes from a
            // `#[expect]`. This means that we will correctly report an item as live or not
            // for the `#[expect]` case.
            //
            // Note that an item can and will be duplicated on the worklist with different
            // `ComesFromAllowExpect`, particularly if it was added from the
            // `effective_visibilities` query or from the `#[allow]`/`#[expect]` checks,
            // this "duplication" is essential as otherwise a function with `#[expect]`
            // called from a `pub fn` may be falsely reported as not live, falsely
            // triggering the `unfulfilled_lint_expectations` lint.
            match own {
                ComesFromAllowExpect::Yes => {}
                ComesFromAllowExpect::No => {
                    self.mark_live_symbol(id);
                }
            }

            if self.check_and_mark_scanned(id, propagated, self.trivial_usage_sites.last().copied())
            {
                continue;
            }

            // Avoid accessing the HIR for the synthesized associated type generated for RPITITs.
            if self.tcx.is_impl_trait_in_trait(id.to_def_id()) {
                self.mark_live_symbol(id);
                continue;
            }

            if self.tcx.item_checks_enabled() && !self.classic {
                self.replay_node(id)?;
            } else {
                self.visit_node(id)?;
            }
        }

        ControlFlow::Continue(())
    }

    /// Given an item and the current allow/expect state and
    /// trivial usage site, check whether we have already
    /// scanned this item.
    fn check_and_mark_scanned(
        &mut self,
        id: LocalDefId,
        propagated: ComesFromAllowExpect,
        trivial_usage_site: Option<LocalDefId>,
    ) -> bool {
        // If the item was previously scanned from a live seed,
        // we don't need to scan it again. Note that we do this check here
        // explicitly for performance, since this is a common case.
        if self.scanned[id] == Some(ComesFromAllowExpect::No) {
            return true;
        }

        let recorded = match trivial_usage_site {
            Some(site) => self.scanned_by_trivial_site.entry((site, id)).or_default(),
            None => &mut self.scanned[id],
        };

        // This is written as `map_or` to circumvent
        // https://github.com/rust-lang/rust/issues/49892 for perf
        if recorded.map_or(0, |previous| previous as u8) >= propagated as u8 {
            return true;
        }

        *recorded = Some(propagated);
        false
    }

    fn has_trivial_field_reads_attr(&self, id: LocalDefId, node: &Node<'_>) -> bool {
        // This needs to be kept compatible with the allowed
        // attribute positions in `RustcTrivialFieldReadsParser`
        if !matches!(
            node,
            Node::Item(hir::Item { kind: rustc_hir::ItemKind::Fn { .. }, .. })
                | Node::ImplItem(hir::ImplItem { kind: rustc_hir::ImplItemKind::Fn { .. }, .. })
        ) {
            return false;
        }
        find_attr!(self.tcx, id, RustcTrivialFieldReads(..))
    }

    fn visit_node(&mut self, id: LocalDefId) -> <MarkSymbolVisitor<'tcx> as Visitor<'tcx>>::Result {
        let node = self.tcx.hir_node(self.tcx.local_def_id_to_hir_id(id));
        let unconditionally_treated_fields_as_live =
            self.repr_unconditionally_treats_fields_as_live;
        let had_repr_simd_or_scalable = self.repr_has_repr_simd_or_scalable;
        let has_trivial_attr = if self.has_trivial_field_reads_attr(id, &node) {
            if let Some(recorded) = &mut self.recorded {
                recorded.insert(DeadCodeRef::TrivialFieldReads);
            }
            self.trivial_usage_sites.push(id);
            true
        } else {
            false
        };
        self.repr_unconditionally_treats_fields_as_live = false;
        self.repr_has_repr_simd_or_scalable = false;
        let walk_result = match node {
            Node::Item(item) => match item.kind {
                hir::ItemKind::Struct(..) | hir::ItemKind::Union(..) => {
                    let def = self.tcx.adt_def(item.owner_id);
                    self.repr_unconditionally_treats_fields_as_live =
                        def.repr().c() || def.repr().transparent();
                    self.repr_has_repr_simd_or_scalable =
                        def.repr().simd() || def.repr().scalable();

                    intravisit::walk_item(self, item)
                }
                hir::ItemKind::ForeignMod { .. } => ControlFlow::Continue(()),
                hir::ItemKind::Trait { items: trait_item_refs, .. } => {
                    // mark assoc ty live if the trait is live
                    for trait_item in trait_item_refs {
                        if self.tcx.def_kind(trait_item.owner_id) == DefKind::AssocTy {
                            self.check_def_id(trait_item.owner_id.to_def_id());
                        }
                    }
                    intravisit::walk_item(self, item)
                }
                _ => intravisit::walk_item(self, item),
            },
            Node::TraitItem(trait_item) => {
                // mark the trait live
                let trait_item_id = trait_item.owner_id.to_def_id();
                if let Some(trait_id) = self.tcx.trait_of_assoc(trait_item_id) {
                    self.check_def_id(trait_id);
                }
                intravisit::walk_trait_item(self, trait_item)
            }
            Node::ImplItem(impl_item) => {
                let item = self.tcx.local_parent(impl_item.owner_id.def_id);
                if let hir::ImplItemImplKind::Inherent { .. } = impl_item.impl_kind {
                    //// If it's a type whose items are live, then it's live, too.
                    //// This is done to handle the case where, for example, the static
                    //// method of a private type is used, but the type itself is never
                    //// called directly.
                    let self_ty = self.tcx.type_of(item).instantiate_identity().skip_norm_wip();
                    match self_ty.kind() {
                        ty::Adt(def, _) => self.check_def_id(def.did()),
                        ty::Foreign(did) => self.check_def_id(did),
                        ty::Dynamic(data, ..) => {
                            if let Some(def_id) = data.principal_def_id() {
                                self.check_def_id(def_id)
                            }
                        }
                        _ => {}
                    }
                }
                intravisit::walk_impl_item(self, impl_item)
            }
            Node::ForeignItem(foreign_item) => intravisit::walk_foreign_item(self, foreign_item),
            Node::OpaqueTy(opaq) => intravisit::walk_opaque_ty(self, opaq),
            _ => ControlFlow::Continue(()),
        };
        self.repr_has_repr_simd_or_scalable = had_repr_simd_or_scalable;
        self.repr_unconditionally_treats_fields_as_live = unconditionally_treated_fields_as_live;
        if has_trivial_attr {
            self.trivial_usage_sites.pop();
        }

        walk_result
    }

    fn mark_as_used_if_union(&mut self, adt: ty::AdtDef<'tcx>, fields: &[hir::ExprField<'_>]) {
        if adt.is_union() && adt.non_enum_variant().fields.len() > 1 && adt.did().is_local() {
            for field in fields {
                let index = self.typeck_results().field_index(field.hir_id);
                self.insert_def_id(adt.non_enum_variant().fields[index].did);
            }
        }
    }

    /// Returns whether `local_def_id` is potentially alive or not.
    /// `local_def_id` points to an impl or an impl item,
    /// both impl and impl item that may be passed to this function are of a trait,
    /// and added into the unsolved_items during `create_and_seed_worklist`
    fn check_impl_or_impl_item_live(
        &self,
        local_def_id: LocalDefId,
        defer_seeds_come_from_allow: bool,
    ) -> ImplItemCheckResult {
        let (impl_block_id, trait_def_id) = match self.tcx.def_kind(local_def_id) {
            // assoc impl items of traits are live if the corresponding trait items are live
            DefKind::AssocConst | DefKind::AssocTy | DefKind::AssocFn => {
                let trait_def_id =
                    self.tcx.trait_item_of(local_def_id).and_then(|def_id| def_id.as_local());
                (self.tcx.local_parent(local_def_id), trait_def_id)
            }
            // impl items are live if the corresponding traits are live
            DefKind::Impl { of_trait: true } => {
                (local_def_id, self.tcx.impl_trait_id(local_def_id).as_local())
            }
            _ => bug!(),
        };

        let mut trait_comes_from_allow = None;
        if let Some(trait_def_id) = trait_def_id {
            if defer_seeds_come_from_allow {
                if !self.live_symbols.live.contains(&trait_def_id) {
                    return ImplItemCheckResult::Dead { require: trait_def_id };
                }
            } else {
                trait_comes_from_allow = has_allow_dead_code_or_lang_attr(self.tcx, trait_def_id);

                if !self.live_symbols.live.contains(&trait_def_id) {
                    return match trait_comes_from_allow {
                        Some(comes_from_allow) => ImplItemCheckResult::Live(comes_from_allow),
                        None => ImplItemCheckResult::Dead { require: trait_def_id },
                    };
                }
            }
        }

        // The impl or impl item is used if the corresponding trait or trait item is used and the ty is used.
        if let ty::Adt(adt, _) =
            self.tcx.type_of(impl_block_id).instantiate_identity().skip_norm_wip().kind()
            && let Some(adt_def_id) = adt.did().as_local()
            && !self.live_symbols.live.contains(&adt_def_id)
        {
            if defer_seeds_come_from_allow {
                return ImplItemCheckResult::Dead { require: adt_def_id };
            }

            return match trait_comes_from_allow {
                Some(comes_from_allow) => ImplItemCheckResult::Live(comes_from_allow),
                None => ImplItemCheckResult::Dead { require: adt_def_id },
            };
        }

        ImplItemCheckResult::Live(ComesFromAllowExpect::No)
    }

    fn collect_live_items_from_unsolved_items(
        &mut self,
        defer_seeds_come_from_allow: bool,
        unsolved_items: Vec<LocalDefId>,
        unsolved_map: &mut FxHashMap<LocalDefId, Vec<LocalDefId>>,
    ) -> Vec<(LocalDefId, ComesFromAllowExpect)> {
        let mut items_to_check = vec![];

        for def_id in unsolved_items {
            match self.check_impl_or_impl_item_live(def_id, defer_seeds_come_from_allow) {
                ImplItemCheckResult::Live(comes_from_allow) => {
                    items_to_check.push((def_id, comes_from_allow));
                }
                ImplItemCheckResult::Dead { require } => {
                    unsolved_map.entry(require).or_default().push(def_id);
                }
            }
        }
        items_to_check
    }

    #[expect(
        rustc::potential_query_instability,
        reason = "The order of the unsolved items is not important, so we can just collect them into a vector."
    )]
    fn mark_live_symbols_and_trivial_usage_sites(
        &mut self,
        defer_seeds_come_from_allow: bool,
    ) -> Result<(), ErrorGuaranteed> {
        if let ControlFlow::Break(guar) = self.mark_live_symbols() {
            return Err(guar);
        }

        // We have marked the primary seeds as live. We now need to process unsolved items from traits
        // and trait impls: add them to the work list if the trait or the implemented type is live.
        let unsolved_items = std::mem::take(&mut self.unsolved_items);
        let mut unsolved_map = FxHashMap::default();
        let mut items_to_check = self.collect_live_items_from_unsolved_items(
            defer_seeds_come_from_allow,
            unsolved_items,
            &mut unsolved_map,
        );

        while !items_to_check.is_empty() {
            self.worklist.extend(items_to_check.into_iter().map(|(id, comes_from_allow)| {
                let own = if defer_seeds_come_from_allow {
                    ComesFromAllowExpect::No
                } else {
                    has_allow_dead_code_or_lang_attr(self.tcx, id)
                        .unwrap_or(ComesFromAllowExpect::No)
                };

                WorkItem {
                    id,
                    propagated: comes_from_allow,
                    own,
                    propagated_trivial_usage_site: None,
                }
            }));
            if let ControlFlow::Break(guar) = self.mark_live_symbols() {
                return Err(guar);
            }

            let unsolved_items = unsolved_map
                .extract_if(|require, _| self.live_symbols.live.contains(require))
                .flat_map(|(_, items)| items)
                .collect();

            items_to_check = self.collect_live_items_from_unsolved_items(
                defer_seeds_come_from_allow,
                unsolved_items,
                &mut unsolved_map,
            );
        }

        self.unsolved_items = unsolved_map.into_values().flatten().collect();

        Ok(())
    }

    fn mark_live_symbol(&mut self, def_id: LocalDefId) {
        if let Some(recorded) = &mut self.recorded {
            recorded.insert(DeadCodeRef::MarkLive(def_id));
            return;
        }
        self.live_symbols.insert(def_id, self.trivial_usage_sites.last().copied());
    }
}

impl<'tcx> Visitor<'tcx> for MarkSymbolVisitor<'tcx> {
    type Result = ControlFlow<ErrorGuaranteed>;

    fn visit_nested_body(&mut self, body: hir::BodyId) -> Self::Result {
        let typeck_results = self.tcx.typeck_body(body);

        // The result shouldn't be tainted, otherwise it will cause ICE.
        if let Some(guar) = typeck_results.tainted_by_errors {
            return ControlFlow::Break(guar);
        }

        let old_maybe_typeck_results = self.maybe_typeck_results.replace(typeck_results);
        let body = self.tcx.hir_body(body);
        let result = self.visit_body(body);
        self.maybe_typeck_results = old_maybe_typeck_results;

        result
    }

    fn visit_variant_data(&mut self, def: &'tcx hir::VariantData<'tcx>) -> Self::Result {
        let tcx = self.tcx;
        let unconditionally_treat_fields_as_live = self.repr_unconditionally_treats_fields_as_live;
        let has_repr_simd_or_scalable = self.repr_has_repr_simd_or_scalable;
        let effective_visibilities = &tcx.effective_visibilities(());
        let live_fields = def.fields().iter().filter_map(|f| {
            let def_id = f.def_id;
            if unconditionally_treat_fields_as_live
                || (f.is_positional() && has_repr_simd_or_scalable)
            {
                return Some(def_id);
            }
            if !effective_visibilities.is_reachable(f.hir_id.owner.def_id) {
                return None;
            }
            if effective_visibilities.is_reachable(def_id) { Some(def_id) } else { None }
        });
        for def_id in live_fields {
            self.mark_live_symbol(def_id);
        }

        intravisit::walk_struct_def(self, def)
    }

    fn visit_expr(&mut self, expr: &'tcx hir::Expr<'tcx>) -> Self::Result {
        match expr.kind {
            hir::ExprKind::Path(ref qpath @ QPath::TypeRelative(..)) => {
                let res = self.typeck_results().qpath_res(qpath, expr.hir_id);
                self.handle_res(res);
            }
            hir::ExprKind::MethodCall(..) => {
                self.lookup_and_handle_method(expr.hir_id);
            }
            hir::ExprKind::Field(ref lhs, ..) => {
                if self.typeck_results().opt_field_index(expr.hir_id).is_some() {
                    self.handle_field_access(lhs, expr.hir_id);
                } else {
                    self.tcx.dcx().span_delayed_bug(expr.span, "couldn't resolve index for field");
                }
            }
            hir::ExprKind::Struct(qpath, fields, _) => {
                let res = self.typeck_results().qpath_res(qpath, expr.hir_id);
                self.handle_res(res);
                if let ty::Adt(adt, _) = self.typeck_results().expr_ty(expr).kind() {
                    self.mark_as_used_if_union(adt, fields);
                }
            }
            hir::ExprKind::Closure(cls) => {
                self.insert_def_id(cls.def_id.to_def_id());
            }
            hir::ExprKind::OffsetOf(..) => {
                self.handle_offset_of(expr);
            }
            hir::ExprKind::RawHandle(pe) => {
                self.handle_raw_handle(expr, pe);
            }
            hir::ExprKind::Assign(ref lhs, ..) => {
                self.handle_assign(lhs);
                self.check_for_self_assign(expr);
            }
            _ => (),
        }

        intravisit::walk_expr(self, expr)
    }

    fn visit_arm(&mut self, arm: &'tcx hir::Arm<'tcx>) -> Self::Result {
        // Inside the body, ignore constructions of variants
        // necessary for the pattern to match. Those construction sites
        // can't be reached unless the variant is constructed elsewhere.
        let len = self.ignore_variant_stack.len();
        let mut seen_variants = DefIdSet::default();
        arm.pat.each_necessary_variant(|qpath, hir_id| {
            if let Res::Def(DefKind::Variant | DefKind::Ctor(CtorOf::Variant, ..), id) =
                self.typeck_results().qpath_res(qpath, hir_id)
                && seen_variants.insert(id)
            {
                self.ignore_variant_stack.push(id);
            }
        });
        let result = intravisit::walk_arm(self, arm);
        self.ignore_variant_stack.truncate(len);

        result
    }

    fn visit_pat(&mut self, pat: &'tcx hir::Pat<'tcx>) -> Self::Result {
        self.in_pat = true;
        match pat.kind {
            PatKind::Struct(ref path, fields, _) => {
                let res = self.typeck_results().qpath_res(path, pat.hir_id);
                self.handle_field_pattern_match(pat, res, fields);
            }
            PatKind::TupleStruct(ref qpath, fields, dotdot) => {
                let res = self.typeck_results().qpath_res(qpath, pat.hir_id);
                self.handle_tuple_field_pattern_match(pat, res, fields, dotdot);
            }
            _ => (),
        }

        let result = intravisit::walk_pat(self, pat);
        self.in_pat = false;

        result
    }

    fn visit_pat_expr(&mut self, expr: &'tcx rustc_hir::PatExpr<'tcx>) -> Self::Result {
        match &expr.kind {
            rustc_hir::PatExprKind::Path(qpath) => {
                // mark the type of variant live when meeting E::V in expr
                if let ty::Adt(adt, _) = self.typeck_results().node_type(expr.hir_id).kind() {
                    self.check_def_id(adt.did());
                }

                let res = self.typeck_results().qpath_res(qpath, expr.hir_id);
                self.handle_res(res);
            }
            _ => {}
        }
        intravisit::walk_pat_expr(self, expr)
    }

    fn visit_path(&mut self, path: &hir::Path<'tcx>, _: hir::HirId) -> Self::Result {
        self.handle_res(path.res);
        intravisit::walk_path(self, path)
    }

    fn visit_anon_const(&mut self, c: &'tcx hir::AnonConst) -> Self::Result {
        // When inline const blocks are used in pattern position, paths
        // referenced by it should be considered as used.
        let in_pat = mem::replace(&mut self.in_pat, false);

        self.mark_live_symbol(c.def_id);
        let result = intravisit::walk_anon_const(self, c);

        self.in_pat = in_pat;

        result
    }

    fn visit_inline_const(&mut self, c: &'tcx hir::ConstBlock) -> Self::Result {
        // When inline const blocks are used in pattern position, paths
        // referenced by it should be considered as used.
        let in_pat = mem::replace(&mut self.in_pat, false);

        self.mark_live_symbol(c.def_id);
        let result = intravisit::walk_inline_const(self, c);

        self.in_pat = in_pat;

        result
    }

    fn visit_trait_ref(&mut self, t: &'tcx hir::TraitRef<'tcx>) -> Self::Result {
        if let Some(trait_def_id) = t.path.res.opt_def_id()
            && let Some(segment) = t.path.segments.last()
            && let Some(args) = segment.args
        {
            for constraint in args.constraints {
                if let Some(def_id) = self
                    .tcx
                    .associated_items(trait_def_id)
                    .find_by_ident_and_kind(
                        self.tcx,
                        constraint.ident,
                        AssocTag::Const,
                        trait_def_id,
                    )
                    .map(|item| item.def_id)
                {
                    self.check_def_id(def_id);
                }
            }
        }

        intravisit::walk_trait_ref(self, t)
    }
}

fn has_allow_dead_code_or_lang_attr(
    tcx: TyCtxt<'_>,
    def_id: LocalDefId,
) -> Option<ComesFromAllowExpect> {
    let allowed = if tcx.item_checks_enabled() {
        tcx.dead_code_exemption(def_id)
    } else {
        dead_code_exemption(tcx, def_id)
    };
    allowed.map(
        |allowed| {
            if allowed { ComesFromAllowExpect::Yes } else { ComesFromAllowExpect::No }
        },
    )
}

/// `Some(true)` if it is allowed or expected, `Some(false)` if it has to be treated as live.
fn dead_code_exemption(tcx: TyCtxt<'_>, def_id: LocalDefId) -> Option<bool> {
    fn has_allow_expect_dead_code(tcx: TyCtxt<'_>, def_id: LocalDefId) -> bool {
        let hir_id = tcx.local_def_id_to_hir_id(def_id);
        let lint_level = tcx.lint_level_spec_at_node(DEAD_CODE, hir_id).level();
        matches!(lint_level, lint::Allow | lint::Expect)
    }

    fn has_used_like_attr(tcx: TyCtxt<'_>, def_id: LocalDefId) -> bool {
        tcx.def_kind(def_id).has_codegen_attrs() && {
            let cg_attrs = tcx.codegen_fn_attrs(def_id);

            // #[used], #[no_mangle], #[export_name], etc also keeps the item alive
            // forcefully, e.g., for placing it in a specific section.
            cg_attrs.contains_extern_indicator()
                || cg_attrs.flags.contains(CodegenFnAttrFlags::USED_COMPILER)
                || cg_attrs.flags.contains(CodegenFnAttrFlags::USED_LINKER)
        }
    }

    if has_allow_expect_dead_code(tcx, def_id) {
        Some(true)
    } else if has_used_like_attr(tcx, def_id)
        || find_attr!(tcx, def_id, Lang(..) | RustcCanonicalSymbol)
    {
        Some(false)
    } else {
        None
    }
}

/// Examine the given definition and record it in the worklist if it should be considered live.
///
/// We want to explicitly consider as live:
/// * Item annotated with #[allow(dead_code)]
///       This is done so that if we want to suppress warnings for a
///       group of dead functions, we only have to annotate the "root".
///       For example, if both `f` and `g` are dead and `f` calls `g`,
///       then annotating `f` with `#[allow(dead_code)]` will suppress
///       warning for both `f` and `g`.
///
/// * Item annotated with #[lang=".."]
///       Lang items are always callable from elsewhere.
///
/// For trait methods and implementations of traits, we are not certain that the definitions are
/// live at this stage. We record them in `unsolved_items` for later examination.
fn maybe_record_as_seed<'tcx>(
    tcx: TyCtxt<'tcx>,
    owner_id: hir::OwnerId,
    push_into_worklist: &mut impl FnMut(WorkItem),
    unsolved_items: &mut Vec<LocalDefId>,
) {
    match tcx.def_kind(owner_id) {
        DefKind::GlobalAsm => {
            // global_asm! is always live.
            push_into_worklist(WorkItem {
                id: owner_id.def_id,
                propagated: ComesFromAllowExpect::No,
                own: ComesFromAllowExpect::No,
                propagated_trivial_usage_site: None,
            });
        }
        DefKind::Const if tcx.item_name(owner_id.def_id) == kw::Underscore => {
            // `const _` is always live, as that syntax only exists for the side effects
            // of type checking and evaluating the constant expression, and marking them
            // as dead code would defeat that purpose.
            push_into_worklist(WorkItem {
                id: owner_id.def_id,
                propagated: ComesFromAllowExpect::No,
                own: ComesFromAllowExpect::No,
                propagated_trivial_usage_site: None,
            });
        }
        // Only looks at the HIR of constants, to not depend on function bodies.
        DefKind::AssocConst
            if tcx.item_name(owner_id.def_id) == kw::Underscore
                && tcx.def_kind(tcx.local_parent(owner_id.def_id))
                    == (DefKind::Impl { of_trait: false }) =>
        {
            // As with free constants named `_`, associated constants named `_` are always live.
            push_into_worklist(WorkItem {
                id: owner_id.def_id,
                propagated: ComesFromAllowExpect::No,
                own: ComesFromAllowExpect::No,
                propagated_trivial_usage_site: None,
            });
        }

        _ if let Some(comes_from_allow) =
            has_allow_dead_code_or_lang_attr(tcx, owner_id.def_id) =>
        {
            push_into_worklist(WorkItem {
                id: owner_id.def_id,
                propagated: comes_from_allow,
                own: comes_from_allow,
                propagated_trivial_usage_site: None,
            });
        }

        DefKind::AssocFn | DefKind::AssocConst | DefKind::AssocTy => {
            let parent = tcx.local_parent(owner_id.def_id);
            match tcx.def_kind(parent) {
                DefKind::Impl { of_trait: false } | DefKind::Trait => {}
                DefKind::Impl { of_trait: true } => {
                    // We only care about associated items of traits,
                    // because they cannot be visited directly,
                    // so we later mark them as live if their corresponding traits
                    // or trait items and self types are both live,
                    // but inherent associated items can be visited and marked directly.
                    unsolved_items.push(owner_id.def_id);
                }
                _ => bug!(),
            }
        }
        DefKind::Impl { of_trait: true } => {
            unsolved_items.push(owner_id.def_id);
        }
        _ => {}
    }
}

#[derive(Default)]
struct DeferredSeeds {
    pub_reachables: Vec<WorkItem>,
    come_from_allow: Vec<WorkItem>,
}

struct SeedWorklists {
    worklist: Vec<WorkItem>,
    deferred_seeds: DeferredSeeds,
    unsolved_items: Vec<LocalDefId>,
}

fn create_and_seed_worklist(tcx: TyCtxt<'_>) -> SeedWorklists {
    let mut unsolved_items = Vec::new();
    let mut deferred_seeds = DeferredSeeds::default();
    let mut worklist = Vec::new();

    if let Some((def_id, _)) = tcx.entry_fn(())
        && let Some(local_def_id) = def_id.as_local()
    {
        worklist.push(WorkItem {
            id: local_def_id,
            propagated: ComesFromAllowExpect::No,
            own: ComesFromAllowExpect::No,
            propagated_trivial_usage_site: None,
        });
    }

    // Under `--test`, what `main` resolves to is the would-be entry point of a normal build,
    // so keep it live, unless a stripped user `#[rustc_main]` would have been the entry instead.
    if tcx.sess.is_test_crate()
        && !tcx.sess.removed_rustc_main_attr.load(Ordering::Relaxed)
        && let Some(main_def) = tcx.resolutions(()).main_def
        && let Some(def_id) = main_def.opt_fn_def_id()
        && let Some(local_def_id) = def_id.as_local()
    {
        worklist.push(WorkItem {
            id: local_def_id,
            propagated: ComesFromAllowExpect::No,
            own: ComesFromAllowExpect::No,
            propagated_trivial_usage_site: None,
        });
    }

    for (id, effective_vis) in tcx.effective_visibilities(()).iter() {
        if effective_vis.is_public_at_level(Level::Reachable) {
            deferred_seeds.pub_reachables.push(WorkItem {
                id: *id,
                propagated: ComesFromAllowExpect::No,
                own: ComesFromAllowExpect::No,
                propagated_trivial_usage_site: None,
            });
        }
    }

    let mut push_into_worklist = |work_item: WorkItem| match work_item.own {
        ComesFromAllowExpect::Yes => deferred_seeds.come_from_allow.push(work_item),
        ComesFromAllowExpect::No => worklist.push(work_item),
    };
    let crate_items = tcx.hir_crate_items(());
    for id in crate_items.owners() {
        maybe_record_as_seed(tcx, id, &mut push_into_worklist, &mut unsolved_items);
    }

    SeedWorklists { worklist, deferred_seeds, unsolved_items }
}

fn live_symbols_and_trivial_usage_sites(
    tcx: TyCtxt<'_>,
    (): (),
) -> Result<DeadCodeLivenessSummary, ErrorGuaranteed> {
    let summary = find_live_symbols(tcx, false)?;
    if tcx.verify_item_checks() {
        let expected = find_live_symbols(tcx, true)?;
        assert!(summary == expected, "per-item dead code analysis differs");
    }
    Ok(summary)
}

fn dead_code_refs(tcx: TyCtxt<'_>, def_id: LocalDefId) -> &[DeadCodeRef] {
    let mut visitor = MarkSymbolVisitor::new(tcx, Vec::new(), Vec::new(), IndexVec::new());
    visitor.recorded = Some(Default::default());
    let result = visitor.visit_node(def_id);
    let mut refs = visitor.recorded.unwrap();
    if result.is_break() {
        refs.insert(DeadCodeRef::Error);
    }
    tcx.arena.alloc_from_iter(refs)
}

fn find_live_symbols(
    tcx: TyCtxt<'_>,
    classic: bool,
) -> Result<DeadCodeLivenessSummary, ErrorGuaranteed> {
    let SeedWorklists { worklist, deferred_seeds, unsolved_items } = create_and_seed_worklist(tcx);
    // Pre-allocate one entry for each `LocalDefId`.
    let scanned = IndexVec::from_elem_n(None, tcx.definitions().num_definitions());
    let mut symbol_visitor = MarkSymbolVisitor::new(tcx, worklist, unsolved_items, scanned);
    symbol_visitor.classic = classic;
    symbol_visitor.mark_live_symbols_and_trivial_usage_sites(true)?;
    let pre_deferred_seeding = symbol_visitor.live_symbols.clone().make_snapshot(tcx);

    if !deferred_seeds.pub_reachables.is_empty() {
        symbol_visitor.worklist.extend(deferred_seeds.pub_reachables);
        symbol_visitor.mark_live_symbols_and_trivial_usage_sites(true)?;
    }

    if !deferred_seeds.come_from_allow.is_empty() {
        symbol_visitor.worklist.extend(deferred_seeds.come_from_allow);
        symbol_visitor.mark_live_symbols_and_trivial_usage_sites(false)?;
    }

    Ok(DeadCodeLivenessSummary {
        pre_deferred_seeding,
        final_result: symbol_visitor.live_symbols.make_snapshot(tcx),
    })
}

struct DeadItem {
    def_id: LocalDefId,
    name: Symbol,
    level_plus: (lint::Level, Option<StableLintExpectationId>),
}

struct DeadVisitor<'tcx> {
    tcx: TyCtxt<'tcx>,
    target_lint: &'static Lint,
    live_symbols: &'tcx DeadCodeLivenessSnapshot,
}

enum ShouldWarnAboutField {
    Yes,
    No,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum ReportOn {
    /// Report on something that hasn't got a proper name to refer to
    TupleField,
    /// Report on something that has got a name, which could be a field but also a method
    NamedField,
}

impl<'tcx> DeadVisitor<'tcx> {
    fn should_warn_about_field(&mut self, field: &ty::FieldDef) -> ShouldWarnAboutField {
        if self.live_symbols.is_live(&field.did.expect_local()) {
            return ShouldWarnAboutField::No;
        }
        let field_type = self.tcx.type_of(field.did).instantiate_identity().skip_norm_wip();
        if field_type.is_phantom_data() {
            return ShouldWarnAboutField::No;
        }
        let is_positional = field.name.as_str().starts_with(|c: char| c.is_ascii_digit());
        if is_positional
            && self
                .tcx
                .layout_of(
                    ty::TypingEnv::non_body_analysis(self.tcx, field.did)
                        .as_query_input(field_type),
                )
                .map_or(true, |layout| layout.is_zst())
        {
            return ShouldWarnAboutField::No;
        }
        ShouldWarnAboutField::Yes
    }

    fn def_lint_level_plus(
        &self,
        id: LocalDefId,
    ) -> (lint::Level, Option<StableLintExpectationId>) {
        let hir_id = self.tcx.local_def_id_to_hir_id(id);
        let level_spec = self.tcx.lint_level_spec_at_node(self.target_lint, hir_id);
        (level_spec.level(), level_spec.lint_id())
    }

    fn fulfill_dead_code_expectations(&self, def_id: LocalDefId, include: bool) {
        let fulfill_if_expected = |node: DefId| {
            // Only consider local, dead symbols where lint level carries an expectation
            if let Some(node) = node.as_local()
                && !self.live_symbols.is_live(&node)
                && let (_, Some(expectation)) = self.def_lint_level_plus(node)
            {
                // Same mechanism as LintContext::fulfill_expectation.
                self.tcx.dcx().fulfill_expectation(expectation);
            }
        };

        if include {
            fulfill_if_expected(def_id.to_def_id());
        }

        match self.tcx.def_kind(def_id) {
            DefKind::Struct | DefKind::Union | DefKind::Enum => {
                let adt = self.tcx.adt_def(def_id);
                for variant in adt.variants() {
                    if variant.def_id != def_id.to_def_id() {
                        fulfill_if_expected(variant.def_id);
                    }
                    for field in &variant.fields {
                        fulfill_if_expected(field.did);
                    }
                }
            }
            DefKind::Variant => {
                let parent_enum = self.tcx.local_parent(def_id);
                let variant = self.tcx.adt_def(parent_enum).variant_with_id(def_id.to_def_id());
                //Check to see if fields carry expectation
                for field in &variant.fields {
                    fulfill_if_expected(field.did);
                }
            }
            DefKind::Trait => {
                for &assoc_def_id in self.tcx.associated_item_def_ids(def_id) {
                    fulfill_if_expected(assoc_def_id);
                }
            }
            _ => {}
        }
    }

    fn dead_code_pub_in_binary_note(&self) -> Option<DeadCodePubInBinaryNote> {
        self.target_lint.name.eq(DEAD_CODE_PUB_IN_BINARY.name).then_some(DeadCodePubInBinaryNote)
    }

    // # Panics
    // All `dead_codes` must have the same lint level, otherwise we will intentionally ICE.
    // This is because we emit a multi-spanned lint using the lint level of the `dead_codes`'s
    // first local def id.
    // Prefer calling `Self.warn_dead_code` or `Self.warn_dead_code_grouped_by_lint_level`
    // since those methods group by lint level before calling this method.
    fn lint_at_single_level(
        &self,
        dead_codes: &[&DeadItem],
        participle: &str,
        parent_item: Option<LocalDefId>,
        report_on: ReportOn,
    ) {
        let Some(&first_item) = dead_codes.first() else { return };
        let tcx = self.tcx;

        let first_lint_level_plus = first_item.level_plus;
        assert!(dead_codes.iter().skip(1).all(|item| item.level_plus == first_lint_level_plus));

        let names: Vec<_> = dead_codes.iter().map(|item| item.name).collect();
        let spans: Vec<_> = dead_codes
            .iter()
            .map(|item| {
                let span = tcx.def_span(item.def_id);
                let ident_span = tcx.def_ident_span(item.def_id);
                // FIXME(cjgillot) this SyntaxContext manipulation does not make any sense.
                ident_span.map(|s| s.with_ctxt(span.ctxt())).unwrap_or(span)
            })
            .collect();

        let mut descr = tcx.def_descr(first_item.def_id.to_def_id());
        // `impl` blocks are "batched" and (unlike other batching) might
        // contain different kinds of associated items.
        if dead_codes.iter().any(|item| tcx.def_descr(item.def_id.to_def_id()) != descr) {
            descr = "associated item"
        }

        let num = dead_codes.len();
        let multiple = num > 6;
        let name_list = names.into();

        let parent_info = parent_item.map(|parent_item| {
            let parent_descr = tcx.def_descr(parent_item.to_def_id());
            let span = if let DefKind::Impl { .. } = tcx.def_kind(parent_item) {
                tcx.def_span(parent_item)
            } else {
                tcx.def_ident_span(parent_item).unwrap()
            };
            ParentInfo { num, descr, parent_descr, span }
        });

        let trivial_usage_sites = self.trivial_usage_sites(dead_codes);

        let diag = match report_on {
            ReportOn::TupleField => {
                let tuple_fields = if let Some(parent_id) = parent_item
                    && let node = tcx.hir_node_by_def_id(parent_id)
                    && let hir::Node::Item(hir::Item {
                        kind: hir::ItemKind::Struct(_, _, hir::VariantData::Tuple(fields, _, _)),
                        ..
                    }) = node
                {
                    *fields
                } else {
                    &[]
                };

                let trailing_tuple_fields = if tuple_fields.len() >= dead_codes.len() {
                    LocalDefIdSet::from_iter(
                        tuple_fields
                            .iter()
                            .skip(tuple_fields.len() - dead_codes.len())
                            .map(|f| f.def_id),
                    )
                } else {
                    LocalDefIdSet::default()
                };

                let fields_suggestion =
                    // Suggest removal if all tuple fields are at the end.
                    // Otherwise suggest removal or changing to unit type
                    if dead_codes.iter().all(|dc| trailing_tuple_fields.contains(&dc.def_id)) {
                        ChangeFields::Remove { num }
                    } else {
                        ChangeFields::ChangeToUnitTypeOrRemove { num, spans: spans.clone() }
                    };

                MultipleDeadCodes::UnusedTupleStructFields {
                    multiple,
                    num,
                    descr,
                    participle,
                    name_list,
                    dead_code_pub_in_binary_note: self.dead_code_pub_in_binary_note(),
                    change_fields_suggestion: fields_suggestion,
                    parent_info,
                    trivial_usage_sites,
                }
            }
            ReportOn::NamedField => {
                let enum_variants_with_same_name = dead_codes
                    .iter()
                    .filter_map(|dead_item| {
                        if let DefKind::AssocFn | DefKind::AssocConst =
                            tcx.def_kind(dead_item.def_id)
                            && let impl_did = tcx.local_parent(dead_item.def_id)
                            && let DefKind::Impl { of_trait: false } = tcx.def_kind(impl_did)
                            && let ty::Adt(maybe_enum, _) =
                                tcx.type_of(impl_did).instantiate_identity().skip_norm_wip().kind()
                            && maybe_enum.is_enum()
                            && let Some(variant) =
                                maybe_enum.variants().iter().find(|i| i.name == dead_item.name)
                        {
                            Some(crate::diagnostics::EnumVariantSameName {
                                dead_descr: tcx.def_descr(dead_item.def_id.to_def_id()),
                                dead_name: dead_item.name,
                                variant_span: tcx.def_span(variant.def_id),
                            })
                        } else {
                            None
                        }
                    })
                    .collect();

                MultipleDeadCodes::DeadCodes {
                    multiple,
                    num,
                    descr,
                    participle,
                    name_list,
                    dead_code_pub_in_binary_note: self.dead_code_pub_in_binary_note(),
                    parent_info,
                    trivial_usage_sites,
                    enum_variants_with_same_name,
                }
            }
        };

        let hir_id = tcx.local_def_id_to_hir_id(first_item.def_id);
        self.tcx.emit_node_span_lint(self.target_lint, hir_id, MultiSpan::from_spans(spans), diag);
    }

    fn trivial_usage_sites(
        &self,
        dead_items: &[&DeadItem],
    ) -> Vec<crate::diagnostics::TrivialUsageSite> {
        // For grouped diagnostics, we emit one note per usage site
        // wherein we point to all the items which are ignored due to the site.
        // Here, we invert the mapping from DefId -> [SiteId] to SiteId -> [DefId]
        let mut sites: FxHashMap<LocalDefId, Vec<LocalDefId>> = FxHashMap::default();
        for item in dead_items {
            for site_id in self.live_symbols.trivial_usage_sites(&item.def_id) {
                sites.entry(site_id).or_default().push(item.def_id);
            }
        }
        // We immediately sort these by span afterwards, so
        // the instability does not matter
        #[expect(rustc::potential_query_instability)]
        let mut notes: Vec<_> = sites
            .into_iter()
            .map(|(usage_site_id, def_ids)| {
                let usage_site_hir_id = self.tcx.local_def_id_to_hir_id(usage_site_id);
                let attr_span =
                    find_attr!(self.tcx, usage_site_id, RustcTrivialFieldReads(span) => *span)
                        .unwrap();
                let names: Vec<_> =
                    def_ids.iter().map(|def_id| self.tcx.item_name(*def_id)).collect();
                let multiple = names.len() > 1;
                let names = names.into();
                let (span, usage_msg) = match attr_span.ctxt().outer_expn_data().kind {
                    ExpnKind::Macro(MacroKind::Derive, name) => {
                        (attr_span, format!("in the expansion of the derive macro `{name}`"))
                    }
                    ExpnKind::Macro(_, name) => {
                        let span = if attr_span.in_external_macro(self.tcx.sess.source_map()) {
                            attr_span
                        } else {
                            // For local macros, point to the item, not the attr
                            self.tcx.hir_span(usage_site_hir_id)
                        };
                        (span, format!("in the expansion of the macro `{name}`"))
                    }
                    _ => {
                        // The hir node always has a name, since `rustc_trivial_field_reads`
                        // can only be on functions and methods.
                        let msg = format!("in `{}`", self.tcx.hir_name(usage_site_hir_id));
                        (self.tcx.hir_span(usage_site_hir_id), msg)
                    }
                };
                crate::diagnostics::TrivialUsageSite { names, span, usage_msg, multiple }
            })
            .collect();
        notes.sort_unstable_by_key(|note| note.span.lo_hi());
        notes
    }

    fn warn_multiple(
        &self,
        def_id: LocalDefId,
        participle: &str,
        dead_codes: Vec<DeadItem>,
        report_on: ReportOn,
    ) {
        let mut dead_codes = dead_codes
            .iter()
            .filter(|v| !v.name.as_str().starts_with('_'))
            .collect::<Vec<&DeadItem>>();
        if dead_codes.is_empty() {
            return;
        }
        // FIXME: `dead_codes` should probably be morally equivalent to
        // `IndexMap<(Level, StableLintExpectationId), (DefId, Symbol)>`
        dead_codes.sort_by_key(|v| v.level_plus.0);
        for group in dead_codes.chunk_by(|a, b| a.level_plus == b.level_plus) {
            self.lint_at_single_level(&group, participle, Some(def_id), report_on);
        }
    }

    fn warn_dead_code(&mut self, id: LocalDefId, participle: &str) {
        let item = DeadItem {
            def_id: id,
            name: self.tcx.item_name(id.to_def_id()),
            level_plus: self.def_lint_level_plus(id),
        };
        self.lint_at_single_level(&[&item], participle, None, ReportOn::NamedField);
    }

    fn check_definition(&mut self, def_id: LocalDefId) {
        if self.is_live_code(def_id) {
            return;
        }
        match self.tcx.def_kind(def_id) {
            DefKind::AssocConst
            | DefKind::AssocTy
            | DefKind::AssocFn
            | DefKind::Fn
            | DefKind::Static { .. }
            | DefKind::Const
            | DefKind::TyAlias
            | DefKind::Enum
            | DefKind::Union
            | DefKind::ForeignTy
            | DefKind::Trait => self.warn_dead_code(def_id, "used"),
            DefKind::Struct => self.warn_dead_code(def_id, "constructed"),
            DefKind::Variant | DefKind::Field => bug!("should be handled specially"),
            _ => {}
        }
    }

    fn is_live_code(&self, def_id: LocalDefId) -> bool {
        // if we cannot get a name for the item, then we just assume that it is
        // live. I mean, we can't really emit a lint.
        let Some(name) = self.tcx.opt_item_name(def_id.to_def_id()) else {
            return true;
        };

        self.live_symbols.is_live(&def_id) || name.as_str().starts_with('_')
    }
}

fn check_mod_deathness(tcx: TyCtxt<'_>, module: LocalModId) {
    let Ok(DeadCodeLivenessSummary { pre_deferred_seeding, final_result }) =
        tcx.live_symbols_and_trivial_usage_sites(()).as_ref()
    else {
        return;
    };

    let module_items = tcx.hir_module_items(module);

    if tcx.crate_types().contains(&CrateType::Executable) {
        let is_unused_pub = |def_id: LocalDefId| {
            tcx.effective_visibilities(()).is_public_at_level(def_id, Level::Reachable)
                && !pre_deferred_seeding.is_live(&def_id)
        };

        lint_dead_codes(
            tcx,
            DEAD_CODE_PUB_IN_BINARY,
            module,
            &pre_deferred_seeding,
            module_items.free_items().filter(|free_item| is_unused_pub(free_item.owner_id.def_id)),
            module_items
                .foreign_items()
                .filter(|foreign_item| is_unused_pub(foreign_item.owner_id.def_id)),
        );
    }

    lint_dead_codes(
        tcx,
        DEAD_CODE,
        module,
        &final_result,
        module_items.free_items(),
        module_items.foreign_items(),
    );
}

fn lint_dead_codes<'tcx>(
    tcx: TyCtxt<'tcx>,
    target_lint: &'static Lint,
    module: LocalModId,
    live_symbols: &'tcx DeadCodeLivenessSnapshot,
    free_items: impl Iterator<Item = ItemId>,
    foreign_items: impl Iterator<Item = ForeignItemId>,
) {
    let mut visitor = DeadVisitor { tcx, target_lint, live_symbols };
    for item in free_items {
        let def_kind = tcx.def_kind(item.owner_id);

        let mut dead_codes = Vec::new();
        // Only diagnose unused assoc items in inherent impl and used trait,
        // for unused assoc items in impls of trait,
        // we have diagnosed them in the trait if they are unused,
        // for unused assoc items in unused trait,
        // we have diagnosed the unused trait.
        if def_kind == (DefKind::Impl { of_trait: false })
            || (def_kind == DefKind::Trait && live_symbols.is_live(&item.owner_id.def_id))
        {
            for &def_id in tcx.associated_item_def_ids(item.owner_id.def_id) {
                if let Some(local_def_id) = def_id.as_local()
                    && !visitor.is_live_code(local_def_id)
                {
                    let name = tcx.item_name(def_id);
                    let level_plus = visitor.def_lint_level_plus(local_def_id);
                    dead_codes.push(DeadItem { def_id: local_def_id, name, level_plus });
                }
            }
        }
        if !dead_codes.is_empty() {
            visitor.warn_multiple(item.owner_id.def_id, "used", dead_codes, ReportOn::NamedField);
        }

        if !live_symbols.is_live(&item.owner_id.def_id) {
            let parent = tcx.local_parent(item.owner_id.def_id);
            if parent != module.to_local_def_id() && !live_symbols.is_live(&parent) {
                // We already have diagnosed something, but check parent's field for #[expect]
                visitor.fulfill_dead_code_expectations(item.owner_id.def_id, true);
                continue;
            }
            visitor.check_definition(item.owner_id.def_id);
            visitor.fulfill_dead_code_expectations(item.owner_id.def_id, false);
            continue;
        }

        if let DefKind::Struct | DefKind::Union | DefKind::Enum = def_kind {
            let adt = tcx.adt_def(item.owner_id);
            let mut dead_variants = Vec::new();

            for variant in adt.variants() {
                let def_id = variant.def_id.expect_local();
                if !live_symbols.is_live(&def_id) {
                    // Record to group diagnostics.
                    let level_plus = visitor.def_lint_level_plus(def_id);
                    dead_variants.push(DeadItem { def_id, name: variant.name, level_plus });
                    visitor.fulfill_dead_code_expectations(def_id, false);
                    continue;
                }

                let is_positional = variant.fields.raw.first().is_some_and(|field| {
                    field.name.as_str().starts_with(|c: char| c.is_ascii_digit())
                });
                let report_on =
                    if is_positional { ReportOn::TupleField } else { ReportOn::NamedField };
                let dead_fields = variant
                    .fields
                    .iter()
                    .filter_map(|field| {
                        let def_id = field.did.expect_local();
                        if let ShouldWarnAboutField::Yes = visitor.should_warn_about_field(field) {
                            let level_plus = visitor.def_lint_level_plus(def_id);
                            Some(DeadItem { def_id, name: field.name, level_plus })
                        } else {
                            None
                        }
                    })
                    .collect();
                visitor.warn_multiple(def_id, "read", dead_fields, report_on);
            }

            visitor.warn_multiple(
                item.owner_id.def_id,
                "constructed",
                dead_variants,
                ReportOn::NamedField,
            );
        }
    }

    for foreign_item in foreign_items {
        visitor.check_definition(foreign_item.owner_id.def_id);
    }
}

pub(crate) fn provide(providers: &mut Providers) {
    *providers = Providers {
        live_symbols_and_trivial_usage_sites,
        dead_code_refs,
        dead_code_exemption,
        check_mod_deathness,
        ..*providers
    };
}
