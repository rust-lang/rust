use rustc_data_structures::fx::FxHashSet;
use rustc_hir::def::DefKind;
use rustc_hir::def_id::{DefId, DefIdMap};
use rustc_middle::mir::interpret::ErrorHandled;
use rustc_middle::mir::{Body, Const, UnevaluatedConst};
use rustc_middle::ty::{
    self, Instance, InstanceKind, TyCtxt, TypeSuperVisitable, TypeVisitable, TypeVisitableExt,
    TypeVisitor,
};
use rustc_span::Span;
use rustc_trait_selection::infer::TyCtxtInferExt;
use rustc_trait_selection::traits::{
    ImplSource, Obligation, ObligationCause, ObligationCtxt, SelectionContext,
};

use crate::diagnostics::RecursionLimit;

// Checks the current instance and functions inlined into its MIR.
pub(super) fn check_impl_bounds<'tcx>(
    tcx: TyCtxt<'tcx>,
    instance: Instance<'tcx>,
    body: &Body<'tcx>,
) {
    check_instance(tcx, instance);

    if !body.required_consts().is_empty() {
        check_required_consts(tcx, instance, body);
    }

    let typing_env = ty::TypingEnv::fully_monomorphized();
    // MIR inlining can remove the callee from the caller's mentioned items.
    for scope in &body.source_scopes {
        if let Some((callee, _)) = scope.inlined
            && let Ok(callee) = instance.try_instantiate_mir_and_normalize_erasing_regions(
                tcx,
                typing_env,
                ty::EarlyBinder::bind(tcx, callee),
            )
        {
            check_instance(tcx, callee);
            // Inlining may have normalized a type-system constant to a value.
            // Inspect the original operands when the callee's MIR is available.
            if let InstanceKind::Item(def) = callee.def
                && tcx.is_mir_available(def)
            {
                check_required_consts(tcx, callee, tcx.instance_mir(callee.def));
            }
        }
    }
}

// Traverses referenced constants, resolves associated constants and tracks recursion.
fn check_required_consts<'tcx>(tcx: TyCtxt<'tcx>, instance: Instance<'tcx>, body: &Body<'tcx>) {
    let typing_env = ty::TypingEnv::fully_monomorphized();
    let mut seen = FxHashSet::default();
    let mut active = DefIdMap::<usize>::default();
    let mut pending = vec![(instance, body.required_consts().iter())];
    while let Some((owner, operands)) = pending.last_mut() {
        let Some(operand) = operands.next() else {
            let def_id = owner.def_id();
            pending.pop();
            if !pending.is_empty() {
                *active.get_mut(&def_id).unwrap() -= 1;
            }
            continue;
        };
        // Inspect aliases before normalization replaces them with their values.
        let (def, args) = match operand.const_ {
            Const::Unevaluated(ct, _) if ct.promoted.is_none() => (ct.def, ct.args),
            Const::Ty(_, ct) => {
                let ty::ConstKind::Alias(_, alias) = ct.kind() else { continue };
                let def = match alias.kind {
                    ty::AliasConstKind::InherentSelf { .. } => continue,
                    ty::AliasConstKind::Projection { def_id }
                    | ty::AliasConstKind::InherentImpl { def_id }
                    | ty::AliasConstKind::Free { def_id }
                    | ty::AliasConstKind::Anon { def_id } => def_id,
                };
                (def, alias.args)
            }
            _ => continue,
        };
        if !matches!(tcx.def_kind(def), DefKind::Const | DefKind::AssocConst | DefKind::AnonConst) {
            continue;
        }
        let Ok(args) = owner.try_instantiate_mir_and_normalize_erasing_regions(
            tcx,
            typing_env,
            ty::EarlyBinder::bind(tcx, args),
        ) else {
            continue;
        };
        let Ok(Some(item)) = Instance::try_resolve(tcx, typing_env, def, args) else {
            continue;
        };
        if !seen.insert(item) {
            continue;
        }
        if tcx.def_kind(item.def_id()) == DefKind::AssocConst {
            check_instance(tcx, item);
        }
        // A free constant or inline const can itself refer to an associated
        // constant. Each nested operand uses its own enclosing substitutions.
        let def_id = item.def_id();
        if tcx.is_trivial_const(def_id) {
            continue;
        }
        let repeats = active.entry(def_id).or_default();
        // A finite chain can repeatedly use the same associated constant with
        // smaller types. At the limit, require CTFE to establish that this
        // instance evaluates before descending through its required constants.
        if !tcx.recursion_limit().value_within_limit(*repeats) {
            match tcx.const_eval_instance(typing_env, item, operand.span) {
                Ok(_) => {}
                Err(err @ ErrorHandled::Reported(..)) => {
                    err.emit_note(tcx);
                    continue;
                }
                Err(ErrorHandled::TooGeneric(..)) => tcx.dcx().emit_fatal(RecursionLimit {
                    span: operand.span,
                    instance: item,
                    def_span: tcx.def_span(def_id),
                    def_path_str: tcx.def_path_str(def_id),
                }),
            }
        }
        *repeats += 1;
        pending.push((item, tcx.mir_for_ctfe(def_id).required_consts().iter()));
    }
}

// Instantiates trait predicates and triggers fulfillment of the selected implementation's obligations.
fn check_instance<'tcx>(tcx: TyCtxt<'tcx>, instance: Instance<'tcx>) {
    let InstanceKind::Item(def) = instance.def else { return };
    let env = ty::TypingEnv::fully_monomorphized();
    let mut seen = FxHashSet::default();
    let mut pending = vec![(def, instance.args)];

    while let Some((def, args)) = pending.pop() {
        for (clause, _) in tcx.clauses_of(def).instantiate(tcx, args) {
            let Some(bound) = clause.as_trait_clause() else { continue };

            if bound.polarity() != ty::ClausePolarity::Positive {
                continue;
            }
            let Ok(bound) = tcx.try_normalize_erasing_regions(env, bound) else {
                continue;
            };
            if !bound.bound_vars().iter().all(|v| matches!(v, ty::BoundVariableKind::Region(_))) {
                continue;
            }
            let tr = tcx.instantiate_bound_regions_with_erased(bound).trait_ref;
            let Some(key) = selected_impl(tcx, tr) else { continue };

            if !seen.insert(key) {
                continue;
            }

            let (impl_id, impl_args) = key;
            // Visit the written clauses before substitution introduces caller constants.
            for (clause, span) in tcx.clauses_of(impl_id).instantiate_identity(tcx) {
                clause.visit_with(&mut ImplConsts { tcx, span, impl_args });
            }
            pending.push(key);
        }
    }
}

fn selected_impl<'tcx>(
    tcx: TyCtxt<'tcx>,
    tr: ty::TraitRef<'tcx>,
) -> Option<(DefId, ty::GenericArgs<'tcx>)> {
    let env = ty::TypingEnv::fully_monomorphized();

    if tcx.next_trait_solver_globally() {
        let source = tcx.codegen_select_candidate(env.as_query_input(tr)).ok()?;
        let ImplSource::UserDefined(data) = source else { return None };

        return Some((data.impl_def_id, data.args));
    }

    let (infcx, param_env) =
        tcx.infer_ctxt().with_next_trait_solver(true).ignoring_regions().build_with_typing_env(env);

    let obligation = Obligation::new(tcx, ObligationCause::dummy(), param_env, tr);

    let mut selcx = SelectionContext::new(&infcx);
    let ImplSource::UserDefined(data) = selcx.select(&obligation).ok()?? else {
        return None;
    };

    let ocx = ObligationCtxt::new(&infcx);
    for obligation in data.nested {
        ocx.register_obligation(obligation);
    }
    if !ocx.evaluate_obligations_error_on_ambiguity().no_errors() {
        return None;
    }

    let args = infcx.deeply_resolve_ignoring_regions(data.args);
    if args.has_non_region_infer() {
        return None;
    }
    Some((data.impl_def_id, tcx.erase_and_anonymize_regions(args)))
}

struct ImplConsts<'tcx> {
    tcx: TyCtxt<'tcx>,
    span: Span,
    impl_args: ty::GenericArgs<'tcx>,
}

impl<'tcx> TypeVisitor<TyCtxt<'tcx>> for ImplConsts<'tcx> {
    fn visit_const(&mut self, ct: ty::Const<'tcx>) {
        let tcx = self.tcx;

        if let ty::ConstKind::Alias(_, alias) = ct.kind()
            && !ct.has_escaping_bound_vars()
            && !alias.kind.is_direct_const(tcx)
            && let ty::AliasConstKind::Free { def_id }
            | ty::AliasConstKind::InherentImpl { def_id }
            | ty::AliasConstKind::Projection { def_id } = alias.kind
        {
            let env = ty::TypingEnv::fully_monomorphized();

            let args = ty::EarlyBinder::bind(tcx, alias.args).instantiate(tcx, self.impl_args);

            if let Ok(args) = tcx.try_normalize_erasing_regions(env, args) {
                let uv = UnevaluatedConst::new(def_id, args);

                if let Err(err @ ErrorHandled::Reported(..)) =
                    tcx.const_eval_resolve(env, uv, self.span)
                {
                    err.emit_note(tcx);
                }
            }
        }

        ct.super_visit_with(self);
    }
}
