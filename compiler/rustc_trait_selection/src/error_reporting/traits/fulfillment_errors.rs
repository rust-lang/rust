// ignore-tidy-file-filelength
use core::ops::ControlFlow;
use std::borrow::Cow;
use std::collections::hash_set;
use std::path::PathBuf;

use rustc_ast::ast::LitKind;
use rustc_ast::{LitIntType, TraitObjectSyntax};
use rustc_attr_ir::diagnostic::CustomDiagnostic;
use rustc_attr_ir::find_attr;
use rustc_attr_ir::lang_items::LangItem;
use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_data_structures::unord::UnordSet;
use rustc_errors::codes::*;
use rustc_errors::{
    Applicability, Diag, ErrorGuaranteed, MultiSpan, StringPart, Sublevel, msg, pluralize,
    struct_span_code_err,
};
use rustc_hir::def_id::{DefId, LOCAL_CRATE, LocalDefId};
use rustc_hir::intravisit::Visitor;
use rustc_hir::{self as hir, Node, expr_needs_parens};
use rustc_infer::infer::{InferOk, TypeTrace};
use rustc_infer::traits::solve::Goal;
use rustc_infer::traits::{ImplSource, TraitErrors, WellFormedLoc};
use rustc_middle::traits::SignatureMismatchData;
use rustc_middle::traits::select::OverflowError;
use rustc_middle::ty::abstract_const::NotConstEvaluatable;
use rustc_middle::ty::error::{ExpectedFound, TypeError};
use rustc_middle::ty::print::{
    PrintPolyTraitClauseExt, PrintPolyTraitRefExt as _, PrintTraitClauseExt as _,
    PrintTraitRefExt as _, with_forced_trimmed_paths,
};
use rustc_middle::ty::transmute::{Answer, Reason};
use rustc_middle::ty::{
    self, ConstKind, GenericArgKind, GenericParamDefKind, IsSuggestable, TraitRef, Ty, TyCtxt,
    TypeFoldable, TypeFolder, TypeSuperFoldable, TypeVisitableExt, Unnormalized, Upcast,
};
use rustc_span::def_id::CrateNum;
use rustc_span::{
    BytePos, DUMMY_SP, ParentlessSpan, STDLIB_STABLE_CRATES, Span, Symbol, bug, span_bug, sym,
};
use tracing::{debug, instrument};

use super::suggestions::get_explanation_based_on_obligation;
use super::{ArgKind, CandidateSimilarity, GetSafeTransmuteErrorAndReason, ImplCandidate};
use crate::diagnostics::{
    AssocTypeWithSameName, ClosureFnMutLabel, ClosureFnOnceLabel, ClosureKindMismatch,
    CoroClosureNotFn, RefToFnOnce,
};
use crate::error_reporting::TypeErrCtxt;
use crate::error_reporting::infer::TyCategory;
use crate::error_reporting::traits::suggestions::ReturnsVisitor;
use crate::error_reporting::traits::{FindExprBySpan, report_dyn_incompatibility};
use crate::infer::{self, InferCtxt, InferCtxtExt as _};
use crate::traits::query::evaluate_obligation::InferCtxtExt as _;
use crate::traits::{
    MismatchedProjectionTypes, NormalizeExt, Obligation, ObligationCause, ObligationCauseCode,
    ObligationCtxt, PredicateObligation, SelectionContext, SelectionError, elaborate,
    specialization_graph, wf,
};

impl<'a, 'tcx> TypeErrCtxt<'a, 'tcx> {
    /// Checks for an explicit `Self: Trait` bound on an associated type impl.
    fn is_explicit_self_trait_bound_on_impl_assoc_type(
        &self,
        body_def_id: LocalDefId,
        cause_code: &ObligationCauseCode<'tcx>,
        trait_def_id: DefId,
    ) -> bool {
        let ObligationCauseCode::WhereClause(item_def_id, span) = *cause_code.peel_derives() else {
            return false;
        };
        // Continue only if there is an impl associated type corresponding to the expected trait item.
        if !self.tcx.opt_associated_item(body_def_id.to_def_id()).is_some_and(|assoc_item| {
            assoc_item.trait_item_def_id().is_some_and(|trait_item_def_id| {
                trait_item_def_id == item_def_id
                    && matches!(assoc_item.kind, ty::AssocKind::Type { .. })
            })
        }) {
            return false;
        }

        self.tcx.clauses_of(item_def_id).instantiate_own_identity().any(|(clause, clause_span)| {
            clause_span == span
                && clause.skip_norm_wip().as_trait_clause().is_some_and(|trait_pred| {
                    trait_pred.def_id() == trait_def_id
                        && trait_pred.skip_binder().self_ty().is_self_param()
                })
        })
    }

    /// The `root_obligation` parameter should be the `root_obligation` field
    /// from a `FulfillmentError`. If no `FulfillmentError` is available,
    /// then it should be the same as `obligation`.
    pub fn report_selection_error(
        &self,
        mut obligation: PredicateObligation<'tcx>,
        root_obligation: &PredicateObligation<'tcx>,
        error: &SelectionError<'tcx>,
    ) -> ErrorGuaranteed {
        let tcx = self.tcx;
        let mut span = obligation.cause.span;
        let mut long_ty_file = None;

        let mut err = match *error {
            SelectionError::Unimplemented => {
                // If this obligation was generated as a result of well-formedness checking, see if we
                // can get a better error message by performing HIR-based well-formedness checking.
                if let ObligationCauseCode::WellFormed(wf_loc) =
                    root_obligation.cause.code().peel_derives()
                    && !obligation.predicate.has_non_region_infer()
                    && !matches!(wf_loc, WellFormedLoc::None)
                {
                    if let Some(cause) = self.tcx.diagnostic_hir_wf_check((
                        tcx.erase_and_anonymize_regions(obligation.predicate),
                        *wf_loc,
                    )) {
                        obligation.cause = cause.clone();
                        span = obligation.cause.span;
                    }
                }

                if let ObligationCauseCode::CompareImplItem {
                    impl_item_def_id,
                    trait_item_def_id,
                    kind: _,
                } = *obligation.cause.code()
                {
                    debug!("ObligationCauseCode::CompareImplItemObligation");
                    return self
                        .report_extra_impl_obligation(
                            span,
                            impl_item_def_id,
                            trait_item_def_id,
                            &format!("`{}`", obligation.predicate),
                        )
                        .emit_err();
                }

                // Report a `ConstParamTy`-specific error
                match *obligation.cause.code().peel_derives() {
                    ObligationCauseCode::ConstParam(ty) => {
                        return self
                            .report_const_param_ty_error(
                                ty,
                                self.tcx.ty_span(obligation.cause.body_def_id),
                                &obligation,
                            )
                            .emit_err();
                    }
                    ObligationCauseCode::ConstItemTy(ty) => {
                        return self
                            .report_const_param_ty_error(ty, obligation.cause.span, &obligation)
                            .emit_err();
                    }
                    _ => {}
                }

                let bound_predicate = obligation.predicate.kind();
                match bound_predicate.skip_binder() {
                    ty::PredicateKind::Clause(ty::ClauseKind::Trait(trait_predicate)) => {
                        let leaf_trait_predicate = self.deeply_resolve_ignoring_regions(
                            bound_predicate.rebind(trait_predicate),
                        );

                        // Let's use the root obligation as the main message, when we care about the
                        // most general case ("X doesn't implement Pattern<'_>") over the case that
                        // happened to fail ("char doesn't implement Fn(&mut char)").
                        //
                        // We rely on a few heuristics to identify cases where this root
                        // obligation is more important than the leaf obligation:
                        let (main_trait_predicate, main_obligation) =
                            if let ty::PredicateKind::Clause(
                            ty::ClauseKind::Trait(root_pred)
                        ) = root_obligation.predicate.kind().skip_binder()
                            && !leaf_trait_predicate.self_ty().skip_binder().has_escaping_bound_vars()
                            && !root_pred.self_ty().has_escaping_bound_vars()
                            // The type of the leaf predicate is (roughly) the same as the type
                            // from the root predicate, as a proxy for "we care about the root"
                            // FIXME: this doesn't account for trivial derefs, but works as a first
                            // approximation.
                            && (
                                // `T: Trait` && `&&T: OtherTrait`, we want `OtherTrait`
                                self.can_eq(
                                    obligation.param_env,
                                    leaf_trait_predicate.self_ty().skip_binder(),
                                    root_pred.self_ty().peel_refs(),
                                )
                                // `&str: Iterator` && `&str: IntoIterator`, we want `IntoIterator`
                                || self.can_eq(
                                    obligation.param_env,
                                    leaf_trait_predicate.self_ty().skip_binder(),
                                    root_pred.self_ty(),
                                )
                            )
                            // The leaf trait and the root trait are different, so as to avoid
                            // talking about `&mut T: Trait` and instead remain talking about
                            // `T: Trait` instead
                            && leaf_trait_predicate.def_id() != root_pred.def_id()
                            // The root trait is not CoerceUnsized, because it's not something the user
                            // will be concerned about since it's the predicate is generated internally in the new solver.
                            && !self.tcx.is_lang_item(root_pred.def_id(), LangItem::CoerceUnsized)
                            // The root trait is not `Unsize`, as to avoid talking about it in
                            // `tests/ui/coercion/coerce-issue-49593-box-never.rs`.
                            && !self.tcx.is_lang_item(root_pred.def_id(), LangItem::Unsize)
                            {
                                (
                                    self.deeply_resolve_ignoring_regions(
                                        root_obligation.predicate.kind().rebind(root_pred),
                                    ),
                                    root_obligation,
                                )
                            } else {
                                (leaf_trait_predicate, &obligation)
                            };

                        if let Some(guar) = self
                            .emit_specialized_closure_kind_error(&obligation, leaf_trait_predicate)
                        {
                            return guar;
                        }

                        if let Err(guar) = leaf_trait_predicate.error_reported() {
                            return guar;
                        }
                        if self.is_explicit_self_trait_bound_on_impl_assoc_type(
                            obligation.cause.body_def_id,
                            obligation.cause.code(),
                            leaf_trait_predicate.def_id(),
                        ) && let ty::Param(param_ty) =
                            leaf_trait_predicate.skip_binder().self_ty().kind()
                        {
                            span = param_ty.span_from_generics(
                                self.tcx,
                                obligation.cause.body_def_id.to_def_id(),
                            );
                        }
                        // Silence redundant errors on binding access that are already
                        // reported on the binding definition (#56607).
                        if let Err(guar) = self.fn_arg_obligation(&obligation) {
                            return guar;
                        }
                        let (post_message, pre_message, type_def) = self
                            .get_parent_trait_ref(obligation.cause.code())
                            .map(|(t, s)| {
                                let t = self.tcx.short_string(t, &mut long_ty_file);
                                (
                                    format!(" in `{t}`"),
                                    format!("within `{t}`, "),
                                    s.map(|s| (format!("within this `{t}`"), s)),
                                )
                            })
                            .unwrap_or_default();

                        let CustomDiagnostic { message, label, notes, parent_label } = self
                            .on_unimplemented_note(
                                main_trait_predicate,
                                main_obligation,
                                &mut long_ty_file,
                            );

                        let have_alt_message = message.is_some() || label.is_some();

                        let message = message.unwrap_or_else(|| {
                            self.get_standard_error_message(
                                main_trait_predicate,
                                None,
                                post_message,
                                &mut long_ty_file,
                            )
                        });
                        let is_try_conversion =
                            self.is_try_conversion(span, main_trait_predicate.def_id());
                        let is_question_mark = matches!(
                            root_obligation.cause.code().peel_derives(),
                            ObligationCauseCode::QuestionMark,
                        ) && !(self
                            .tcx
                            .is_diagnostic_item(sym::FromResidual, main_trait_predicate.def_id())
                            || self.tcx.is_lang_item(main_trait_predicate.def_id(), LangItem::Try));
                        let is_unsize =
                            self.tcx.is_lang_item(leaf_trait_predicate.def_id(), LangItem::Unsize);
                        let question_mark_message = "the question mark operation (`?`) implicitly \
                                                     performs a conversion on the error value \
                                                     using the `From` trait";
                        let (message, notes) = if is_try_conversion {
                            let ty = self.tcx.short_string(
                                main_trait_predicate.skip_binder().self_ty(),
                                &mut long_ty_file,
                            );
                            // We have a `-> Result<_, E1>` and `gives_E2()?`.
                            (
                                format!("`?` couldn't convert the error to `{ty}`"),
                                vec![question_mark_message.to_owned()],
                            )
                        } else if is_question_mark {
                            let main_trait_predicate =
                                self.tcx.short_string(main_trait_predicate, &mut long_ty_file);
                            // Similar to the case above, but in this case the conversion is for a
                            // trait object: `-> Result<_, Box<dyn Error>` and `gives_E()?` when
                            // `E: Error` isn't met.
                            (
                                format!(
                                    "`?` couldn't convert the error: `{main_trait_predicate}` is \
                                     not satisfied",
                                ),
                                vec![question_mark_message.to_owned()],
                            )
                        } else {
                            (message, notes)
                        };

                        let (err_msg, safe_transmute_explanation) = if self
                            .tcx
                            .is_lang_item(main_trait_predicate.def_id(), LangItem::TransmuteTrait)
                        {
                            // Recompute the safe transmute reason and use that for the error reporting
                            let (report_obligation, report_pred) = self
                                .select_transmute_obligation_for_reporting(
                                    &obligation,
                                    main_trait_predicate,
                                    root_obligation,
                                );

                            match self.get_safe_transmute_error_and_reason(
                                report_obligation,
                                report_pred,
                                span,
                            ) {
                                GetSafeTransmuteErrorAndReason::Silent => {
                                    return self
                                        .dcx()
                                        .span_delayed_bug(span, "silent safe transmute error");
                                }
                                GetSafeTransmuteErrorAndReason::Default => (message, None),
                                GetSafeTransmuteErrorAndReason::Error {
                                    err_msg,
                                    safe_transmute_explanation,
                                } => (err_msg, safe_transmute_explanation),
                            }
                        } else {
                            (message, None)
                        };

                        let mut err = struct_span_code_err!(self.dcx(), span, E0277, "{}", err_msg);

                        let trait_def_id = main_trait_predicate.def_id();
                        let leaf_trait_def_id = leaf_trait_predicate.def_id();
                        if (self.tcx.is_diagnostic_item(sym::From, trait_def_id)
                            || self.tcx.is_diagnostic_item(sym::TryFrom, trait_def_id))
                            && (self.tcx.is_diagnostic_item(sym::From, leaf_trait_def_id)
                                || self.tcx.is_diagnostic_item(sym::TryFrom, leaf_trait_def_id))
                            && let Some(trait_ref) =
                                leaf_trait_predicate.no_bound_vars().map(|pred| pred.trait_ref)
                            && let Some(found_ty) =
                                trait_ref.args.get(1).and_then(|arg| arg.as_type())
                            && let Some(ty) =
                                main_trait_predicate.no_bound_vars().map(|pred| pred.self_ty())
                            && let Some(cast_ty) =
                                self.find_explicit_cast_type(obligation.param_env, found_ty, ty)
                        {
                            let found_ty_str = self.tcx.short_string(found_ty, &mut long_ty_file);
                            let cast_ty_str = self.tcx.short_string(cast_ty, &mut long_ty_file);

                            err.help(format!(
                                "consider casting the `{found_ty_str}` value to `{cast_ty_str}`",
                            ));
                        }

                        *err.long_ty_path() = long_ty_file;

                        let mut suggested = false;
                        let mut noted_missing_impl = false;
                        if is_try_conversion || is_question_mark {
                            (suggested, noted_missing_impl) = self.try_conversion_context(
                                &obligation,
                                main_trait_predicate,
                                &mut err,
                            );
                        }

                        suggested |= self.detect_negative_literal(
                            &obligation,
                            main_trait_predicate,
                            &mut err,
                        );

                        if let Some(ret_span) = self.return_type_span(&obligation) {
                            if is_try_conversion {
                                let ty = self.tcx.short_string(
                                    main_trait_predicate.skip_binder().self_ty(),
                                    err.long_ty_path(),
                                );
                                err.span_label(
                                    ret_span,
                                    format!("expected `{ty}` because of this"),
                                );
                            } else if is_question_mark {
                                let main_trait_predicate =
                                    self.tcx.short_string(main_trait_predicate, err.long_ty_path());
                                err.span_label(
                                    ret_span,
                                    format!("required `{main_trait_predicate}` because of this"),
                                );
                            }
                        }

                        if tcx.is_lang_item(leaf_trait_predicate.def_id(), LangItem::Tuple) {
                            self.add_tuple_trait_message(
                                obligation.cause.code().peel_derives(),
                                &mut err,
                            );
                        }

                        let explanation = get_explanation_based_on_obligation(
                            self.tcx,
                            &obligation,
                            leaf_trait_predicate,
                            pre_message,
                            err.long_ty_path(),
                        );

                        self.check_for_binding_assigned_block_without_tail_expression(
                            &obligation,
                            &mut err,
                            leaf_trait_predicate,
                        );
                        self.suggest_add_result_as_return_type(
                            &obligation,
                            &mut err,
                            leaf_trait_predicate,
                        );

                        if self.suggest_add_reference_to_arg(
                            &obligation,
                            &mut err,
                            leaf_trait_predicate,
                            have_alt_message,
                        ) {
                            self.note_obligation_cause(&mut err, &obligation);
                            return err.emit_err();
                        }

                        let ty_span = match leaf_trait_predicate.self_ty().skip_binder().kind() {
                            ty::Adt(def, _)
                                if def.did().is_local()
                                    && !self
                                        .can_suggest_derive(&obligation, leaf_trait_predicate) =>
                            {
                                self.tcx.def_span(def.did())
                            }
                            ty::Closure(def_id, _) => self.tcx.def_span(def_id),
                            _ => DUMMY_SP,
                        };
                        if let Some(s) = label {
                            // If it has a custom `#[rustc_on_unimplemented]`
                            // error message, let's display it as the label!
                            err.span_label(span, s);
                            if !matches!(leaf_trait_predicate.skip_binder().self_ty().kind(), ty::Param(_))
                                // When the self type is a type param We don't need to "the trait
                                // `std::marker::Sized` is not implemented for `T`" as we will point
                                // at the type param with a label to suggest constraining it.
                                && !self.tcx.is_diagnostic_item(sym::FromResidual, leaf_trait_predicate.def_id())
                            // Don't say "the trait `FromResidual<Option<!>>` is
                            // not implemented for `Result<T, E>`".
                            {
                                // We do this just so that the JSON output's `help` position is the
                                // right one and not `file.rs:1:1`. The render is the same.
                                if ty_span == DUMMY_SP {
                                    err.help(explanation);
                                } else {
                                    err.span_help(ty_span, explanation);
                                }
                            }
                        } else if let Some(custom_explanation) = safe_transmute_explanation {
                            err.span_label(span, custom_explanation);
                        } else if (explanation.len() > self.tcx.sess.diagnostic_width()
                            || ty_span != DUMMY_SP)
                            && !noted_missing_impl
                        {
                            // Really long types don't look good as span labels, instead move it
                            // to a `help`.
                            err.span_label(span, "unsatisfied trait bound");

                            // We do this just so that the JSON output's `help` position is the
                            // right one and not `file.rs:1:1`. The render is the same.
                            if ty_span == DUMMY_SP {
                                err.help(explanation);
                            } else {
                                err.span_help(ty_span, explanation);
                            }
                        } else {
                            err.span_label(span, explanation);
                        }

                        if let ObligationCauseCode::Coercion { source, target } =
                            *obligation.cause.code().peel_derives()
                        {
                            if self.tcx.is_lang_item(leaf_trait_predicate.def_id(), LangItem::Sized)
                            {
                                self.suggest_borrowing_for_object_cast(
                                    &mut err,
                                    root_obligation,
                                    source,
                                    target,
                                );
                            }
                        }

                        if let Some((msg, span)) = type_def {
                            err.span_label(span, msg);
                        }
                        // `#[rustc_on_unimplemented]` notes for derivable traits (e.g. `Debug`'s
                        // "add `#[derive(Debug)]` to `X` or manually `impl Debug for X`") duplicate
                        // the `consider annotating X with #[derive(..)]` suggestion that
                        // `suggest_derive` emits below, so skip them when that suggestion will be
                        // shown. We keep the note otherwise (e.g. when a field isn't `Debug`, so
                        // the derive can't be suggested) to avoid leaving the diagnostic without
                        // actionable guidance.
                        let derive_suggestion_will_be_shown = main_trait_predicate
                            == leaf_trait_predicate
                            && self.can_suggest_derive(&obligation, leaf_trait_predicate);
                        if !derive_suggestion_will_be_shown {
                            for note in notes {
                                // If it has a custom `#[rustc_on_unimplemented]` note, let's display
                                // it.
                                err.note(note);
                            }
                        }
                        if let Some(s) = parent_label {
                            let body = obligation.cause.body_def_id;
                            err.span_label(tcx.def_span(body), s);
                        }

                        self.suggest_floating_point_literal(
                            &obligation,
                            &mut err,
                            leaf_trait_predicate,
                        );
                        self.suggest_dereferencing_index(
                            &obligation,
                            &mut err,
                            leaf_trait_predicate,
                        );
                        suggested |=
                            self.suggest_dereferences(&obligation, &mut err, leaf_trait_predicate)
                                || self.suggest_remove_reference(
                                    &obligation,
                                    &mut err,
                                    leaf_trait_predicate,
                                );

                        suggested |=
                            self.suggest_fn_call(&obligation, &mut err, leaf_trait_predicate);
                        suggested |= self.suggest_cast_to_fn_pointer(
                            &obligation,
                            &mut err,
                            leaf_trait_predicate,
                            main_trait_predicate,
                            span,
                        );

                        suggested |= self.suggest_semicolon_removal(
                            &obligation,
                            &mut err,
                            span,
                            leaf_trait_predicate,
                        );
                        self.note_different_trait_with_same_name(
                            &mut err,
                            &obligation,
                            leaf_trait_predicate,
                        );
                        self.note_adt_version_mismatch(&mut err, leaf_trait_predicate);
                        self.suggest_remove_await(&obligation, &mut err);
                        self.suggest_derive(&obligation, &mut err, leaf_trait_predicate);

                        if tcx.is_lang_item(leaf_trait_predicate.def_id(), LangItem::Try) {
                            self.suggest_await_before_try(
                                &mut err,
                                &obligation,
                                leaf_trait_predicate,
                                span,
                            );
                        }

                        if self.suggest_add_clone_to_arg(
                            &obligation,
                            &mut err,
                            leaf_trait_predicate,
                        ) {
                            return err.emit_err();
                        }

                        if self.suggest_impl_trait(&mut err, &obligation, leaf_trait_predicate) {
                            return err.emit_err();
                        }

                        if is_unsize {
                            // If the obligation failed due to a missing implementation of the
                            // `Unsize` trait, give a pointer to why that might be the case
                            err.note(
                                "all implementations of `Unsize` are provided \
                                automatically by the compiler, see \
                                <https://doc.rust-lang.org/stable/std/marker/trait.Unsize.html> \
                                for more information",
                            );
                        }

                        let is_fn_trait = tcx.is_fn_trait(leaf_trait_predicate.def_id());
                        let is_target_feature_fn = if let ty::FnDef(def_id, _) =
                            leaf_trait_predicate.skip_binder().self_ty().kind()
                        {
                            !self.tcx.codegen_fn_attrs(def_id).target_features.is_empty()
                        } else {
                            false
                        };
                        if is_fn_trait && is_target_feature_fn {
                            err.note(
                                "`#[target_feature(..)]` functions do not implement the `Fn` traits",
                            );
                            err.note(
                                "try casting the function to a `fn` pointer or wrapping it in a closure",
                            );
                        }

                        self.note_field_shadowed_by_private_candidate_in_cause(
                            &mut err,
                            &obligation.cause,
                            obligation.param_env,
                        );
                        self.try_to_add_help_message(
                            &root_obligation,
                            &obligation,
                            leaf_trait_predicate,
                            &mut err,
                            span,
                            is_fn_trait,
                            suggested,
                        );

                        // Changing mutability doesn't make a difference to whether we have
                        // an `Unsize` impl (Fixes ICE in #71036)
                        if !is_unsize {
                            self.suggest_change_mut(&obligation, &mut err, leaf_trait_predicate);
                        }

                        // If this error is due to `!: Trait` not implemented but `(): Trait` is
                        // implemented, and fallback has occurred, then it could be due to a
                        // variable that used to fallback to `()` now falling back to `!`. Issue a
                        // note informing about the change in behaviour.
                        if leaf_trait_predicate.skip_binder().self_ty().is_never()
                            && self.diverging_fallback_has_occurred
                        {
                            let predicate = leaf_trait_predicate.map_bound(|trait_pred| {
                                trait_pred.with_replaced_self_ty(self.tcx, tcx.types.unit)
                            });
                            let unit_obligation = obligation.with(tcx, predicate);
                            if self.predicate_may_hold(&unit_obligation) {
                                err.note(
                                    "this error might have been caused by changes to \
                                    Rust's type-inference algorithm (see issue #148922 \
                                    <https://github.com/rust-lang/rust/issues/148922> \
                                    for more information)",
                                );
                                err.help(
                                    "you might have intended to use the type `()` here instead",
                                );
                            }
                        }

                        self.explain_hrtb_projection(
                            &mut err,
                            leaf_trait_predicate,
                            obligation.param_env,
                            &obligation.cause,
                        );
                        self.suggest_desugaring_async_fn_in_trait(&mut err, main_trait_predicate);

                        // Return early if the trait is Debug or Display and the invocation
                        // originates within a standard library macro, because the output
                        // is otherwise overwhelming and unhelpful (see #85844 for an
                        // example).

                        let in_std_macro =
                            match obligation.cause.span.ctxt().outer_expn_data().macro_def_id {
                                Some(macro_def_id) => {
                                    let crate_name = tcx.crate_name(macro_def_id.krate);
                                    STDLIB_STABLE_CRATES.contains(&crate_name)
                                }
                                None => false,
                            };

                        if in_std_macro
                            && matches!(
                                self.tcx.get_diagnostic_name(leaf_trait_predicate.def_id()),
                                Some(sym::Debug | sym::Display)
                            )
                        {
                            return err.emit_err();
                        }

                        err
                    }

                    ty::PredicateKind::Clause(ty::ClauseKind::HostEffect(clause)) => self
                        .report_host_effect_error(
                            bound_predicate.rebind(clause),
                            &obligation,
                            span,
                        ),

                    ty::PredicateKind::Subtype(predicate) => {
                        // Errors for Subtype predicates show up as
                        // `FulfillmentErrorCode::SubtypeError`,
                        // not selection error.
                        span_bug!(span, "subtype requirement gave wrong error: `{:?}`", predicate)
                    }

                    ty::PredicateKind::Coerce(predicate) => {
                        // Errors for Coerce predicates show up as
                        // `FulfillmentErrorCode::SubtypeError`,
                        // not selection error.
                        span_bug!(span, "coerce requirement gave wrong error: `{:?}`", predicate)
                    }

                    ty::PredicateKind::Clause(ty::ClauseKind::TypeOutlives(..))
                        if self.next_trait_solver() =>
                    {
                        // We normalize `TypeOutlives` in the next solver, which is fallible
                        return self.dcx().span_delayed_bug(
                            span,
                            "type outlives claues errored outside borrowck without any other error",
                        );
                    }
                    ty::PredicateKind::Clause(ty::ClauseKind::RegionOutlives(..))
                    | ty::PredicateKind::Clause(ty::ClauseKind::TypeOutlives(..)) => {
                        span_bug!(
                            span,
                            "outlives clauses should not error outside borrowck. obligation: `{:?}`",
                            obligation
                        )
                    }

                    ty::PredicateKind::Clause(ty::ClauseKind::Projection(..)) => {
                        span_bug!(
                            span,
                            "projection clauses should be implied from elsewhere. obligation: `{:?}`",
                            obligation
                        )
                    }

                    ty::PredicateKind::DynCompatible(trait_def_id) => {
                        let violations = self.tcx.dyn_compatibility_violations(trait_def_id);
                        let mut err = report_dyn_incompatibility(
                            self.tcx,
                            span,
                            None,
                            trait_def_id,
                            violations,
                        );
                        if let hir::Node::Item(item) =
                            self.tcx.hir_node_by_def_id(obligation.cause.body_def_id)
                            && let hir::ItemKind::Impl(impl_) = item.kind
                            && let None = impl_.of_trait
                            && let hir::TyKind::TraitObject(_, tagged_ptr) = impl_.self_ty.kind
                            && let TraitObjectSyntax::None = tagged_ptr.tag()
                            && impl_.self_ty.span.edition().at_least_rust_2021()
                        {
                            // Silence the dyn-compatibility error in favor of the missing dyn on
                            // self type error. #131051.
                            err.downgrade_to_delayed_bug();
                        }
                        err
                    }

                    ty::PredicateKind::Clause(ty::ClauseKind::WellFormed(ty)) => {
                        let ty = self.deeply_resolve_ignoring_regions(ty);
                        if self.next_trait_solver() {
                            if let Err(guar) = ty.error_reported() {
                                return guar;
                            }

                            // the type itself may be ill-formed, this reports it
                            if let Err(wf::IllFormed { reported: Some(guar) }) =
                                wf::unnormalized_obligations(
                                    self.infcx,
                                    obligation.param_env,
                                    ty,
                                    span,
                                    obligation.cause.body_def_id,
                                )
                            {
                                return guar;
                            }

                            // FIXME: we'll need a better message which takes into account
                            // which bounds actually failed to hold.
                            self.dcx().struct_span_err(
                                span,
                                format!("the type `{ty}` is not well-formed"),
                            )
                        } else {
                            // WF predicates cannot themselves make
                            // errors. They can only block due to
                            // ambiguity; otherwise, they always
                            // degenerate into other obligations
                            // (which may fail).
                            span_bug!(span, "WF predicate not satisfied for {:?}", ty);
                        }
                    }

                    // Errors for `ConstEvaluatable`, `ConstEquate` predicates show up as
                    // `SelectionError::ConstEvalFailure`, not `Unimplemented`.
                    // Ambiguous predicates should never error.
                    // We never return `Err` when proving `UnstableFeature` goal.
                    ty::PredicateKind::Clause(ty::ClauseKind::ConstEvaluatable(..))
                    | ty::PredicateKind::ConstEquate { .. }
                    | ty::PredicateKind::Ambiguous
                    | ty::PredicateKind::Clause(ty::ClauseKind::UnstableFeature { .. })
                    | ty::PredicateKind::SelectAssocCandidate { .. }
                    | ty::PredicateKind::Clause(ty::ClauseKind::ConstArgHasType { .. })
                    | ty::PredicateKind::Clause(ty::ClauseKind::CompressedTrait(..)) => {
                        span_bug!(
                            span,
                            "Unexpected `Predicate` for `SelectionError`: `{:?}`",
                            obligation
                        )
                    }
                }
            }

            SelectionError::SignatureMismatch(SignatureMismatchData {
                found_trait_ref,
                expected_trait_ref,
                terr: terr @ TypeError::CyclicTy(_),
            }) => self.report_cyclic_signature_error(
                &obligation,
                found_trait_ref,
                expected_trait_ref,
                terr,
            ),
            SelectionError::SignatureMismatch(SignatureMismatchData {
                found_trait_ref,
                expected_trait_ref,
                terr: _,
            }) => {
                match self.report_signature_mismatch_error(
                    &obligation,
                    span,
                    found_trait_ref,
                    expected_trait_ref,
                ) {
                    Ok(err) => err,
                    Err(guar) => return guar,
                }
            }

            SelectionError::TraitDynIncompatible(did) => {
                let violations = self.tcx.dyn_compatibility_violations(did);
                report_dyn_incompatibility(self.tcx, span, None, did, violations)
            }

            SelectionError::NotConstEvaluatable(NotConstEvaluatable::MentionsInfer) => {
                bug!(
                    "MentionsInfer should have been handled in `traits/fulfill.rs` or `traits/select/mod.rs`"
                )
            }
            SelectionError::NotConstEvaluatable(NotConstEvaluatable::MentionsParam) => {
                match self.report_not_const_evaluatable_error(&obligation, span) {
                    Ok(err) => err,
                    Err(guar) => return guar,
                }
            }

            // Already reported in the query.
            SelectionError::NotConstEvaluatable(NotConstEvaluatable::Error(guar))
            | SelectionError::Overflow(OverflowError::Error(guar)) => {
                self.set_tainted_by_errors(guar);
                return guar;
            }

            SelectionError::Overflow(_) => {
                bug!("overflow should be handled before the `report_selection_error` path");
            }

            SelectionError::ConstArgHasWrongType { ct, ct_ty, expected_ty } => {
                let expected_ty_str = self.tcx.short_string(expected_ty, &mut long_ty_file);
                let ct_str = self.tcx.short_string(ct, &mut long_ty_file);
                let mut diag_span = span;
                let mut is_array_len = false;
                if let ObligationCauseCode::ArrayLen(_, span) = obligation.cause.code() {
                    let mut finder = FindExprBySpan::new(*span, self.tcx);
                    match self.infcx.tcx.hir_node_by_def_id(obligation.cause.body_def_id) {
                        hir::Node::Item(item) => finder.visit_item(item),
                        hir::Node::ImplItem(item) => finder.visit_impl_item(item),
                        hir::Node::TraitItem(item) => finder.visit_trait_item(item),
                        _ => {}
                    }
                    if let Some(arr_ty) = finder.ty_result
                        && let hir::TyKind::Array(_, len) = arr_ty.kind
                    {
                        diag_span = len.span;
                        is_array_len = true;
                    } else if let Some(arr) = finder.result
                        && let hir::ExprKind::Repeat(_, len) = arr.kind
                    {
                        diag_span = len.span;
                        is_array_len = true;
                    }
                }
                let mut diag = self.dcx().struct_span_err(
                    diag_span,
                    format!("the constant `{ct_str}` is not of type `{expected_ty_str}`"),
                );
                diag.long_ty_path = long_ty_file;
                if let ConstKind::Param(param_const) = ct.kind() {
                    for param in self
                        .tcx
                        .generics_of(obligation.cause.body_def_id.to_def_id())
                        .own_params
                        .iter()
                    {
                        if let GenericParamDefKind::Const { .. } = param.kind
                            && param.index == param_const.index
                            && param.name == param_const.name
                        {
                            let span = self.tcx.def_span(param.def_id);
                            diag.span_label(span, format!("`{}` defined here", param.name));
                        }
                    }
                }

                if is_array_len {
                    let ty = self.tcx.short_string(ct_ty, &mut diag.long_ty_path);
                    diag.span_label(
                        diag_span,
                        format!("array length expected `{expected_ty_str}`, found `{ty}`"),
                    );
                } else {
                    self.note_type_err(
                        &mut diag,
                        &obligation.cause,
                        None,
                        None,
                        TypeError::Sorts(ty::error::ExpectedFound::new(expected_ty, ct_ty)),
                        false,
                        None,
                    );
                }
                diag
            }
        };

        self.note_obligation_cause(&mut err, &obligation);
        self.silence_redundant_cause(&mut err, &obligation, &root_obligation);
        err.emit_err()
    }
}

impl<'a, 'tcx> TypeErrCtxt<'a, 'tcx> {
    pub(super) fn apply_do_not_recommend(
        &self,
        obligation: &mut PredicateObligation<'tcx>,
        root_obligation: &PredicateObligation<'tcx>,
    ) -> bool {
        let mut base_cause = obligation.cause.code().clone();
        let mut applied_do_not_recommend = false;
        loop {
            if let ObligationCauseCode::ImplDerived(ref c) = base_cause {
                if self.tcx.do_not_recommend_impl(c.impl_or_alias_def_id) {
                    let code = (*c.derived.parent_code).clone();
                    // Keep more precise spans that still point within the parent obligation,
                    // but do not let hidden impl details move the span outside of it.
                    if code == *root_obligation.cause.code()
                        && root_obligation.cause.span.ctxt() == obligation.cause.span.ctxt()
                        && !root_obligation.cause.span.contains(obligation.cause.span)
                    {
                        obligation.cause.span = root_obligation.cause.span;
                    }
                    obligation.cause.map_code(|_| code);
                    obligation.predicate = c.derived.parent_trait_pred.upcast(self.tcx);
                    applied_do_not_recommend = true;
                }
            }
            if let Some(parent_cause) = base_cause.parent() {
                base_cause = parent_cause.clone();
            } else {
                break;
            }
        }

        applied_do_not_recommend
    }

    fn report_host_effect_error(
        &self,
        clause: ty::Binder<'tcx, ty::HostEffectClause<'tcx>>,
        main_obligation: &PredicateObligation<'tcx>,
        span: Span,
    ) -> Diag<'a> {
        // FIXME(const_trait_impl): We should recompute the clause with `[const]`
        // if it's `const`, and if it holds, explain that this bound only
        // *conditionally* holds.
        let trait_ref = clause.map_bound(|clause| ty::TraitClause {
            trait_ref: clause.trait_ref,
            polarity: ty::ClausePolarity::Positive,
        });
        let mut file = None;

        let err_msg = self.get_standard_error_message(
            trait_ref,
            Some(clause.constness()),
            String::new(),
            &mut file,
        );
        let mut diag = struct_span_code_err!(self.dcx(), span, E0277, "{}", err_msg);
        *diag.long_ty_path() = file;
        let obligation = Obligation::new(
            self.tcx,
            ObligationCause::dummy(),
            main_obligation.param_env,
            trait_ref,
        );
        if !self.predicate_may_hold(&obligation) {
            diag.downgrade_to_delayed_bug();
        }

        if let Ok(Some(ImplSource::UserDefined(impl_data))) =
            SelectionContext::new(self).poly_select(&obligation.with(self.tcx, trait_ref))
        {
            let impl_did = impl_data.impl_def_id;
            let trait_did = trait_ref.def_id();
            let impl_span = self.tcx.def_span(impl_did);
            let trait_name = self.tcx.item_name(trait_did);

            if self.tcx.is_const_trait(trait_did) && !self.tcx.is_const_trait_impl(impl_did) {
                if !impl_did.is_local() {
                    diag.span_note(
                        impl_span,
                        format!("trait `{trait_name}` is implemented but not `const`"),
                    );
                }

                if let Some(command) =
                    find_attr!(self.tcx, impl_did, OnConst {directive, ..} => directive.as_deref())
                        .flatten()
                {
                    let (_, mut format_args) = self.on_unimplemented_components(
                        trait_ref,
                        main_obligation,
                        diag.long_ty_path(),
                        false,
                    );
                    if let ty::Adt(def, args) = trait_ref.self_ty().skip_binder().kind() {
                        for param in self.tcx.generics_of(def.did()).own_params.iter() {
                            match param.kind {
                                GenericParamDefKind::Type { .. }
                                | GenericParamDefKind::Const { .. } => {
                                    format_args
                                        .generic_args
                                        .push((param.name, args[param.index as usize].to_string()));
                                }
                                _ => continue,
                            }
                        }
                    }
                    let CustomDiagnostic { message, label, notes, parent_label: _ } =
                        command.eval(None, &format_args);

                    if let Some(message) = message {
                        diag.primary_message(message);
                    }
                    if let Some(label) = label {
                        diag.span_label(span, label);
                    }
                    for note in notes {
                        diag.note(note);
                    }
                } else if let Some(impl_did) = impl_did.as_local()
                    && let item = self.tcx.hir_expect_item(impl_did)
                    && let hir::ItemKind::Impl(impl_) = item.kind
                    && impl_.of_trait.is_some()
                {
                    // trait is const, impl is local and not const
                    diag.span_suggestion_verbose(
                        item.span.shrink_to_lo(),
                        format!("make the `impl` of trait `{trait_name}` `const`"),
                        "const ".to_string(),
                        Applicability::MaybeIncorrect,
                    );
                }
            }
        } else if let ty::Param(param) = trait_ref.self_ty().skip_binder().kind()
            && let Some(generics) =
                self.tcx.hir_node_by_def_id(main_obligation.cause.body_def_id).generics()
        {
            let constraint = ty::print::with_no_trimmed_paths!(format!(
                "[const] {}",
                trait_ref.map_bound(|tr| tr.trait_ref).print_trait_sugared(),
            ));
            ty::suggest_constraining_type_param(
                self.tcx,
                generics,
                &mut diag,
                param.name.as_str(),
                &constraint,
                Some(trait_ref.def_id()),
                None,
            );
        }
        diag
    }

    fn emit_specialized_closure_kind_error(
        &self,
        obligation: &PredicateObligation<'tcx>,
        mut trait_pred: ty::PolyTraitClause<'tcx>,
    ) -> Option<ErrorGuaranteed> {
        // If we end up on an `AsyncFnKindHelper` goal, try to unwrap the parent
        // `AsyncFn*` goal.
        if self.tcx.is_lang_item(trait_pred.def_id(), LangItem::AsyncFnKindHelper) {
            let mut code = obligation.cause.code();
            // Unwrap a `FunctionArg` cause, which has been refined from a derived obligation.
            if let ObligationCauseCode::FunctionArg { parent_code, .. } = code {
                code = &**parent_code;
            }
            // If we have a derived obligation, then the parent will be a `AsyncFn*` goal.
            if let Some((_, Some(parent))) = code.parent_with_predicate() {
                trait_pred = parent;
            }
        }

        let original_self_ty = trait_pred.self_ty().skip_binder();
        let peeled_self_ty = original_self_ty.peel_refs();

        let is_ref_to_closure = matches!(original_self_ty.kind(), ty::Ref(..))
            && matches!(peeled_self_ty.kind(), ty::Closure(..));

        let self_ty = if is_ref_to_closure { peeled_self_ty } else { original_self_ty };

        let (asyncness, expected_kind) =
            self.tcx.maybe_async_fn_trait_kind_from_def_id(trait_pred.def_id())?;

        let trait_prefix = asyncness.as_trait_prefix_str();

        let (closure_def_id, found_args, has_self_borrows) = match self_ty.kind() {
            ty::Closure(def_id, args) => {
                (def_id, args.as_closure().sig().map_bound(|sig| sig.inputs()[0]), false)
            }
            ty::CoroutineClosure(def_id, args) => (
                def_id,
                args.as_coroutine_closure()
                    .coroutine_closure_sig()
                    .map_bound(|sig| sig.tupled_inputs_ty),
                !args.as_coroutine_closure().tupled_upvars_ty().is_ty_var()
                    && args.as_coroutine_closure().has_self_borrows(),
            ),
            _ => return None,
        };

        let expected_args = trait_pred.map_bound(|trait_pred| trait_pred.trait_ref.args.type_at(1));

        // Verify that the arguments are compatible. If the signature is
        // mismatched, then we have a totally different error to report.
        if self.enter_forall(found_args, |found_args| {
            self.enter_forall(expected_args, |expected_args| {
                !self.can_eq(obligation.param_env, expected_args, found_args)
            })
        }) {
            return None;
        }

        let mut found_kind = self.closure_kind(self_ty);
        let mut kind_origin = None;

        if found_kind.is_none()
            && is_ref_to_closure
            && !asyncness.is_async()
            && let Some(local_def_id) = closure_def_id.as_local()
            && let Some((inferred_kind, origin)) = (self.infer_closure_kind)(local_def_id)
        {
            found_kind = Some(inferred_kind);
            kind_origin = origin;
        }

        let (_, root_trait_pred) = obligation.cause.code().peel_derives_with_predicate();
        let root_expected = root_trait_pred
            .and_then(|pred| self.tcx.maybe_async_fn_trait_kind_from_def_id(pred.def_id()));

        // Prevent confusing errors when `&FnOnce` was provided when `FnOnce` was expected
        // in function arguments
        if let ty::ClosureKind::Fn | ty::ClosureKind::FnMut = expected_kind
            && let Some(ty::ClosureKind::FnOnce) = found_kind
            && let Some((root_asyncness, ty::ClosureKind::FnOnce)) = root_expected
            && let ObligationCauseCode::FunctionArg { arg_hir_id, .. } = obligation.cause.code()
            && let arg = self.tcx.hir_expect_expr(*arg_hir_id)
            && asyncness == root_asyncness
        {
            let mut err = self.report_ref_to_fn_once_error(
                closure_def_id,
                trait_prefix,
                kind_origin,
                arg.span,
            );

            self.suggest_remove_ref_for_closure(&mut err, obligation);
            self.note_obligation_cause(&mut err, obligation);
            return Some(err.emit_err());
        }

        if let Some(found_kind) = found_kind
            && !found_kind.extends(expected_kind)
        {
            let mut err = self.report_closure_error(
                &obligation,
                closure_def_id,
                found_kind,
                expected_kind,
                trait_prefix,
                kind_origin,
            );

            self.suggest_change_mut_ref_for_closure(&mut err, obligation);
            self.note_obligation_cause(&mut err, &obligation);
            return Some(err.emit_err());
        }

        // If the closure has captures, then perhaps the reason that the trait
        // is unimplemented is because async closures don't implement `Fn`/`FnMut`
        // if they have captures.
        if has_self_borrows && expected_kind != ty::ClosureKind::FnOnce {
            let coro_kind = match self
                .tcx
                .coroutine_kind(self.tcx.coroutine_for_closure(closure_def_id))
                .unwrap()
            {
                rustc_hir::CoroutineKind::Desugared(desugaring, _) => desugaring.to_string(),
                coro => coro.to_string(),
            };
            let mut err = self.dcx().create_err(CoroClosureNotFn {
                span: self.tcx.def_span(closure_def_id),
                kind: expected_kind.as_str(),
                coro_kind,
            });
            self.note_obligation_cause(&mut err, &obligation);
            return Some(err.emit_err());
        }

        None
    }

    fn fn_arg_obligation(
        &self,
        obligation: &PredicateObligation<'tcx>,
    ) -> Result<(), ErrorGuaranteed> {
        if let ObligationCauseCode::FunctionArg { arg_hir_id, .. } = obligation.cause.code()
            && let Node::Expr(arg) = self.tcx.hir_node(*arg_hir_id)
            && let arg = arg.peel_borrows()
            && let hir::ExprKind::Path(hir::QPath::Resolved(
                None,
                hir::Path { res: hir::def::Res::Local(hir_id), .. },
            )) = arg.kind
            && let Node::Pat(pat) = self.tcx.hir_node(*hir_id)
            && let Some((preds, guar)) = self.reported_trait_errors.borrow().get(&pat.span)
            && preds.contains(&obligation.as_goal())
        {
            return Err(*guar);
        }
        Ok(())
    }

    fn detect_negative_literal(
        &self,
        obligation: &PredicateObligation<'tcx>,
        trait_pred: ty::PolyTraitClause<'tcx>,
        err: &mut Diag<'_>,
    ) -> bool {
        if let ObligationCauseCode::UnOp { hir_id, .. } = obligation.cause.code()
            && let hir::Node::Expr(expr) = self.tcx.hir_node(*hir_id)
            && let hir::ExprKind::Unary(hir::UnOp::Neg, inner) = expr.kind
            && let hir::ExprKind::Lit(lit) = inner.kind
            && let LitKind::Int(_, LitIntType::Unsuffixed) = lit.node
        {
            err.span_suggestion_verbose(
                lit.span.shrink_to_hi(),
                "consider specifying an integer type that can be negative",
                match trait_pred.skip_binder().self_ty().kind() {
                    ty::Uint(ty::UintTy::Usize) => "isize",
                    ty::Uint(ty::UintTy::U8) => "i8",
                    ty::Uint(ty::UintTy::U16) => "i16",
                    ty::Uint(ty::UintTy::U32) => "i32",
                    ty::Uint(ty::UintTy::U64) => "i64",
                    ty::Uint(ty::UintTy::U128) => "i128",
                    _ => "i64",
                }
                .to_string(),
                Applicability::MaybeIncorrect,
            );
            return true;
        }
        false
    }

    /// When the `E` of the resulting `Result<T, E>` in an expression `foo().bar().baz()?`,
    /// identify those method chain sub-expressions that could or could not have been annotated
    /// with `?`.
    fn try_conversion_context(
        &self,
        obligation: &PredicateObligation<'tcx>,
        trait_pred: ty::PolyTraitClause<'tcx>,
        err: &mut Diag<'_>,
    ) -> (bool, bool) {
        let span = obligation.cause.span;
        /// Look for the (direct) sub-expr of `?`, and return it if it's a `.` method call.
        struct FindMethodSubexprOfTry {
            search_span: Span,
        }
        impl<'v> Visitor<'v> for FindMethodSubexprOfTry {
            type Result = ControlFlow<&'v hir::Expr<'v>>;
            fn visit_expr(&mut self, ex: &'v hir::Expr<'v>) -> Self::Result {
                if let hir::ExprKind::Match(expr, _arms, hir::MatchSource::TryDesugar(_)) = ex.kind
                    && ex.span.with_lo(ex.span.hi() - BytePos(1)).lo_hi()
                        == self.search_span.lo_hi()
                    && let hir::ExprKind::Call(_, [expr, ..]) = expr.kind
                {
                    ControlFlow::Break(expr)
                } else {
                    hir::intravisit::walk_expr(self, ex)
                }
            }
        }
        let hir_id = self.tcx.local_def_id_to_hir_id(obligation.cause.body_def_id);
        let Some(body_id) = self.tcx.hir_node(hir_id).body_id() else { return (false, false) };
        let ControlFlow::Break(expr) =
            (FindMethodSubexprOfTry { search_span: span }).visit_body(self.tcx.hir_body(body_id))
        else {
            return (false, false);
        };
        let Some(typeck) = &self.typeck_results else {
            return (false, false);
        };
        let ObligationCauseCode::QuestionMark = obligation.cause.code().peel_derives() else {
            return (false, false);
        };
        let Some(self_ty) = trait_pred.self_ty().no_bound_vars() else {
            return (false, false);
        };
        let found_ty = trait_pred.skip_binder().trait_ref.args.get(1).and_then(|a| a.as_type());
        let noted_missing_impl =
            self.note_missing_impl_for_question_mark(err, self_ty, found_ty, trait_pred);

        let mut prev_ty = self.deeply_resolve_ignoring_regions(
            typeck.expr_ty_adjusted_opt(expr).unwrap_or(Ty::new_misc_error(self.tcx)),
        );

        // We always look at the `E` type, because that's the only one affected by `?`. If the
        // incorrect `Result<T, E>` is because of the `T`, we'll get an E0308 on the whole
        // expression, after the `?` has "unwrapped" the `T`.
        let get_e_type = |prev_ty: Ty<'tcx>| -> Option<Ty<'tcx>> {
            let ty::Adt(def, args) = prev_ty.kind() else {
                return None;
            };
            let Some(arg) = args.get(1) else {
                return None;
            };
            if !self.tcx.is_diagnostic_item(sym::Result, def.did()) {
                return None;
            }
            arg.as_type()
        };

        let mut suggested = false;
        let mut chain = vec![];

        // The following logic is similar to `point_at_chain`, but that's focused on associated types
        let mut expr = expr;
        while let hir::ExprKind::MethodCall(path_segment, rcvr_expr, args, span) = expr.kind {
            // Point at every method call in the chain with the `Result` type.
            // let foo = bar.iter().map(mapper)?;
            //               ------ -----------
            expr = rcvr_expr;
            chain.push((span, prev_ty));

            let next_ty = self.deeply_resolve_ignoring_regions(
                typeck.expr_ty_adjusted_opt(expr).unwrap_or(Ty::new_misc_error(self.tcx)),
            );

            let is_diagnostic_item = |symbol: Symbol, ty: Ty<'tcx>| {
                let ty::Adt(def, _) = ty.kind() else {
                    return false;
                };
                self.tcx.is_diagnostic_item(symbol, def.did())
            };
            // For each method in the chain, see if this is `Result::map_err` or
            // `Option::ok_or_else` and if it is, see if the closure passed to it has an incorrect
            // trailing `;`.
            if let Some(ty) = get_e_type(prev_ty)
                && let Some(found_ty) = found_ty
                // Ideally we would instead use `FnCtxt::lookup_method_for_diagnostic` for 100%
                // accurate check, but we are in the wrong stage to do that and looking for
                // `Result::map_err` by checking the Self type and the path segment is enough.
                // sym::ok_or_else
                && (
                    ( // Result::map_err
                        path_segment.ident.name == sym::map_err
                            && is_diagnostic_item(sym::Result, next_ty)
                    ) || ( // Option::ok_or_else
                        path_segment.ident.name == sym::ok_or_else
                            && is_diagnostic_item(sym::Option, next_ty)
                    )
                )
                // Found `Result<_, ()>?`
                && let ty::Tuple(tys) = found_ty.kind()
                && tys.is_empty()
                // The current method call returns `Result<_, ()>`
                && self.can_eq(obligation.param_env, ty, found_ty)
                // There's a single argument in the method call and it is a closure
                && let [arg] = args
                && let hir::ExprKind::Closure(closure) = arg.kind
                // The closure has a block for its body with no tail expression
                && let body = self.tcx.hir_body(closure.body)
                && let hir::ExprKind::Block(block, _) = body.value.kind
                && let None = block.expr
                // The last statement is of a type that can be converted to the return error type
                && let [.., stmt] = block.stmts
                && let hir::StmtKind::Semi(expr) = stmt.kind
                && let expr_ty = self.deeply_resolve_ignoring_regions(
                    typeck.expr_ty_adjusted_opt(expr)
                        .unwrap_or(Ty::new_misc_error(self.tcx)),
                )
                && self
                    .infcx
                    .type_implements_trait(
                        self.tcx.get_diagnostic_item(sym::From).unwrap(),
                        [self_ty, expr_ty],
                        obligation.param_env,
                    )
                    .must_apply_modulo_regions()
            {
                suggested = true;
                err.span_suggestion_label(
                    stmt.span.with_lo(expr.span.hi()),
                    "remove this semicolon",
                    String::new(),
                    Applicability::MachineApplicable,
                );
            }

            prev_ty = next_ty;

            if let hir::ExprKind::Path(hir::QPath::Resolved(None, path)) = expr.kind
                && let hir::Path { res: hir::def::Res::Local(hir_id), .. } = path
                && let hir::Node::Pat(binding) = self.tcx.hir_node(*hir_id)
            {
                let parent = self.tcx.parent_hir_node(binding.hir_id);
                // We've reached the root of the method call chain...
                if let hir::Node::LetStmt(local) = parent
                    && let Some(binding_expr) = local.init
                {
                    // ...and it is a binding. Get the binding creation and continue the chain.
                    expr = binding_expr;
                }
                if let hir::Node::Param(_param) = parent {
                    // ...and it is an fn argument.
                    break;
                }
            }
        }
        // `expr` is now the "root" expression of the method call chain, which can be any
        // expression kind, like a method call or a path. If this expression is `Result<T, E>` as
        // well, then we also point at it.
        prev_ty = self.deeply_resolve_ignoring_regions(
            typeck.expr_ty_adjusted_opt(expr).unwrap_or(Ty::new_misc_error(self.tcx)),
        );
        chain.push((expr.span, prev_ty));

        let mut prev = None;
        let mut iter = chain.into_iter().rev().peekable();
        while let Some((span, err_ty)) = iter.next() {
            let is_last = iter.peek().is_none();
            let err_ty = get_e_type(err_ty);
            let err_ty = match (err_ty, prev) {
                (Some(err_ty), Some(prev)) if !self.can_eq(obligation.param_env, err_ty, prev) => {
                    err_ty
                }
                (Some(err_ty), None) => err_ty,
                _ => {
                    prev = err_ty;
                    continue;
                }
            };

            let implements_from = self
                .infcx
                .type_implements_trait(
                    self.tcx.get_diagnostic_item(sym::From).unwrap(),
                    [self_ty, err_ty],
                    obligation.param_env,
                )
                .must_apply_modulo_regions();

            let err_ty_str = self.tcx.short_string(err_ty, err.long_ty_path());
            let label = if !implements_from && is_last {
                format!(
                    "this can't be annotated with `?` because it has type `Result<_, {err_ty_str}>`"
                )
            } else {
                format!("this has type `Result<_, {err_ty_str}>`")
            };

            if !suggested || !implements_from {
                err.span_label(span, label);
            }
            prev = Some(err_ty);
        }
        (suggested, noted_missing_impl)
    }

    fn note_missing_impl_for_question_mark(
        &self,
        err: &mut Diag<'_>,
        self_ty: Ty<'_>,
        found_ty: Option<Ty<'_>>,
        trait_pred: ty::PolyTraitClause<'tcx>,
    ) -> bool {
        match (self_ty.kind(), found_ty) {
            (ty::Adt(def, _), Some(ty))
                if let ty::Adt(found, _) = ty.kind()
                    && def.did().is_local()
                    && found.did().is_local() =>
            {
                err.span_note(
                    self.tcx.def_span(def.did()),
                    format!("`{self_ty}` needs to implement `From<{ty}>`"),
                );
            }
            (ty::Adt(def, _), None) if def.did().is_local() => {
                let trait_path = self.tcx.short_string(
                    trait_pred.skip_binder().trait_ref.print_only_trait_path(),
                    err.long_ty_path(),
                );
                err.span_note(
                    self.tcx.def_span(def.did()),
                    format!("`{self_ty}` needs to implement `{trait_path}`"),
                );
            }
            (ty::Adt(def, _), Some(ty)) if def.did().is_local() => {
                err.span_note(
                    self.tcx.def_span(def.did()),
                    format!("`{self_ty}` needs to implement `From<{ty}>`"),
                );
            }
            (_, Some(ty))
                if let ty::Adt(def, _) = ty.kind()
                    && def.did().is_local() =>
            {
                err.span_note(
                    self.tcx.def_span(def.did()),
                    format!("`{ty}` needs to implement `Into<{self_ty}>`"),
                );
            }
            _ => return false,
        }
        true
    }

    fn report_const_param_ty_error(
        &self,
        ty: Ty<'tcx>,
        span: Span,
        obligation: &PredicateObligation<'tcx>,
    ) -> Diag<'a> {
        let mut file = None;
        let ty_str = self.tcx.short_string(ty, &mut file);
        let mut diag = match ty.kind() {
            ty::Float(_) => {
                struct_span_code_err!(
                    self.dcx(),
                    span,
                    E0741,
                    "`{ty_str}` is forbidden as the type of a const generic parameter",
                )
            }
            ty::FnPtr(..) => {
                struct_span_code_err!(
                    self.dcx(),
                    span,
                    E0741,
                    "using function pointers as const generic parameters is forbidden",
                )
            }
            ty::RawPtr(_, _) => {
                struct_span_code_err!(
                    self.dcx(),
                    span,
                    E0741,
                    "using raw pointers as const generic parameters is forbidden",
                )
            }
            ty::Adt(def, _) => {
                // We should probably see if we're *allowed* to derive `ConstParamTy` on the type...
                let mut diag = struct_span_code_err!(
                    self.dcx(),
                    span,
                    E0741,
                    "`{ty_str}` must implement `ConstParamTy` to be used as the type of a const \
                     generic parameter",
                );
                // Only suggest derive if this isn't a derived obligation,
                // and the struct is local.
                if let Some(span) = self.tcx.hir_span_if_local(def.did())
                    && obligation.cause.code().parent().is_none()
                {
                    if ty.is_structural_eq_shallow(self.tcx) {
                        diag.span_suggestion_verbose(
                            span.shrink_to_lo(),
                            format!("add `#[derive(ConstParamTy)]` to the {}", def.descr()),
                            "#[derive(ConstParamTy)]\n",
                            Applicability::MachineApplicable,
                        );
                    } else {
                        // FIXME(adt_const_params): We should check there's not already an
                        // overlapping `Eq`/`PartialEq` impl.
                        diag.span_suggestion_verbose(
                            span.shrink_to_lo(),
                            format!(
                                "add `#[derive(ConstParamTy, PartialEq, Eq)]` to the {}",
                                def.descr()
                            ),
                            "#[derive(ConstParamTy, PartialEq, Eq)]\n",
                            Applicability::MachineApplicable,
                        );
                    }
                }
                diag
            }
            _ => {
                struct_span_code_err!(
                    self.dcx(),
                    span,
                    E0741,
                    "`{ty_str}` can't be used as a const parameter type",
                )
            }
        };
        diag.long_ty_path = file;

        let mut code = obligation.cause.code();
        let mut pred = obligation.predicate.as_trait_clause();
        while let Some((next_code, next_pred)) = code.parent_with_predicate() {
            if let Some(pred) = pred {
                self.enter_forall(pred, |pred| {
                    let ty = self.tcx.short_string(pred.self_ty(), diag.long_ty_path());
                    let trait_path = self
                        .tcx
                        .short_string(pred.print_modifiers_and_trait_path(), diag.long_ty_path());
                    diag.note(format!("`{ty}` must implement `{trait_path}`, but it does not"));
                })
            }
            code = next_code;
            pred = next_pred;
        }

        diag
    }
}

impl<'a, 'tcx> TypeErrCtxt<'a, 'tcx> {
    fn can_match_trait(
        &self,
        param_env: ty::ParamEnv<'tcx>,
        goal: ty::TraitClause<'tcx>,
        assumption: ty::PolyTraitClause<'tcx>,
    ) -> bool {
        // Fast path
        if goal.polarity != assumption.polarity() {
            return false;
        }

        let trait_assumption = self.instantiate_binder_with_fresh_vars(
            DUMMY_SP,
            infer::BoundRegionConversionTime::HigherRankedType,
            assumption,
        );

        self.can_eq(param_env, goal.trait_ref, trait_assumption.trait_ref)
    }

    fn can_match_host_effect(
        &self,
        param_env: ty::ParamEnv<'tcx>,
        goal: ty::HostEffectClause<'tcx>,
        assumption: ty::Binder<'tcx, ty::HostEffectClause<'tcx>>,
    ) -> bool {
        let assumption = self.instantiate_binder_with_fresh_vars(
            DUMMY_SP,
            infer::BoundRegionConversionTime::HigherRankedType,
            assumption,
        );

        assumption.constness.satisfies(goal.constness)
            && self.can_eq(param_env, goal.trait_ref, assumption.trait_ref)
    }

    fn as_host_effect_clause(
        predicate: ty::Predicate<'tcx>,
    ) -> Option<ty::Binder<'tcx, ty::HostEffectClause<'tcx>>> {
        predicate.as_clause().and_then(|clause| match clause.kind().skip_binder() {
            ty::ClauseKind::HostEffect(host_clause) => Some(clause.kind().rebind(host_clause)),
            _ => None,
        })
    }

    fn can_match_projection(
        &self,
        param_env: ty::ParamEnv<'tcx>,
        goal: ty::ProjectionClause<'tcx>,
        assumption: ty::PolyProjectionClause<'tcx>,
    ) -> bool {
        let assumption = self.instantiate_binder_with_fresh_vars(
            DUMMY_SP,
            infer::BoundRegionConversionTime::HigherRankedType,
            assumption,
        );

        self.can_eq(param_env, goal.projection_term, assumption.projection_term)
            && self.can_eq(param_env, goal.term, assumption.term)
    }

    // returns if `cond` not occurring implies that `error` does not occur - i.e., that
    // `error` occurring implies that `cond` occurs.
    #[instrument(level = "debug", skip(self), ret)]
    pub(super) fn error_implies(
        &self,
        cond: Goal<'tcx, ty::Predicate<'tcx>>,
        error: Goal<'tcx, ty::Predicate<'tcx>>,
    ) -> bool {
        if cond == error {
            return true;
        }

        // FIXME: We could be smarter about this, i.e. if cond's param-env is a
        // subset of error's param-env. This only matters when binders will carry
        // predicates though, and obviously only matters for error reporting.
        if cond.param_env != error.param_env {
            return false;
        }
        let param_env = error.param_env;

        if let Some(error) = error.predicate.as_trait_clause() {
            self.enter_forall(error, |error| {
                elaborate(self.tcx, std::iter::once(cond.predicate))
                    .filter_map(|implied| implied.as_trait_clause())
                    .any(|implied| self.can_match_trait(param_env, error, implied))
            })
        } else if let Some(error) = Self::as_host_effect_clause(error.predicate) {
            self.enter_forall(error, |error| {
                elaborate(self.tcx, std::iter::once(cond.predicate))
                    .filter_map(Self::as_host_effect_clause)
                    .any(|implied| self.can_match_host_effect(param_env, error, implied))
            })
        } else if let Some(error) = error.predicate.as_projection_clause() {
            self.enter_forall(error, |error| {
                elaborate(self.tcx, std::iter::once(cond.predicate))
                    .filter_map(|implied| implied.as_projection_clause())
                    .any(|implied| self.can_match_projection(param_env, error, implied))
            })
        } else {
            false
        }
    }

    /// Whether `error`, a projection goal, only failed because the trait goal it rests on
    /// did: `<T as Trait>::Assoc == U` cannot hold when `T: Trait` doesn't, so an error on
    /// the latter says everything the former would.
    pub(super) fn trait_error_implies_projection_error(
        &self,
        cond: Goal<'tcx, ty::Predicate<'tcx>>,
        error: Goal<'tcx, ty::Predicate<'tcx>>,
    ) -> bool {
        if cond.param_env != error.param_env {
            return false;
        }
        let Some(error) = error.predicate.as_projection_clause() else {
            return false;
        };

        self.enter_forall(error, |error| {
            if !error.projection_term.kind.is_trait_projection() {
                return false;
            }
            let trait_pred = ty::TraitClause {
                trait_ref: error.projection_term.trait_ref(self.tcx),
                polarity: ty::ClausePolarity::Positive,
            };
            // Elaborating is what pairs a failing `C: FnMut(..)` with the
            // `<C as FnOnce<..>>::Output` projection resting on it. A supertrait can hold
            // while `cond` fails though, so the projection is only covered if its own trait
            // goal is unproven too, otherwise it failed for its own reasons.
            elaborate(self.tcx, std::iter::once(cond.predicate))
                .filter_map(|implied| implied.as_trait_clause())
                .any(|implied| self.can_match_trait(cond.param_env, trait_pred, implied))
                && !self.predicate_must_hold_modulo_regions(&Obligation::new(
                    self.tcx,
                    ObligationCause::dummy(),
                    cond.param_env,
                    trait_pred,
                ))
        })
    }

    #[instrument(level = "debug", skip_all)]
    pub(super) fn report_projection_error(
        &self,
        obligation: &PredicateObligation<'tcx>,
        error: &MismatchedProjectionTypes<'tcx>,
    ) -> ErrorGuaranteed {
        let predicate = self.deeply_resolve_ignoring_regions(obligation.predicate);

        if let Err(e) = predicate.error_reported() {
            return e;
        }

        self.probe(|_| {
            // try to find the mismatched types to report the error with.
            //
            // this can fail if the problem was higher-ranked, in which
            // cause I have no idea for a good error message.
            let bound_predicate = predicate.kind();
            let (values, err) = match bound_predicate.skip_binder() {
                ty::PredicateKind::Clause(ty::ClauseKind::Projection(data)) => {
                    let ocx = ObligationCtxt::new(self);

                    let data = self.instantiate_binder_with_fresh_vars(
                        obligation.cause.span,
                        infer::BoundRegionConversionTime::HigherRankedType,
                        bound_predicate.rebind(data),
                    );
                    let unnormalized_term = data.projection_term.to_term(self.tcx, ty::IsRigid::No);
                    let normalized_term = ocx.normalize(
                        &obligation.cause,
                        obligation.param_env,
                        Unnormalized::new_wip(unnormalized_term),
                    );

                    // constrain inference variables a bit more to nested obligations from normalize so
                    // we can have more helpful errors.
                    //
                    // we intentionally drop errors from normalization here,
                    // since the normalization is just done to improve the error message.
                    let _ = ocx.try_evaluate_obligations();

                    if let Err(new_err) =
                        ocx.eq(&obligation.cause, obligation.param_env, data.term, normalized_term)
                    {
                        (
                            Some((
                                data.projection_term,
                                self.deeply_resolve_ignoring_regions(normalized_term),
                                data.term,
                            )),
                            new_err,
                        )
                    } else {
                        (None, error.err)
                    }
                }
                _ => (None, error.err),
            };

            let mut file = None;
            let (msg, mut span, mut closure_span) = values
                .and_then(|(predicate, normalized_term, expected_term)| {
                    self.maybe_detailed_projection_msg(
                        obligation.cause.span,
                        predicate,
                        normalized_term,
                        expected_term,
                        &mut file,
                    )
                })
                .unwrap_or_else(|| {
                    (
                        with_forced_trimmed_paths!(format!(
                            "type mismatch resolving `{}`",
                            self.tcx.short_string(
                                self.deeply_resolve_ignoring_regions(predicate),
                                &mut file
                            ),
                        )),
                        obligation.cause.span,
                        None,
                    )
                });

            // When the obligation comes from a closure arg and the projection isn't FnOnceOutput
            // (which maybe_detailed_projection_msg handles via self_ty), point at the closure's
            // return expression and label the closure declaration.
            if closure_span.is_none()
                && let ObligationCauseCode::FunctionArg { arg_hir_id, .. } = obligation.cause.code()
                && let Node::Expr(arg_expr) = self.tcx.hir_node(*arg_hir_id)
                && let hir::ExprKind::Closure(closure) = arg_expr.kind
                && closure.kind == hir::ClosureKind::Closure
            {
                let body = self.tcx.hir_body(closure.body);
                let ret_span = match body.value.kind {
                    hir::ExprKind::Block(hir::Block { expr: Some(expr), .. }, _) => expr.span,
                    hir::ExprKind::Block(hir::Block { expr: None, stmts: [.., last], .. }, _) => {
                        last.span
                    }
                    _ => body.value.span,
                };
                if !closure.fn_decl_span.overlaps(ret_span) {
                    closure_span = Some(closure.fn_decl_span);
                    span = ret_span;
                }
            }

            let mut diag = struct_span_code_err!(self.dcx(), span, E0271, "{msg}");
            *diag.long_ty_path() = file;
            let mut mention_bounds = true;
            if let Some(span) = closure_span {
                if let Some((_, _, expected_ty)) = values
                    && let Some(expected_ty) = expected_ty.as_type()
                    && let ty::Closure(def_id, _) = expected_ty.kind()
                    && self.tcx.def_span(def_id).overlaps(span)
                    && let ObligationCauseCode::FunctionArg { parent_code, arg_hir_id, .. } =
                        obligation.cause.code()
                    && let ObligationCauseCode::WhereClauseInExpr(def_id, span, _, _)
                    | ObligationCauseCode::WhereClause(def_id, span) = &**parent_code
                {
                    // We have a trait bound for a closure to return itself, like
                    // `T: FnOnce() -> T`. This is nonsensical, but as far as the type system is
                    // concerned, valid. This is quite an edge case, but lets produce a reasonable
                    // diagnostic even in the face of an unreasonable user :)
                    let mut multispan: MultiSpan = (*span).into();
                    multispan.push_span_label(*span, "this requires the closure to return itself");
                    if let Node::Expr(arg) = self.tcx.hir_node(*arg_hir_id) {
                        multispan
                            .push_span_label(arg.span, "this closure would have to return itself");
                    }
                    let in_the_item = match self.tcx.opt_item_name(*def_id) {
                        Some(name) => format!("in `{name}`"),
                        None => String::new(),
                    };
                    diag.span_note(
                        multispan,
                        format!(
                            "a bound {in_the_item} requires that a closure return itself, which is \
                             not possible",
                        ),
                    );
                    mention_bounds = false;
                } else {
                    // Mark the closure decl so that it is seen even if we are pointing at the
                    // return type or expression.
                    //
                    // error[E0271]: expected `{closure@foo.rs:41:16}` to be a closure that returns
                    //               `Unit3`, but it returns `Unit4`
                    //   --> $DIR/foo.rs:43:17
                    //    |
                    // LL |     let v = Unit2.m(
                    //    |                   - required by a bound introduced by this call
                    // ...
                    // LL |             f: |x| {
                    //    |                --- /* this span */
                    // LL |                 drop(x);
                    // LL |                 Unit4
                    //    |                 ^^^^^ expected `Unit3`, found `Unit4`
                    //    |
                    diag.span_label(span, "this closure");
                    if !span.overlaps(obligation.cause.span) {
                        // Point at the binding corresponding to the closure where it is used.
                        diag.span_label(obligation.cause.span, "closure used here");
                    }
                }
            }

            let secondary_span = self.probe(|_| {
                let ty::PredicateKind::Clause(ty::ClauseKind::Projection(proj)) =
                    predicate.kind().skip_binder()
                else {
                    return None;
                };
                if !proj.projection_term.kind.is_trait_projection() {
                    return None;
                }

                let trait_ref = self.enter_forall_and_leak_universe(
                    predicate.kind().rebind(proj.projection_term.trait_ref(self.tcx)),
                );
                let Ok(Some(ImplSource::UserDefined(impl_data))) =
                    SelectionContext::new(self).select(&obligation.with(self.tcx, trait_ref))
                else {
                    return None;
                };

                let Ok(node) =
                    specialization_graph::assoc_def(self.tcx, impl_data.impl_def_id, proj.def_id())
                else {
                    return None;
                };

                if !node.is_final() {
                    return None;
                }

                match self.tcx.hir_get_if_local(node.item.def_id) {
                    Some(
                        hir::Node::TraitItem(hir::TraitItem {
                            kind: hir::TraitItemKind::Type(_, Some(ty)),
                            ..
                        })
                        | hir::Node::ImplItem(hir::ImplItem {
                            kind: hir::ImplItemKind::Type(ty),
                            ..
                        }),
                    ) => Some((
                        ty.span.into(),
                        with_forced_trimmed_paths!(Cow::from(format!(
                            "type mismatch resolving `{}`",
                            self.tcx.short_string(
                                self.deeply_resolve_ignoring_regions(predicate),
                                diag.long_ty_path()
                            ),
                        ))),
                        true,
                    )),
                    _ => None,
                }
            });

            // Account for errors caused on a return type.
            if let ObligationCauseCode::ReturnType = obligation.cause.code() {
                let body = self.tcx.hir_body_owned_by(obligation.cause.body_def_id);
                let mut visitor = ReturnsVisitor::default();
                visitor.visit_body(&body);
                if visitor.returns.is_empty()
                    && let hir::ExprKind::Block(block, _) = body.value.kind
                {
                    // We likely have an attempt to unify `<Something as Trait>Assoc == ()`, but we
                    // have no returned expression.
                    let span = match block.stmts {
                        [] => body.value.span,
                        [.., stmt] => stmt.span,
                    };
                    if let Some(clause) = predicate.as_clause()
                        && let ty::ClauseKind::Projection(projection) = clause.kind().skip_binder()
                        && let Some(ty) = projection.term.as_type()
                        && ty == self.tcx.types.unit
                    {
                        diag.span_label(span, "`()` returned here");
                    }
                } else if let Some(typeck) = &self.typeck_results {
                    for expr in visitor.returns {
                        let span = match expr.kind {
                            hir::ExprKind::Closure(closure) => closure.fn_decl_span,
                            _ => expr.span,
                        };
                        let msg = match typeck.expr_ty_adjusted_opt(expr) {
                            Some(ty) => {
                                let ty = self.tcx.short_string(ty, diag.long_ty_path());
                                format!("`{ty}` returned here")
                            }
                            None => "value returned here".to_string(),
                        };
                        diag.span_label(span, msg);
                        self.point_at_chain_in_return_position(
                            obligation.cause.body_def_id,
                            expr,
                            typeck,
                            obligation.param_env,
                            &mut diag,
                        );
                    }
                }
            }

            self.note_type_err(
                &mut diag,
                &obligation.cause,
                secondary_span,
                values.map(|(_, normalized_ty, expected_ty)| {
                    obligation.param_env.and(infer::ValuePairs::Terms(ExpectedFound::new(
                        expected_ty,
                        normalized_ty,
                    )))
                }),
                err,
                false,
                Some(span),
            );
            if mention_bounds {
                self.note_obligation_cause(&mut diag, obligation);
            }
            diag.emit_err()
        })
    }

    fn maybe_detailed_projection_msg(
        &self,
        mut span: Span,
        projection_term: ty::AliasTerm<'tcx>,
        normalized_ty: ty::Term<'tcx>,
        expected_ty: ty::Term<'tcx>,
        long_ty_path: &mut Option<PathBuf>,
    ) -> Option<(String, Span, Option<Span>)> {
        if !projection_term.kind.is_trait_projection() {
            return None;
        }

        let projection_def_id = projection_term.expect_projection_def_id();
        let trait_def_id = projection_term.trait_def_id(self.tcx);
        let self_ty = projection_term.self_ty();

        with_forced_trimmed_paths! {
            if self.tcx.is_lang_item(projection_def_id, LangItem::FnOnceOutput) {
                let (span, closure_span) = if let ty::Closure(def_id, _) = self_ty.kind() {
                    let def_span = self.tcx.def_span(def_id);
                    if let Some(local_def_id) = def_id.as_local()
                        && let node = self.tcx.hir_node_by_def_id(local_def_id)
                        && let Some(fn_decl) = node.fn_decl()
                        && let Some(id) = node.body_id()
                    {
                        span = match fn_decl.output {
                            hir::FnRetTy::Return(ty) => ty.span,
                            hir::FnRetTy::DefaultReturn(_) => {
                                let body = self.tcx.hir_body(id);
                                match body.value.kind {
                                    hir::ExprKind::Block(
                                        hir::Block { expr: Some(expr), .. },
                                        _,
                                    ) => expr.span,
                                    hir::ExprKind::Block(
                                        hir::Block {
                                            expr: None, stmts: [.., last], ..
                                        },
                                        _,
                                    ) => last.span,
                                    _ => body.value.span,
                                }
                            }
                        };
                    }
                    (span, Some(def_span))
                } else {
                    (span, None)
                };
                let item = match self_ty.kind() {
                    ty::FnDef(def, _) => self.tcx.item_name(def).to_string(),
                    _ => self.tcx.short_string(self_ty, long_ty_path),
                };
                let expected_ty = self.tcx.short_string(expected_ty, long_ty_path);
                let normalized_ty = self.tcx.short_string(normalized_ty, long_ty_path);
                Some((format!(
                    "expected `{item}` to return `{expected_ty}`, but it returns `{normalized_ty}`",
                ), span, closure_span))
            } else if self.tcx.is_lang_item(trait_def_id, LangItem::Future) {
                let self_ty = self.tcx.short_string(self_ty, long_ty_path);
                let expected_ty = self.tcx.short_string(expected_ty, long_ty_path);
                let normalized_ty = self.tcx.short_string(normalized_ty, long_ty_path);
                Some((format!(
                    "expected `{self_ty}` to be a future that resolves to `{expected_ty}`, but it \
                     resolves to `{normalized_ty}`"
                ), span, None))
            } else if Some(trait_def_id) == self.tcx.get_diagnostic_item(sym::Iterator) {
                let self_ty = self.tcx.short_string(self_ty, long_ty_path);
                let expected_ty = self.tcx.short_string(expected_ty, long_ty_path);
                let normalized_ty = self.tcx.short_string(normalized_ty, long_ty_path);
                Some((format!(
                    "expected `{self_ty}` to be an iterator that yields `{expected_ty}`, but it \
                     yields `{normalized_ty}`"
                ), span, None))
            } else {
                None
            }
        }
    }

    pub fn fuzzy_match_tys(
        &self,
        mut a: Ty<'tcx>,
        mut b: Ty<'tcx>,
        ignoring_lifetimes: bool,
    ) -> Option<CandidateSimilarity> {
        /// returns the fuzzy category of a given type, or None
        /// if the type can be equated to any type.
        fn type_category(tcx: TyCtxt<'_>, t: Ty<'_>) -> Option<u32> {
            match t.kind() {
                ty::Bool => Some(0),
                ty::Char => Some(1),
                ty::Str => Some(2),
                ty::Adt(def, _) if tcx.is_lang_item(def.did(), LangItem::String) => Some(2),
                ty::Int(..)
                | ty::Uint(..)
                | ty::Float(..)
                | ty::Infer(ty::IntVar(..) | ty::FloatVar(..)) => Some(4),
                ty::Ref(..) | ty::RawPtr(..) => Some(5),
                ty::Array(..) | ty::Slice(..) => Some(6),
                ty::FnDef(..) | ty::FnPtr(..) => Some(7),
                ty::Dynamic(..) => Some(8),
                ty::Closure(..) => Some(9),
                ty::Tuple(..) => Some(10),
                ty::Param(..) => Some(11),
                ty::Alias(_, ty::AliasTy { kind: ty::Projection { .. }, .. }) => Some(12),
                ty::Alias(_, ty::AliasTy { kind: ty::Inherent { .. }, .. }) => Some(13),
                ty::Alias(_, ty::AliasTy { kind: ty::Opaque { .. }, .. }) => Some(14),
                ty::Alias(_, ty::AliasTy { kind: ty::Free { .. }, .. }) => Some(15),
                ty::Never => Some(16),
                ty::Adt(..) => Some(17),
                ty::Coroutine(..) => Some(18),
                ty::Foreign(..) => Some(19),
                ty::CoroutineWitness(..) => Some(20),
                ty::CoroutineClosure(..) => Some(21),
                ty::Pat(..) => Some(22),
                ty::UnsafeBinder(..) => Some(23),
                ty::Placeholder(..) | ty::Bound(..) | ty::Infer(..) | ty::Error(_) => None,

                // FIXME(scrabsha)
                ty::View(..) => unimplemented!(),
            }
        }

        let strip_references = |mut t: Ty<'tcx>| -> Ty<'tcx> {
            loop {
                match t.kind() {
                    ty::Ref(_, inner, _) | ty::RawPtr(inner, _) => t = inner,
                    _ => break t,
                }
            }
        };

        if !ignoring_lifetimes {
            a = strip_references(a);
            b = strip_references(b);
        }

        let cat_a = type_category(self.tcx, a)?;
        let cat_b = type_category(self.tcx, b)?;
        if a == b {
            Some(CandidateSimilarity::Exact { ignoring_lifetimes })
        } else if cat_a == cat_b {
            match (a.kind(), b.kind()) {
                (ty::Adt(def_a, _), ty::Adt(def_b, _)) => def_a == def_b,
                (ty::Foreign(def_a), ty::Foreign(def_b)) => def_a == def_b,
                // Matching on references results in a lot of unhelpful
                // suggestions, so let's just not do that for now.
                //
                // We still upgrade successful matches to `ignoring_lifetimes: true`
                // to prioritize that impl.
                (ty::Ref(..) | ty::RawPtr(..), ty::Ref(..) | ty::RawPtr(..)) => {
                    self.fuzzy_match_tys(a, b, true).is_some()
                }
                _ => true,
            }
            .then_some(CandidateSimilarity::Fuzzy { ignoring_lifetimes })
        } else if ignoring_lifetimes {
            None
        } else {
            self.fuzzy_match_tys(a, b, true)
        }
    }

    pub(super) fn describe_closure(&self, kind: hir::ClosureKind) -> &'static str {
        match kind {
            hir::ClosureKind::Closure => "a closure",
            hir::ClosureKind::Coroutine(hir::CoroutineKind::Coroutine(_)) => "a coroutine",
            hir::ClosureKind::Coroutine(hir::CoroutineKind::Desugared(
                hir::CoroutineDesugaring::Async,
                hir::CoroutineSource::Block,
            )) => "an async block",
            hir::ClosureKind::Coroutine(hir::CoroutineKind::Desugared(
                hir::CoroutineDesugaring::Async,
                hir::CoroutineSource::Fn,
            )) => "an async function",
            hir::ClosureKind::Coroutine(hir::CoroutineKind::Desugared(
                hir::CoroutineDesugaring::Async,
                hir::CoroutineSource::Closure,
            ))
            | hir::ClosureKind::CoroutineClosure(hir::CoroutineDesugaring::Async) => {
                "an async closure"
            }
            hir::ClosureKind::Coroutine(hir::CoroutineKind::Desugared(
                hir::CoroutineDesugaring::AsyncGen,
                hir::CoroutineSource::Block,
            )) => "an async gen block",
            hir::ClosureKind::Coroutine(hir::CoroutineKind::Desugared(
                hir::CoroutineDesugaring::AsyncGen,
                hir::CoroutineSource::Fn,
            )) => "an async gen function",
            hir::ClosureKind::Coroutine(hir::CoroutineKind::Desugared(
                hir::CoroutineDesugaring::AsyncGen,
                hir::CoroutineSource::Closure,
            ))
            | hir::ClosureKind::CoroutineClosure(hir::CoroutineDesugaring::AsyncGen) => {
                "an async gen closure"
            }
            hir::ClosureKind::Coroutine(hir::CoroutineKind::Desugared(
                hir::CoroutineDesugaring::Gen,
                hir::CoroutineSource::Block,
            )) => "a gen block",
            hir::ClosureKind::Coroutine(hir::CoroutineKind::Desugared(
                hir::CoroutineDesugaring::Gen,
                hir::CoroutineSource::Fn,
            )) => "a gen function",
            hir::ClosureKind::Coroutine(hir::CoroutineKind::Desugared(
                hir::CoroutineDesugaring::Gen,
                hir::CoroutineSource::Closure,
            ))
            | hir::ClosureKind::CoroutineClosure(hir::CoroutineDesugaring::Gen) => "a gen closure",
        }
    }

    pub(crate) fn find_similar_impl_candidates(
        &self,
        trait_def_id: DefId,
        self_ty: Ty<'tcx>,
    ) -> Vec<ImplCandidate<'tcx>> {
        let mut candidates: Vec<_> = self
            .tcx
            .all_impls(trait_def_id)
            .filter_map(|def_id| {
                let imp = self.tcx.impl_trait_header(def_id);
                if imp.polarity != ty::ImplPolarity::Positive
                    || !self.tcx.is_user_visible_dep(def_id.krate)
                {
                    return None;
                }
                let imp = imp.trait_ref.skip_binder();

                self.fuzzy_match_tys(self_ty, imp.self_ty(), false).map(|similarity| {
                    ImplCandidate { trait_ref: imp, similarity, impl_def_id: def_id }
                })
            })
            .collect();
        if candidates.iter().any(|c| matches!(c.similarity, CandidateSimilarity::Exact { .. })) {
            // If any of the candidates is a perfect match, we don't want to show all of them.
            // This is particularly relevant for the case of numeric types (as they all have the
            // same category).
            candidates.retain(|c| matches!(c.similarity, CandidateSimilarity::Exact { .. }));
        }
        candidates
    }

    pub(super) fn report_similar_impl_candidates(
        &self,
        impl_candidates: &[ImplCandidate<'tcx>],
        obligation: &PredicateObligation<'tcx>,
        trait_pred: ty::PolyTraitClause<'tcx>,
        body_def_id: LocalDefId,
        err: &mut Diag<'_>,
        other: bool,
        param_env: ty::ParamEnv<'tcx>,
    ) -> bool {
        let parent_map = self.tcx.visible_parent_map(());
        let alternative_candidates = |def_id: DefId| {
            let mut impl_candidates: Vec<_> = self
                .tcx
                .all_impls(def_id)
                // ignore `do_not_recommend` items
                .filter(|def_id| !self.tcx.do_not_recommend_impl(*def_id))
                // Ignore automatically derived impls and `!Trait` impls.
                .map(|def_id| (self.tcx.impl_trait_header(def_id), def_id))
                .filter_map(|(header, def_id)| {
                    (header.polarity == ty::ImplPolarity::Positive
                        || self.tcx.is_automatically_derived(def_id))
                    .then(|| (header.trait_ref.instantiate_identity().skip_norm_wip(), def_id))
                })
                .filter(|(trait_ref, _)| {
                    let self_ty = trait_ref.self_ty();
                    // Avoid mentioning type parameters.
                    if let ty::Param(_) = self_ty.kind() {
                        false
                    }
                    // Avoid mentioning types that are private to another crate
                    else if let ty::Adt(def, _) = self_ty.peel_refs().kind() {
                        // FIXME(compiler-errors): This could be generalized, both to
                        // be more granular, and probably look past other `#[fundamental]`
                        // types, too.
                        let mut did = def.did();
                        if self.tcx.visibility(did).is_accessible_from(body_def_id, self.tcx) {
                            // don't suggest foreign `#[doc(hidden)]` types
                            if !did.is_local() {
                                let mut previously_seen_dids: FxHashSet<DefId> = Default::default();
                                previously_seen_dids.insert(did);
                                while let Some(&parent) = parent_map.get(&did)
                                    && let hash_set::Entry::Vacant(v) =
                                        previously_seen_dids.entry(parent)
                                {
                                    if self.tcx.is_doc_hidden(did) {
                                        return false;
                                    }
                                    v.insert();
                                    did = parent;
                                }
                            }
                            true
                        } else {
                            false
                        }
                    } else {
                        true
                    }
                })
                .collect();

            impl_candidates.sort_by_key(|(tr, _)| tr.to_string());
            impl_candidates.dedup();
            impl_candidates
        };

        if let [single] = &impl_candidates
            && !self.tcx.do_not_recommend_impl(single.impl_def_id)
        {
            let self_ty = trait_pred.skip_binder().self_ty();
            if !self_ty.has_escaping_bound_vars() {
                let self_ty = self.tcx.instantiate_bound_regions_with_erased(trait_pred.self_ty());
                if let ty::Ref(_, inner_ty, _) = self_ty.kind()
                    && self.can_eq(param_env, single.trait_ref.self_ty(), inner_ty)
                    && !self.where_clause_expr_matches_failed_self_ty(obligation, self_ty)
                {
                    // Avoid pointing at a nearby impl like `String: Borrow<str>` when the
                    // failing obligation comes from something nested inside an enclosing call
                    // expression such as `foo(&[String::from("a")])`.
                    return true;
                }
            }

            // If we have a single implementation, try to unify it with the trait ref
            // that failed. This should uncover a better hint for what *is* implemented.
            if self.probe(|_| {
                let ocx = ObligationCtxt::new(self);

                self.enter_forall(trait_pred, |obligation_trait_ref| {
                    let impl_args = self.fresh_args_for_item(DUMMY_SP, single.impl_def_id);
                    let impl_trait_ref = ocx.normalize(
                        &ObligationCause::dummy(),
                        param_env,
                        ty::EarlyBinder::bind(self.tcx, single.trait_ref)
                            .instantiate(self.tcx, impl_args),
                    );

                    ocx.register_obligations(
                        self.tcx
                            .clauses_of(single.impl_def_id)
                            .instantiate(self.tcx, impl_args)
                            .into_iter()
                            .map(|(clause, _)| {
                                Obligation::new(
                                    self.tcx,
                                    ObligationCause::dummy(),
                                    param_env,
                                    clause.skip_norm_wip(),
                                )
                            }),
                    );
                    if !ocx.try_evaluate_obligations().no_errors() {
                        return false;
                    }

                    let mut terrs = vec![];
                    for (obligation_arg, impl_arg) in
                        std::iter::zip(obligation_trait_ref.trait_ref.args, impl_trait_ref.args)
                    {
                        if (obligation_arg, impl_arg).references_error() {
                            return false;
                        }
                        if let Err(terr) =
                            ocx.eq(&ObligationCause::dummy(), param_env, impl_arg, obligation_arg)
                        {
                            terrs.push(terr);
                        }
                        if !ocx.try_evaluate_obligations().no_errors() {
                            return false;
                        }
                    }

                    // Literally nothing unified, just give up.
                    if terrs.len() == impl_trait_ref.args.len() {
                        return false;
                    }

                    let impl_trait_ref = self.deeply_resolve_ignoring_regions(impl_trait_ref);
                    if impl_trait_ref.references_error() {
                        return false;
                    }

                    if let [child, ..] = &err.children[..]
                        && child.level == Sublevel::Help
                        && let Some(line) = child.messages.get(0)
                        && let Some(line) = line.0.as_str()
                        && line.starts_with("the trait")
                        && line.contains("is not implemented for")
                    {
                        // HACK(estebank): we remove the pre-existing
                        // "the trait `X` is not implemented for" note, which only happens if there
                        // was a custom label. We do this because we want that note to always be the
                        // first, and making this logic run earlier will get tricky. For now, we
                        // instead keep the logic the same and modify the already constructed error
                        // to avoid the wording duplication.
                        err.children.remove(0);
                    }

                    let traits = self.cmp_traits(
                        obligation_trait_ref.def_id(),
                        &obligation_trait_ref.trait_ref.args.as_slice()[1..],
                        impl_trait_ref.def_id,
                        &impl_trait_ref.args.as_slice()[1..],
                    );
                    let traits_content = (traits.0.content(), traits.1.content());
                    let types = self.cmp(obligation_trait_ref.self_ty(), impl_trait_ref.self_ty());
                    let types_content = (types.0.content(), types.1.content());
                    let mut msg = vec![StringPart::normal("the trait `")];
                    if traits_content.0 == traits_content.1 {
                        msg.push(StringPart::normal(
                            impl_trait_ref.print_trait_sugared().to_string(),
                        ));
                    } else {
                        msg.extend(traits.0.0);
                    }
                    msg.extend([
                        StringPart::normal("` "),
                        StringPart::highlighted("is not"),
                        StringPart::normal(" implemented for `"),
                    ]);
                    if types_content.0 == types_content.1 {
                        let ty = self
                            .tcx
                            .short_string(obligation_trait_ref.self_ty(), err.long_ty_path());
                        msg.push(StringPart::normal(ty));
                    } else {
                        msg.extend(types.0.0);
                    }
                    msg.push(StringPart::normal("`"));
                    if types_content.0 == types_content.1 {
                        msg.push(StringPart::normal("\nbut trait `"));
                        msg.extend(traits.1.0);
                        msg.extend([
                            StringPart::normal("` "),
                            StringPart::highlighted("is"),
                            StringPart::normal(" implemented for it"),
                        ]);
                    } else if traits_content.0 == traits_content.1 {
                        msg.extend([
                            StringPart::normal("\nbut it "),
                            StringPart::highlighted("is"),
                            StringPart::normal(" implemented for `"),
                        ]);
                        msg.extend(types.1.0);
                        msg.push(StringPart::normal("`"));
                    } else {
                        msg.push(StringPart::normal("\nbut trait `"));
                        msg.extend(traits.1.0);
                        msg.extend([
                            StringPart::normal("` "),
                            StringPart::highlighted("is"),
                            StringPart::normal(" implemented for `"),
                        ]);
                        msg.extend(types.1.0);
                        msg.push(StringPart::normal("`"));
                    }
                    err.highlighted_span_help(self.tcx.def_span(single.impl_def_id), msg);

                    if let [TypeError::Sorts(exp_found)] = &terrs[..] {
                        let exp_found = self.deeply_resolve_ignoring_regions(*exp_found);
                        let expected =
                            self.tcx.short_string(exp_found.expected, err.long_ty_path());
                        let found = self.tcx.short_string(exp_found.found, err.long_ty_path());
                        err.highlighted_help(vec![
                            StringPart::normal("for that trait implementation, "),
                            StringPart::normal("expected `"),
                            StringPart::highlighted(expected),
                            StringPart::normal("`, found `"),
                            StringPart::highlighted(found),
                            StringPart::normal("`"),
                        ]);
                        self.suggest_function_pointers_impl(None, &exp_found, err);
                    }

                    if let ty::Adt(def, _) = trait_pred.self_ty().skip_binder().peel_refs().kind()
                        && let crates = self.tcx.duplicate_crate_names(def.did().krate)
                        && !crates.is_empty()
                    {
                        self.note_two_crate_versions(def.did().krate, MultiSpan::new(), err);
                        err.help("you can use `cargo tree` to explore your dependency tree");
                    }
                    true
                })
            }) {
                return true;
            }
        }

        let other = if other { "other " } else { "" };
        let report = |mut candidates: Vec<(TraitRef<'tcx>, DefId)>, err: &mut Diag<'_>| {
            candidates.retain(|(tr, _)| !tr.references_error());
            if candidates.is_empty() {
                return false;
            }
            let mut specific_candidates = candidates.clone();
            specific_candidates.retain(|(tr, _)| {
                tr.with_replaced_self_ty(self.tcx, trait_pred.skip_binder().self_ty())
                    == trait_pred.skip_binder().trait_ref
            });
            if !specific_candidates.is_empty() {
                // We have found a subset of impls that fully satisfy the expected trait, only
                // mention those types.
                candidates = specific_candidates;
            }
            if let &[(cand, def_id)] = &candidates[..] {
                if self.tcx.is_diagnostic_item(sym::FromResidual, cand.def_id)
                    && !self.tcx.features().enabled(sym::try_trait_v2)
                {
                    return false;
                }
                let mut multi_span = MultiSpan::from_span(self.tcx.def_span(def_id));
                let (desc, mention_castable) =
                    match (cand.self_ty().kind(), trait_pred.self_ty().skip_binder().kind()) {
                        (ty::FnPtr(..), ty::FnDef(..)) => {
                            (" implemented for fn pointer `", ", cast using `as`")
                        }
                        (ty::FnPtr(..), _) => (" implemented for fn pointer `", ""),
                        _ => {
                            let evaluate_obligations = || {
                                let ocx = ObligationCtxt::new_with_diagnostics(self);
                                self.enter_forall(trait_pred, |obligation_trait_ref| {
                                    let impl_args = self.fresh_args_for_item(DUMMY_SP, def_id);
                                    let impl_trait_ref = ocx.normalize(
                                        &ObligationCause::dummy(),
                                        param_env,
                                        ty::EarlyBinder::bind(self.tcx, cand)
                                            .instantiate(self.tcx, impl_args),
                                    );
                                    if ocx
                                        .eq(
                                            &ObligationCause::dummy(),
                                            param_env,
                                            obligation_trait_ref.trait_ref,
                                            impl_trait_ref,
                                        )
                                        .is_err()
                                    {
                                        return TraitErrors::NoErrors;
                                    }
                                    ocx.register_obligations(
                                        self.tcx
                                            .clauses_of(def_id)
                                            .instantiate(self.tcx, impl_args)
                                            .into_iter()
                                            .map(|(clause, span)| {
                                                Obligation::new(
                                                    self.tcx,
                                                    ObligationCause::dummy_with_span(span),
                                                    param_env,
                                                    clause.skip_normalization(),
                                                )
                                            }),
                                    );
                                    ocx.try_evaluate_obligations()
                                })
                            };
                            let failing_obligations =
                                if !self.tcx.clauses_of(def_id).clauses.is_empty() {
                                    self.probe(|_| evaluate_obligations())
                                } else {
                                    TraitErrors::NoErrors
                                };

                            if failing_obligations.no_errors() {
                                (" implemented for `", "")
                            } else {
                                for error in failing_obligations {
                                    multi_span.push_span_label(
                                        error.root_obligation.cause.span,
                                        format!(
                                            "unsatisfied requirement introduced here: `{}`",
                                            self.tcx.short_string(
                                                error.root_obligation.predicate,
                                                err.long_ty_path()
                                            ),
                                        ),
                                    );
                                }

                                (" conditionally implemented for `", "")
                            }
                        }
                    };
                let trait_ = self.tcx.short_string(cand.print_trait_sugared(), err.long_ty_path());
                let self_ty = self.tcx.short_string(cand.self_ty(), err.long_ty_path());
                err.highlighted_span_help(
                    multi_span,
                    vec![
                        StringPart::normal(format!("the trait `{trait_}` ")),
                        StringPart::highlighted("is"),
                        StringPart::normal(desc),
                        StringPart::highlighted(self_ty),
                        StringPart::normal("`"),
                        StringPart::normal(mention_castable),
                    ],
                );
                return true;
            }
            let trait_ref = TraitRef::identity(self.tcx, candidates[0].0.def_id);
            // Check if the trait is the same in all cases. If so, we'll only show the type.
            let mut traits: Vec<_> =
                candidates.iter().map(|(c, _)| c.print_only_trait_path().to_string()).collect();
            traits.sort();
            traits.dedup();
            // FIXME: this could use a better heuristic, like just checking
            // that args[1..] is the same.
            let all_traits_equal = traits.len() == 1;
            let mut types: Vec<_> =
                candidates.iter().map(|(c, _)| c.self_ty().to_string()).collect();
            types.sort();
            types.dedup();
            let all_types_equal = types.len() == 1;

            if candidates.len() < 5 {
                let spans: Vec<_> =
                    candidates.iter().map(|&(_, def_id)| self.tcx.def_span(def_id)).collect();
                let mut span: MultiSpan = spans.into();
                for (c, def_id) in &candidates {
                    let msg = if all_traits_equal {
                        format!("`{}`", self.tcx.short_string(c.self_ty(), err.long_ty_path()))
                    } else if all_types_equal {
                        format!(
                            "`{}`",
                            self.tcx.short_string(c.print_only_trait_path(), err.long_ty_path())
                        )
                    } else {
                        format!(
                            "`{}` implements `{}`",
                            self.tcx.short_string(c.self_ty(), err.long_ty_path()),
                            self.tcx.short_string(c.print_only_trait_path(), err.long_ty_path()),
                        )
                    };
                    span.push_span_label(self.tcx.def_span(*def_id), msg);
                }
                let msg = if all_types_equal {
                    format!(
                        "`{}` implements trait `{}`",
                        self.tcx.short_string(candidates[0].0.self_ty(), err.long_ty_path()),
                        self.tcx.short_string(trait_ref.print_trait_sugared(), err.long_ty_path()),
                    )
                } else {
                    format!(
                        "the following {other}types implement trait `{}`",
                        self.tcx.short_string(trait_ref.print_trait_sugared(), err.long_ty_path()),
                    )
                };
                err.span_help(span, msg);
            } else {
                // When more than 5 tuples implement the same trait, the output might be very verbose
                // Instead of displaying each of these, we sort the candidates by arity in ascending
                // order, then we compute the min and the max arity, ensuring that the arities are
                // consecutive (by step of one). If these conditions are met, then the output is shown
                // as a range of tuples [tuple_min_arity:tuple_max_arity]
                let mut tuple_min_arity = usize::MAX;
                let mut tuple_max_arity = 0_usize;
                let mut last_arity = None;
                let mut all_tuples_cont_arity = true;
                candidates.sort_by(|(c1, _), (c2, _)| {
                    if let ty::Tuple(tys1) = c1.self_ty().kind()
                        && let ty::Tuple(tys2) = c2.self_ty().kind()
                    {
                        tys1.len().cmp(&tys2.len())
                    } else {
                        std::cmp::Ordering::Equal
                    }
                });

                let mut candidate_names: Vec<String> = candidates
                    .iter()
                    .map(|(c, _)| {
                        if all_traits_equal {
                            format!(
                                "\n  {}",
                                self.tcx.short_string(c.self_ty(), err.long_ty_path())
                            )
                        } else if all_types_equal {
                            format!(
                                "\n  {}",
                                self.tcx
                                    .short_string(c.print_only_trait_path(), err.long_ty_path())
                            )
                        } else {
                            format!(
                                "\n  `{}` implements `{}`",
                                self.tcx.short_string(c.self_ty(), err.long_ty_path()),
                                self.tcx
                                    .short_string(c.print_only_trait_path(), err.long_ty_path()),
                            )
                        }
                    })
                    .collect();

                let mut all_tuples_impl_the_same_trait = true;
                let mut last_tuple_trait_ref = None;

                // Ensure that the following `ty::TraitRef` are pretty printing equivalent.
                // We cannot simply use `a == b` because we want to exclude the SelfTy.
                // We could compare their corresponding `def_id` and their corresponding `args[1..]`,
                // However In cases like this one:
                //   impl<T1, U> MyTrait<U> for (T1,) where T1: MyTrait<U> {}
                //   impl<T1, T2, U> MyTrait<U> for (T1, T2) where T1: MyTrait<U> {}
                //
                // The `U` parameter can be either at position 1 or 2 or `n`. So we get two `ty::TraitRef`
                // with the same `def_id` and with their corresponding `args[1..]` containing
                // `GenericArgKind::Type(Ty::ParamTy)`. Because of this `U` parameter has not always the
                // same position, indexes are different, so the corresponding `ParamTy` are different and
                // for this reason, we cannot compare  `a.args[1..]` with `b.args[1..]` directly.
                let are_same_trait_ref = |a: &TraitRef<'tcx>, b: &TraitRef<'tcx>| {
                    a.def_id == b.def_id
                        && a.args.as_slice()[1..].iter().zip(b.args.as_slice()[1..].iter()).all(
                            |(a, b)| match (a.kind(), b.kind()) {
                                (GenericArgKind::Type(t1), GenericArgKind::Type(t2))
                                    if let (ty::Param(p1), ty::Param(p2)) =
                                        (t1.kind(), t2.kind()) =>
                                {
                                    p1.name == p2.name
                                }
                                _ => a == b,
                            },
                        )
                };
                // `candidates` can contain only tuples or a variety of other types that include tuples.
                // Find and locates tuples in `candidates` and computes some metrics: checks if they
                // are continuous by arity, if so compute the min and the max arity of these tuples and
                // check if they implement all the same trait or not.
                let (tuples_candidates, tuples_range) = {
                    let tuples_indexes: Vec<usize> = candidates
                        .iter()
                        .enumerate()
                        .filter_map(|(idx, (c, _))| {
                            if let ty::Tuple(tys) = c.self_ty().kind() {
                                if all_tuples_cont_arity
                                    && last_arity.map_or(1, |a: usize| a.abs_diff(tys.len())) == 1
                                {
                                    last_arity = Some(tys.len());
                                    if tys.len() > tuple_max_arity {
                                        tuple_max_arity = tys.len();
                                    }
                                    if tys.len() < tuple_min_arity {
                                        tuple_min_arity = tys.len();
                                    }
                                    if all_tuples_impl_the_same_trait
                                        && are_same_trait_ref(
                                            last_tuple_trait_ref.map_or(c, |e: &TraitRef<'_>| e),
                                            c,
                                        )
                                    {
                                        last_tuple_trait_ref = Some(c);
                                    } else {
                                        all_tuples_impl_the_same_trait = false;
                                    }
                                } else {
                                    all_tuples_cont_arity = false;
                                }
                                Some(idx)
                            } else {
                                None
                            }
                        })
                        .collect();
                    let (start, end) = (
                        tuples_indexes.first().map_or_default(|idx| *idx),
                        tuples_indexes.last().map_or_default(|idx| *idx + 1),
                    );
                    (&candidates[start..end], start..end)
                };

                // When all the types contained in `candidates` are tuples that are contiguous by arity
                // and implement the same trait, or when there exists a subset of tuples in `candidates`
                // that are contiguous by arity and implement the same trait, then the list of tuples can
                // be factorized from `candidates_names`.
                if !tuples_candidates.is_empty()
                    && all_tuples_cont_arity
                    && (all_traits_equal || all_tuples_impl_the_same_trait)
                {
                    let details = if tuple_min_arity == 0 {
                        format!("up to tuples of arity {tuple_max_arity}")
                    } else if !all_traits_equal {
                        format!("for tuples of arity {tuple_min_arity} to {tuple_max_arity}")
                    } else {
                        format!(
                            "for tuples of arity {tuple_min_arity} up to and including {tuple_max_arity}"
                        )
                    };
                    let impl_trait = if all_traits_equal {
                        String::new()
                    } else {
                        let c = tuples_candidates[0].0;
                        format!(
                            " implements `{}`",
                            self.tcx.short_string(c.print_only_trait_path(), err.long_ty_path())
                        )
                    };
                    let simplified_output = [
                        // (T₁, T₂, …, Tₙ)
                        format!("\n  `(T\u{2081}, T\u{2082}, …, T\u{2099})` {details}{impl_trait}"),
                    ];
                    candidate_names.splice(tuples_range, simplified_output);
                }

                let end = if candidate_names.len() <= 9 || self.tcx.sess.opts.verbose {
                    candidate_names.len()
                } else {
                    8
                };

                let msg = if all_types_equal {
                    format!(
                        "`{}` implements trait `{}`",
                        self.tcx.short_string(candidates[0].0.self_ty(), err.long_ty_path()),
                        self.tcx.short_string(trait_ref.print_trait_sugared(), err.long_ty_path()),
                    )
                } else {
                    format!(
                        "the following {other}types implement trait `{}`",
                        self.tcx.short_string(trait_ref.print_trait_sugared(), err.long_ty_path()),
                    )
                };

                err.help(format!(
                    "{msg}:{}{}",
                    candidate_names[..end].join(""),
                    if candidates.len() > 9 && !self.tcx.sess.opts.verbose {
                        format!("\nand {} others", candidates.len() - 8)
                    } else {
                        String::new()
                    }
                ));
            }

            if let ty::Adt(def, _) = trait_pred.self_ty().skip_binder().peel_refs().kind()
                && let crates = self.tcx.duplicate_crate_names(def.did().krate)
                && !crates.is_empty()
            {
                self.note_two_crate_versions(def.did().krate, MultiSpan::new(), err);
                err.help("you can use `cargo tree` to explore your dependency tree");
            }
            true
        };

        // we filter before checking if `impl_candidates` is empty
        // to get the fallback solution if we filtered out any impls
        let impl_candidates = impl_candidates
            .into_iter()
            .cloned()
            .filter(|cand| !self.tcx.do_not_recommend_impl(cand.impl_def_id))
            .collect::<Vec<_>>();

        let def_id = trait_pred.def_id();
        if impl_candidates.is_empty() {
            if self.tcx.trait_is_auto(def_id)
                || self.tcx.lang_items().iter().any(|(_, id)| id == def_id)
                || self.tcx.get_diagnostic_name(def_id).is_some()
            {
                // Mentioning implementers of `Copy`, `Debug` and friends is not useful.
                return false;
            }
            return report(alternative_candidates(def_id), err);
        }

        // Sort impl candidates so that ordering is consistent for UI tests.
        // because the ordering of `impl_candidates` may not be deterministic:
        // https://github.com/rust-lang/rust/pull/57475#issuecomment-455519507
        //
        // Prefer more similar candidates first, then sort lexicographically
        // by their normalized string representation.
        let mut impl_candidates: Vec<_> = impl_candidates
            .iter()
            .cloned()
            .filter(|cand| !cand.trait_ref.references_error())
            .map(|mut cand| {
                // Normalize the trait ref in its *own* param-env so
                // that consts are folded and any trivial projections
                // are normalized.
                cand.trait_ref = self
                    .tcx
                    .try_normalize_erasing_regions(
                        ty::TypingEnv::non_body_analysis(self.tcx, cand.impl_def_id),
                        Unnormalized::new_wip(cand.trait_ref),
                    )
                    .unwrap_or(cand.trait_ref);
                cand
            })
            .collect();
        impl_candidates.sort_by_key(|cand| {
            // When suggesting array types, sort them by the length of the array, not lexicographically (#135098)
            let len = if let GenericArgKind::Type(ty) = cand.trait_ref.args[0].kind()
                && let ty::Array(_, len) = ty.kind()
            {
                // Deprioritize suggestions for parameterized arrays.
                len.try_to_target_usize(self.tcx).unwrap_or(u64::MAX)
            } else {
                0
            };

            (cand.similarity, len, cand.trait_ref.to_string())
        });
        let mut impl_candidates: Vec<_> =
            impl_candidates.into_iter().map(|cand| (cand.trait_ref, cand.impl_def_id)).collect();
        impl_candidates.dedup();

        report(impl_candidates, err)
    }

    fn report_similar_impl_candidates_for_root_obligation(
        &self,
        obligation: &PredicateObligation<'tcx>,
        trait_predicate: ty::Binder<'tcx, ty::TraitClause<'tcx>>,
        body_def_id: LocalDefId,
        err: &mut Diag<'_>,
    ) {
        // This is *almost* equivalent to
        // `obligation.cause.code().peel_derives()`, but it gives us the
        // trait predicate for that corresponding root obligation. This
        // lets us get a derived obligation from a type parameter, like
        // when calling `string.strip_suffix(p)` where `p` is *not* an
        // implementer of `Pattern<'_>`.
        let mut code = obligation.cause.code();
        let mut trait_pred = trait_predicate;
        let mut peeled = false;
        while let Some((parent_code, parent_trait_pred)) = code.parent_with_predicate() {
            code = parent_code;
            if let Some(parent_trait_pred) = parent_trait_pred {
                trait_pred = parent_trait_pred;
                peeled = true;
            }
        }
        let def_id = trait_pred.def_id();
        // Mention *all* the `impl`s for the *top most* obligation, the
        // user might have meant to use one of them, if any found. We skip
        // auto-traits or fundamental traits that might not be exactly what
        // the user might expect to be presented with. Instead this is
        // useful for less general traits.
        if peeled && !self.tcx.trait_is_auto(def_id) && self.tcx.as_lang_item(def_id).is_none() {
            let impl_candidates = self.find_similar_impl_candidates(
                trait_pred.def_id(),
                trait_pred.self_ty().skip_binder(),
            );
            self.report_similar_impl_candidates(
                &impl_candidates,
                obligation,
                trait_pred,
                body_def_id,
                err,
                true,
                obligation.param_env,
            );
        }
    }

    /// Gets the parent trait chain start
    fn get_parent_trait_ref(
        &self,
        code: &ObligationCauseCode<'tcx>,
    ) -> Option<(Ty<'tcx>, Option<Span>)> {
        match code {
            ObligationCauseCode::BuiltinDerived(data) => {
                let parent_trait_ref = self.deeply_resolve_ignoring_regions(data.parent_trait_pred);
                match self.get_parent_trait_ref(&data.parent_code) {
                    Some(t) => Some(t),
                    None => {
                        let ty = parent_trait_ref.skip_binder().self_ty();
                        let span = TyCategory::from_ty(self.tcx, ty)
                            .map(|(_, def_id)| self.tcx.def_span(def_id));
                        Some((ty, span))
                    }
                }
            }
            ObligationCauseCode::FunctionArg { parent_code, .. } => {
                self.get_parent_trait_ref(parent_code)
            }
            _ => None,
        }
    }

    fn check_same_trait_different_version(
        &self,
        err: &mut Diag<'_>,
        trait_pred: ty::PolyTraitClause<'tcx>,
    ) -> bool {
        let get_trait_impls = |trait_def_id| {
            let mut trait_impls = vec![];
            self.tcx.for_each_impl_reject_via_simplified_self_ty(
                trait_def_id,
                trait_pred.skip_binder().self_ty(),
                |impl_def_id| {
                    let impl_trait_header = self.tcx.impl_trait_header(impl_def_id);
                    trait_impls
                        .push(self.tcx.def_span(impl_trait_header.trait_ref.skip_binder().def_id));
                },
            );
            trait_impls
        };
        self.check_same_definition_different_crate(
            err,
            trait_pred.def_id(),
            self.tcx.visible_traits(),
            get_trait_impls,
            "trait",
        )
    }

    pub fn note_two_crate_versions(
        &self,
        krate: CrateNum,
        sp: impl Into<MultiSpan>,
        err: &mut Diag<'_>,
    ) {
        let crate_name = self.tcx.crate_name(krate);
        let crate_msg = format!(
            "there are multiple different versions of crate `{crate_name}` in the dependency graph"
        );
        err.span_note(sp, crate_msg);
    }

    fn note_adt_version_mismatch(&self, err: &mut Diag<'_>, trait_pred: ty::PolyTraitClause<'tcx>) {
        let ty::Adt(impl_self_def, _) = trait_pred.self_ty().skip_binder().peel_refs().kind()
        else {
            return;
        };

        let impl_self_did = impl_self_def.did();

        // We only want to warn about different versions of a dependency.
        // If no dependency is involved, bail.
        if impl_self_did.krate == LOCAL_CRATE {
            return;
        }

        let impl_self_path = self.comparable_path(impl_self_did);
        let impl_self_crate_name = self.tcx.crate_name(impl_self_did.krate);
        let similar_items: UnordSet<_> = self
            .tcx
            .visible_parent_map(())
            .items()
            .filter_map(|(&item, _)| {
                // If we found ourselves, ignore.
                if impl_self_did == item {
                    return None;
                }
                // We only want to warn about different versions of a dependency.
                // Ignore items from our own crate.
                if item.krate == LOCAL_CRATE {
                    return None;
                }
                // We want to warn about different versions of a dependency.
                // So make sure the crate names are the same.
                if impl_self_crate_name != self.tcx.crate_name(item.krate) {
                    return None;
                }
                // Filter out e.g. constructors that often have the same path
                // str as the relevant ADT.
                if !self.tcx.def_kind(item).is_adt() {
                    return None;
                }
                let path = self.comparable_path(item);
                // We don't know if our item or the one we found is the re-exported one.
                // Check both cases.
                let is_similar = path.ends_with(&impl_self_path) || impl_self_path.ends_with(&path);
                is_similar.then_some((item, path))
            })
            .collect();

        let mut similar_items =
            similar_items.into_items().into_sorted_stable_ord_by_key(|(_, path)| path);
        similar_items.dedup();

        for (similar_item, _) in similar_items {
            err.span_help(self.tcx.def_span(similar_item), "item with same name found");
            self.note_two_crate_versions(similar_item.krate, MultiSpan::new(), err);
        }
    }

    fn check_same_name_different_path(
        &self,
        err: &mut Diag<'_>,
        obligation: &PredicateObligation<'tcx>,
        trait_pred: ty::PolyTraitClause<'tcx>,
    ) -> bool {
        let mut suggested = false;
        let trait_def_id = trait_pred.def_id();
        let trait_has_same_params = |other_trait_def_id: DefId| -> bool {
            let trait_generics = self.tcx.generics_of(trait_def_id);
            let other_trait_generics = self.tcx.generics_of(other_trait_def_id);

            if trait_generics.count() != other_trait_generics.count() {
                return false;
            }
            trait_generics.own_params.iter().zip(other_trait_generics.own_params.iter()).all(
                |(a, b)| match (&a.kind, &b.kind) {
                    (ty::GenericParamDefKind::Lifetime, ty::GenericParamDefKind::Lifetime)
                    | (
                        ty::GenericParamDefKind::Type { .. },
                        ty::GenericParamDefKind::Type { .. },
                    )
                    | (
                        ty::GenericParamDefKind::Const { .. },
                        ty::GenericParamDefKind::Const { .. },
                    ) => true,
                    _ => false,
                },
            )
        };
        let trait_name = self.tcx.item_name(trait_def_id);
        if let Some(other_trait_def_id) = self.tcx.all_traits_including_private().find(|&def_id| {
            trait_def_id != def_id
                && trait_name == self.tcx.item_name(def_id)
                && trait_has_same_params(def_id)
                // `PointeeSized` is removed during lowering.
                && !self.tcx.is_lang_item(def_id, LangItem::PointeeSized)
                && self.predicate_must_hold_modulo_regions(&Obligation::new(
                    self.tcx,
                    obligation.cause.clone(),
                    obligation.param_env,
                    trait_pred.map_bound(|tr| ty::TraitClause {
                        trait_ref: ty::TraitRef::new(self.tcx, def_id, tr.trait_ref.args),
                        ..tr
                    }),
                ))
        }) {
            err.note(format!(
                "`{}` implements similarly named trait `{}`, but not `{}`",
                trait_pred.self_ty(),
                self.tcx.def_path_str(other_trait_def_id),
                trait_pred.print_modifiers_and_trait_path()
            ));
            suggested = true;
        }
        suggested
    }

    /// If the `Self` type of the unsatisfied trait `trait_ref` implements a trait
    /// with the same path as `trait_ref`, a help message about a multiple different
    /// versions of the same crate is added to `err`. Otherwise if it implements another
    /// trait with the same name, a note message about a similarly named trait is added to `err`.
    pub fn note_different_trait_with_same_name(
        &self,
        err: &mut Diag<'_>,
        obligation: &PredicateObligation<'tcx>,
        trait_pred: ty::PolyTraitClause<'tcx>,
    ) -> bool {
        if self.check_same_trait_different_version(err, trait_pred) {
            return true;
        }
        self.check_same_name_different_path(err, obligation, trait_pred)
    }

    /// Add a `::` prefix when comparing paths so that paths with just one item
    /// like "Foo" does not equal the end of "OtherFoo".
    fn comparable_path(&self, did: DefId) -> String {
        format!("::{}", self.tcx.def_path_str(did))
    }

    /// Creates a `PredicateObligation` with `new_self_ty` replacing the existing type in the
    /// `trait_ref`.
    ///
    /// For this to work, `new_self_ty` must have no escaping bound variables.
    pub(super) fn mk_trait_obligation_with_new_self_ty(
        &self,
        param_env: ty::ParamEnv<'tcx>,
        trait_ref_and_ty: ty::Binder<'tcx, (ty::TraitClause<'tcx>, Ty<'tcx>)>,
    ) -> PredicateObligation<'tcx> {
        let trait_pred = trait_ref_and_ty
            .map_bound(|(tr, new_self_ty)| tr.with_replaced_self_ty(self.tcx, new_self_ty));

        Obligation::new(self.tcx, ObligationCause::dummy(), param_env, trait_pred)
    }

    /// Returns `true` if the trait predicate may apply for *some* assignment
    /// to the type parameters.
    fn predicate_can_apply(
        &self,
        param_env: ty::ParamEnv<'tcx>,
        pred: impl Upcast<TyCtxt<'tcx>, ty::Predicate<'tcx>> + TypeFoldable<TyCtxt<'tcx>>,
    ) -> bool {
        struct ParamToVarFolder<'a, 'tcx> {
            infcx: &'a InferCtxt<'tcx>,
            var_map: FxHashMap<Ty<'tcx>, Ty<'tcx>>,
        }

        impl<'a, 'tcx> TypeFolder<TyCtxt<'tcx>> for ParamToVarFolder<'a, 'tcx> {
            fn cx(&self) -> TyCtxt<'tcx> {
                self.infcx.tcx
            }

            // FIXME: why don't we also instantiate const and region params with infer vars
            // here? Because diagnostics isn't soundness critical and no one bothers to be
            // pedantic yet.
            fn fold_ty(&mut self, ty: Ty<'tcx>) -> Ty<'tcx> {
                match ty.kind() {
                    ty::Param(_) => {
                        let infcx = self.infcx;
                        *self.var_map.entry(ty).or_insert_with(|| infcx.next_ty_var(DUMMY_SP))
                    }
                    // FIXME(#155345): This should automatically
                    // handled by type folders instead of needing to do it
                    // manually here.
                    ty::Alias(is_rigid, alias)
                        if is_rigid == ty::IsRigid::Yes
                            && ty.has_type_flags(ty::TypeFlags::HAS_TY_PARAM) =>
                    {
                        let alias = alias.fold_with(self);
                        Ty::new_alias(self.cx(), ty::IsRigid::No, alias)
                    }
                    _ => ty.super_fold_with(self),
                }
            }
        }

        self.probe(|_| {
            let cleaned_pred =
                pred.fold_with(&mut ParamToVarFolder { infcx: self, var_map: Default::default() });

            let InferOk { value: cleaned_pred, .. } = self.normalize(
                &ObligationCause::dummy(),
                param_env,
                Unnormalized::new_wip(cleaned_pred),
            );

            let obligation =
                Obligation::new(self.tcx, ObligationCause::dummy(), param_env, cleaned_pred);

            self.predicate_may_hold(&obligation)
        })
    }

    fn suggest_change_mut_ref_for_closure(
        &self,
        err: &mut Diag<'_>,
        obligation: &PredicateObligation<'tcx>,
    ) {
        if let ObligationCauseCode::FunctionArg { arg_hir_id, .. } = obligation.cause.code()
            && let (_, Some(root_trait_pred)) =
                obligation.cause.code().peel_derives_with_predicate()
            && let Node::Expr(arg) = self.tcx.hir_node(*arg_hir_id)
            && let hir::ExprKind::AddrOf(hir::BorrowKind::Ref, hir::Mutability::Not, _) = arg.kind
        {
            let mut obligation = obligation.clone();
            // Error reporting may narrow the cause span to the borrow's operand.
            // Use the whole argument so `suggest_change_mut` can replace the shared borrow.
            obligation.cause.span = arg.span;
            self.suggest_change_mut(&obligation, err, root_trait_pred);
        }
    }

    fn suggest_remove_ref_for_closure(
        &self,
        err: &mut Diag<'_>,
        obligation: &PredicateObligation<'tcx>,
    ) {
        if let ObligationCauseCode::FunctionArg { arg_hir_id, .. } = obligation.cause.code()
            && let (_, Some(root_trait_pred)) =
                obligation.cause.code().peel_derives_with_predicate()
            && let Node::Expr(arg) = self.tcx.hir_node(*arg_hir_id)
            && let hir::ExprKind::AddrOf(hir::BorrowKind::Ref, _, _) = arg.kind
        {
            let mut obligation = obligation.clone();
            // Error reporting may narrow the cause span to the borrow's operand.
            // Use the whole argument so `suggest_remove_reference` can replace the borrow.
            obligation.cause.span = arg.span;

            self.suggest_remove_reference(&obligation, err, root_trait_pred);
        }
    }

    /// Register when multiple obligations come from the same statement and only emit one.
    ///
    /// This can significantly reduce the number of `_: Sized` failures on method chains.
    fn silence_redundant_cause(
        &self,
        err: &mut Diag<'_>,
        obligation: &PredicateObligation<'tcx>,
        root_obligation: &PredicateObligation<'tcx>,
    ) {
        let hir_id = match root_obligation.cause.code() {
            ObligationCauseCode::WellFormed(WellFormedLoc::HirId(hir_id))
            | ObligationCauseCode::VariableType(hir_id)
            | ObligationCauseCode::WhereClauseInExpr(_, _, hir_id, _)
            | ObligationCauseCode::SizedCallReturnType(hir_id) => *hir_id,
            ObligationCauseCode::WellFormed(WellFormedLoc::Ty(local_def_id)) => {
                if let hir::def::DefKind::AssocTy | hir::def::DefKind::AssocConst =
                    self.tcx.def_kind(*local_def_id)
                    && let ty::Alias(_, alias) = self
                        .tcx
                        .type_of(*local_def_id)
                        .instantiate_identity()
                        .skip_norm_wip()
                        .kind()
                    && let Some(def_id) = alias.kind.try_to_projection()
                    && let hir::def::DefKind::AssocTy = self.tcx.def_kind(def_id)
                    && let assoc_parent = self.tcx.parent((*local_def_id).into())
                    && let hir::def::DefKind::Impl { of_trait: true } =
                        self.tcx.def_kind(assoc_parent)
                    && Some(self.tcx.parent(def_id)) == self.tcx.impl_opt_trait_id(assoc_parent)
                {
                    // We have
                    //
                    // struct AssertCopy<T: Copy>(T);
                    //
                    // trait Foo {
                    //     type Assoc;
                    //     type X;
                    //     const C: Self::Assoc;
                    // }
                    //
                    // impl Foo for bool {
                    //     type Assoc = AssertCopy<String>;
                    //                  ^^^^^^^^^^^^^^^^^^ WF-check of this will have failed
                    //     type X = Self::Assoc;
                    //              ^^^^^^^^^^^ this is the current obligation it is redundant to
                    //                          complain about it
                    //     const C: Self::Assoc = panic!();
                    //              ^^^^^^^^^^^   ^^^^^^^^ these are the current obligation it is redundant to
                    //                                     complain about them
                    // }
                    //
                    // We will have already emitted a wf-error for the assoc type, do not also
                    // emit wf-error merely because we are referencing it.
                    err.downgrade_to_delayed_bug();
                }
                return;
            }
            ObligationCauseCode::WellFormed(WellFormedLoc::Param { function, param_idx }) => {
                if let hir::def::DefKind::AssocFn = self.tcx.def_kind(*function) {
                    let sig = self.tcx.fn_sig(*function).instantiate_identity().skip_norm_wip();
                    let sig = self.tcx.liberate_late_bound_regions(function.to_def_id(), sig);
                    if let Some(ty) = sig.inputs_and_output.get(*param_idx)
                        && let ty::Alias(_, alias) = ty.kind()
                        && let Some(def_id) = alias.kind.try_to_projection()
                        && let hir::def::DefKind::AssocTy = self.tcx.def_kind(def_id)
                        && let fn_parent = self.tcx.parent((*function).into())
                        && let hir::def::DefKind::Impl { of_trait: true } =
                            self.tcx.def_kind(fn_parent)
                        && Some(self.tcx.parent(def_id)) == self.tcx.impl_opt_trait_id(fn_parent)
                    {
                        // We have
                        //
                        // struct AssertCopy<T: Copy>(T);
                        //
                        // trait Foo {
                        //     type Assoc;
                        //     fn my_method() -> Self::Assoc;
                        // }
                        //
                        // impl Foo for bool {
                        //     type Assoc = AssertCopy<String>;
                        //                  ^^^^^^^^^^^^^^^^^^ WF-check of this will have failed
                        //     fn my_method() -> Self::Assoc {
                        //                       ^^^^^^^^^^^ this is the current obligation
                        //                                   it is redundant to complain about it
                        //         panic!();
                        //     }
                        // }
                        //
                        // We will have already emitted a wf-error for the assoc type, do not also
                        // emit wf-error merely because we are referencing it.
                        err.downgrade_to_delayed_bug();
                    }
                }
                self.tcx.local_def_id_to_hir_id(*function)
            }
            _ => return,
        };

        // The lifetimes for different sub-expressions would be different inference variables.
        let pred = self.tcx.erase_and_anonymize_regions(obligation.predicate);

        // Registering the expression itself is necessary to catch tail expressions and literals.
        if let Some(preds) = self.reported_hir_errors.borrow().get(&hir_id)
            && preds.contains(&pred)
        {
            err.downgrade_to_delayed_bug();
        } else {
            self.reported_hir_errors.borrow_mut().entry(hir_id).or_default().insert(pred);
        }

        // Look for the expression's parent statement, bail otherwise. We'll register the predicate
        // against the statement's HirId.
        for (_, node) in self.tcx.hir_parent_iter(hir_id) {
            let hir_id = match node {
                hir::Node::LetStmt(stmt) => stmt.hir_id,
                hir::Node::Stmt(stmt) => stmt.hir_id,
                hir::Node::Crate(_)
                | hir::Node::Item(_)
                | hir::Node::ImplItem(_)
                | hir::Node::TraitItem(_) => break,
                _ => continue,
            };
            if let Some(preds) = self.reported_hir_errors.borrow().get(&hir_id)
                && preds.contains(&pred)
            {
                err.downgrade_to_delayed_bug();
            } else {
                self.reported_hir_errors.borrow_mut().entry(hir_id).or_default().insert(pred);
            }
            break;
        }
    }

    pub fn note_obligation_cause(
        &self,
        err: &mut Diag<'_>,
        obligation: &PredicateObligation<'tcx>,
    ) {
        // First, attempt to add note to this error with an async-await-specific
        // message, and fall back to regular note otherwise.
        if !self.maybe_note_obligation_cause_for_async_await(err, obligation) {
            self.note_obligation_cause_code(
                obligation.cause.body_def_id,
                err,
                obligation.predicate,
                obligation.param_env,
                obligation.cause.code(),
                &mut vec![],
                &mut Default::default(),
            );
            self.suggest_swapping_lhs_and_rhs(
                err,
                obligation.predicate,
                obligation.param_env,
                obligation.cause.code(),
            );
            self.suggest_borrow_for_unsized_closure_return(
                obligation.cause.body_def_id,
                err,
                obligation.predicate,
            );
            self.suggest_unsized_bound_if_applicable(err, obligation);
            if let Some(span) = err.span.primary_span()
                && self
                    .tcx
                    .resolutions(())
                    .paths_matching_assoc_types
                    .contains(&ParentlessSpan::new(span))
            {
                err.subdiagnostic(AssocTypeWithSameName { span: span.shrink_to_lo() });
            }
        }
    }

    pub(super) fn is_recursive_obligation(
        &self,
        obligated_types: &mut Vec<Ty<'tcx>>,
        cause_code: &ObligationCauseCode<'tcx>,
    ) -> bool {
        if let ObligationCauseCode::BuiltinDerived(data) = cause_code {
            let parent_trait_ref = self.deeply_resolve_ignoring_regions(data.parent_trait_pred);
            let self_ty = parent_trait_ref.skip_binder().self_ty();
            if obligated_types.iter().any(|ot| ot == &self_ty) {
                return true;
            }
            if let ty::Adt(def, args) = self_ty.kind()
                && let [arg] = &args.as_slice()
                && let ty::GenericArgKind::Type(ty) = arg.kind()
                && let ty::Adt(inner_def, _) = ty.kind()
                && inner_def == def
            {
                return true;
            }
        }
        false
    }

    fn get_standard_error_message(
        &self,
        trait_predicate: ty::PolyTraitClause<'tcx>,
        predicate_constness: Option<ty::BoundConstness>,
        post_message: String,
        long_ty_path: &mut Option<PathBuf>,
    ) -> String {
        format!(
            "the trait bound `{}` is not satisfied{post_message}",
            self.tcx.short_string(
                trait_predicate.print_with_bound_constness(predicate_constness),
                long_ty_path,
            ),
        )
    }

    fn select_transmute_obligation_for_reporting(
        &self,
        obligation: &PredicateObligation<'tcx>,
        trait_predicate: ty::PolyTraitClause<'tcx>,
        root_obligation: &PredicateObligation<'tcx>,
    ) -> (PredicateObligation<'tcx>, ty::PolyTraitClause<'tcx>) {
        if obligation.predicate.has_non_region_param() || obligation.has_non_region_infer() {
            return (obligation.clone(), trait_predicate);
        }

        let ocx = ObligationCtxt::new(self);
        let normalized_predicate = self.tcx.erase_and_anonymize_regions(
            self.tcx.instantiate_bound_regions_with_erased(trait_predicate),
        );
        let trait_ref = normalized_predicate.trait_ref;

        let assume = ocx.normalize(
            &obligation.cause,
            obligation.param_env,
            Unnormalized::new_wip(trait_ref.args.const_at(2)),
        );

        let Some(assume) = rustc_transmute::Assume::from_const(self.tcx, assume) else {
            return (obligation.clone(), trait_predicate);
        };

        let is_normalized_yes = matches!(
            rustc_transmute::TransmuteTypeEnv::new(self.tcx).is_transmutable(
                trait_ref.args.type_at(1),
                trait_ref.args.type_at(0),
                assume,
            ),
            Answer::Yes,
        );

        // If the normalized check unexpectedly passes, fall back to root obligation for reporting.
        if is_normalized_yes
            && let ty::PredicateKind::Clause(ty::ClauseKind::Trait(root_pred)) =
                root_obligation.predicate.kind().skip_binder()
            && root_pred.def_id() == trait_predicate.def_id()
        {
            return (root_obligation.clone(), root_obligation.predicate.kind().rebind(root_pred));
        }

        (obligation.clone(), trait_predicate)
    }

    fn get_safe_transmute_error_and_reason(
        &self,
        obligation: PredicateObligation<'tcx>,
        trait_pred: ty::PolyTraitClause<'tcx>,
        span: Span,
    ) -> GetSafeTransmuteErrorAndReason {
        self.probe(|_| {
            // We don't assemble a transmutability candidate for types that are generic
            // and we should have ambiguity for types that still have non-region infer.
            if obligation.predicate.has_non_region_param() || obligation.has_non_region_infer() {
                return GetSafeTransmuteErrorAndReason::Default;
            }

            // Erase regions because layout code doesn't particularly care about regions.
            let trait_pred = self.tcx.erase_and_anonymize_regions(
                self.tcx.instantiate_bound_regions_with_erased(trait_pred),
            );

            let ocx = ObligationCtxt::new(self);
            let assume = ocx.normalize(
                &obligation.cause,
                obligation.param_env,
                Unnormalized::new_wip(trait_pred.trait_ref.args.const_at(2)),
            );

            let Some(assume) = rustc_transmute::Assume::from_const(self.infcx.tcx, assume) else {
                self.dcx().span_delayed_bug(
                    span,
                    "Unable to construct rustc_transmute::Assume where it was previously possible",
                );
                return GetSafeTransmuteErrorAndReason::Silent;
            };

            let dst = trait_pred.trait_ref.args.type_at(0);
            let src = trait_pred.trait_ref.args.type_at(1);
            let err_msg = format!("`{src}` cannot be safely transmuted into `{dst}`");

            match rustc_transmute::TransmuteTypeEnv::new(self.infcx.tcx)
                .is_transmutable(src, dst, assume)
            {
                Answer::No(reason) => {
                    let safe_transmute_explanation = match reason {
                        Reason::SrcIsNotYetSupported => {
                            format!("analyzing the transmutability of `{src}` is not yet supported")
                        }
                        Reason::DstIsNotYetSupported => {
                            format!("analyzing the transmutability of `{dst}` is not yet supported")
                        }
                        Reason::DstIsBitIncompatible => {
                            format!(
                                "at least one value of `{src}` isn't a bit-valid value of `{dst}`"
                            )
                        }
                        Reason::DstUninhabited => {
                            format!("`{dst}` is uninhabited")
                        }
                        Reason::DstMayHaveSafetyInvariants => {
                            format!("`{dst}` may carry safety invariants")
                        }
                        Reason::DstIsTooBig => {
                            format!("the size of `{src}` is smaller than the size of `{dst}`")
                        }
                        Reason::DstRefIsTooBig { src, src_size, dst, dst_size } => {
                            format!(
                                "the size of `{src}` ({src_size} bytes) \
                        is smaller than that of `{dst}` ({dst_size} bytes)"
                            )
                        }
                        Reason::SrcSizeOverflow => {
                            format!(
                                "values of the type `{src}` are too big for the target architecture"
                            )
                        }
                        Reason::DstSizeOverflow => {
                            format!(
                                "values of the type `{dst}` are too big for the target architecture"
                            )
                        }
                        Reason::DstHasStricterAlignment { src_min_align, dst_min_align } => {
                            format!(
                                "the minimum alignment of `{src}` ({src_min_align}) should be \
                                 greater than that of `{dst}` ({dst_min_align})"
                            )
                        }
                        Reason::DstIsMoreUnique => {
                            format!(
                                "`{src}` is a shared reference, but `{dst}` is a unique reference"
                            )
                        }
                        // Already reported by rustc
                        Reason::TypeError => {
                            return GetSafeTransmuteErrorAndReason::Silent;
                        }
                        Reason::SrcLayoutUnknown => {
                            format!("`{src}` has an unknown layout")
                        }
                        Reason::DstLayoutUnknown => {
                            format!("`{dst}` has an unknown layout")
                        }
                    };
                    GetSafeTransmuteErrorAndReason::Error {
                        err_msg,
                        safe_transmute_explanation: Some(safe_transmute_explanation),
                    }
                }
                // Should never get a Yes at this point! We already ran it before, and did not get a Yes.
                Answer::Yes => span_bug!(
                    span,
                    "Inconsistent rustc_transmute::is_transmutable(...) result, got Yes",
                ),
                // Reached when a different obligation (namely `Freeze`) causes the
                // transmutability analysis to fail. In this case, silence the
                // transmutability error message in favor of that more specific
                // error.
                Answer::If(_) => GetSafeTransmuteErrorAndReason::Error {
                    err_msg,
                    safe_transmute_explanation: None,
                },
            }
        })
    }

    /// If `found_ty` is a reference that can be explicitly cast to another reference type for which
    /// a `From` / `TryFrom` impl exists for `self_ty`, return that type.
    fn find_explicit_cast_type(
        &self,
        param_env: ty::ParamEnv<'tcx>,
        found_ty: Ty<'tcx>,
        self_ty: Ty<'tcx>,
    ) -> Option<Ty<'tcx>> {
        let ty::Ref(region, inner_ty, mutbl) = found_ty.kind() else {
            return None;
        };

        let mut derefs = (self.autoderef_steps)(inner_ty).into_iter();
        derefs.next(); // skip the first one, which is inner_ty itself
        let deref_target = derefs.into_iter().next()?.0;

        let cast_ty = Ty::new_ref(self.tcx, region, deref_target, mutbl);

        let Some(from_def_id) = self.tcx.get_diagnostic_item(sym::From) else {
            return None;
        };
        let Some(try_from_def_id) = self.tcx.get_diagnostic_item(sym::TryFrom) else {
            return None;
        };

        if self.has_impl_for_type(
            param_env,
            ty::TraitRef::new(
                self.tcx,
                from_def_id,
                self.tcx.mk_args(&[self_ty.into(), cast_ty.into()]),
            ),
        ) {
            Some(cast_ty)
        } else if self.has_impl_for_type(
            param_env,
            ty::TraitRef::new(
                self.tcx,
                try_from_def_id,
                self.tcx.mk_args(&[self_ty.into(), cast_ty.into()]),
            ),
        ) {
            Some(cast_ty)
        } else {
            None
        }
    }

    fn has_impl_for_type(
        &self,
        param_env: ty::ParamEnv<'tcx>,
        trait_ref: ty::TraitRef<'tcx>,
    ) -> bool {
        let obligation = Obligation::new(
            self.tcx,
            ObligationCause::dummy(),
            param_env,
            ty::TraitClause { trait_ref, polarity: ty::ClausePolarity::Positive },
        );

        self.predicate_must_hold_modulo_regions(&obligation)
    }

    fn add_tuple_trait_message(
        &self,
        obligation_cause_code: &ObligationCauseCode<'tcx>,
        err: &mut Diag<'_>,
    ) {
        match obligation_cause_code {
            ObligationCauseCode::RustCall => {
                err.primary_message("functions with the \"rust-call\" ABI must take a single non-self tuple argument");
            }
            ObligationCauseCode::WhereClause(def_id, _) if self.tcx.is_fn_trait(*def_id) => {
                err.code(E0059);
                err.primary_message(format!(
                    "type parameter to bare `{}` trait must be a tuple",
                    self.tcx.def_path_str(*def_id)
                ));
            }
            _ => {}
        }
    }

    fn try_to_add_help_message(
        &self,
        root_obligation: &PredicateObligation<'tcx>,
        obligation: &PredicateObligation<'tcx>,
        trait_predicate: ty::PolyTraitClause<'tcx>,
        err: &mut Diag<'_>,
        span: Span,
        is_fn_trait: bool,
        suggested: bool,
    ) {
        let body_def_id = obligation.cause.body_def_id;
        let span = if let ObligationCauseCode::BinOp { rhs_span, .. } = obligation.cause.code() {
            *rhs_span
        } else {
            span
        };

        // Try to report a help message
        let trait_def_id = trait_predicate.def_id();
        if is_fn_trait
            && let Ok((implemented_kind, params)) = self.type_implements_fn_trait(
                obligation.param_env,
                trait_predicate.self_ty(),
                trait_predicate.skip_binder().polarity,
            )
        {
            self.add_help_message_for_fn_trait(trait_predicate, err, implemented_kind, params);
        } else if !trait_predicate.has_non_region_infer()
            && self.predicate_can_apply(obligation.param_env, trait_predicate)
        {
            // If a where-clause may be useful, remind the
            // user that they can add it.
            //
            // don't display an on-unimplemented note, as
            // these notes will often be of the form
            //     "the type `T` can't be frobnicated"
            // which is somewhat confusing.
            self.suggest_restricting_param_bound(
                err,
                trait_predicate,
                None,
                obligation.cause.body_def_id,
            );
        } else if trait_def_id.is_local()
            && self.tcx.trait_impls_of(trait_def_id).is_empty()
            && !self.tcx.trait_is_auto(trait_def_id)
            && !self.tcx.trait_is_alias(trait_def_id)
            && trait_predicate.polarity() == ty::ClausePolarity::Positive
        {
            err.span_help(
                self.tcx.def_span(trait_def_id),
                msg!("this trait has no implementations, consider adding one"),
            );
        } else if !suggested && trait_predicate.polarity() == ty::ClausePolarity::Positive {
            // Can't show anything else useful, try to find similar impls.
            let impl_candidates = self.find_similar_impl_candidates(
                trait_predicate.def_id(),
                trait_predicate.self_ty().skip_binder(),
            );
            if !self.report_similar_impl_candidates(
                &impl_candidates,
                obligation,
                trait_predicate,
                body_def_id,
                err,
                true,
                obligation.param_env,
            ) {
                self.report_similar_impl_candidates_for_root_obligation(
                    obligation,
                    trait_predicate,
                    body_def_id,
                    err,
                );
            }

            self.suggest_convert_to_slice(
                err,
                obligation,
                trait_predicate,
                impl_candidates.as_slice(),
                span,
            );

            self.suggest_tuple_wrapping(err, root_obligation, obligation);
        }
        self.suggest_shadowed_inherent_method(err, obligation, trait_predicate);
    }

    fn add_help_message_for_fn_trait(
        &self,
        trait_pred: ty::PolyTraitClause<'tcx>,
        err: &mut Diag<'_>,
        implemented_kind: ty::ClosureKind,
        params: ty::Binder<'tcx, Ty<'tcx>>,
    ) {
        // If the type implements `Fn`, `FnMut`, or `FnOnce`, suppress the following
        // suggestion to add trait bounds for the type, since we only typically implement
        // these traits once.

        // Note if the `FnMut` or `FnOnce` is less general than the trait we're trying
        // to implement.
        let selected_kind = self
            .tcx
            .fn_trait_kind_from_def_id(trait_pred.def_id())
            .expect("expected to map DefId to ClosureKind");
        if !implemented_kind.extends(selected_kind) {
            err.note(format!(
                "`{}` implements `{}`, but it must implement `{}`, which is more general",
                trait_pred.skip_binder().self_ty(),
                implemented_kind,
                selected_kind
            ));
        }

        // Note any argument mismatches
        let ty::Tuple(given) = params.skip_binder().kind() else {
            return;
        };

        let expected_ty = trait_pred.skip_binder().trait_ref.args.type_at(1);
        let ty::Tuple(expected) = expected_ty.kind() else {
            return;
        };

        if expected.len() != given.len() {
            // Note number of types that were expected and given
            err.note(format!(
                "expected a closure taking {} argument{}, but one taking {} argument{} was given",
                expected.len(),
                pluralize!(expected.len()),
                given.len(),
                pluralize!(given.len()),
            ));
            return;
        }

        let given_ty = Ty::new_fn_ptr(
            self.tcx,
            params.rebind(self.tcx.mk_fn_sig_safe_rust_abi(given, self.tcx.types.unit)),
        );
        let expected_ty = Ty::new_fn_ptr(
            self.tcx,
            trait_pred.rebind(self.tcx.mk_fn_sig_safe_rust_abi(expected, self.tcx.types.unit)),
        );

        if !self.same_type_modulo_infer(given_ty, expected_ty) {
            // Print type mismatch
            let (expected_args, given_args) = self.cmp(expected_ty, given_ty);
            err.note_expected_found(
                "type with signature",
                expected_args,
                &format!(
                    "{} with signature",
                    trait_pred.self_ty().skip_binder().prefix_string(self.tcx)
                ),
                given_args,
            );
            if let ty::Closure(..) = given_ty.kind() {
                err.note("clsoure");
            }
            if let ty::FnPtr(sig, _) = expected_ty.kind() {
                self.check_closure_lifetime_mismatch(
                    err,
                    trait_pred.def_id(),
                    sig.inputs_and_output().skip_binder(),
                    trait_pred.skip_binder().trait_ref.args,
                );
            }
        }
    }

    /// When the mismatched trait is an Fn-trait and the self type is a closure with
    /// unannotated parameters, suggest adding explicit type annotations.
    ///
    /// This turns the confusing lifetime-generality error into an actionable hint, e.g.:
    ///
    /// ```text
    /// |buf|  →  |buf: &mut [u8]|
    /// ```
    pub fn check_closure_lifetime_mismatch(
        &self,
        err: &mut Diag<'_>,
        trait_def_id: DefId,
        expected_input_tys: &[Ty<'tcx>],
        actual_args: ty::GenericArgs<'tcx>,
    ) {
        if !self.tcx.is_fn_trait(trait_def_id) {
            return;
        }
        let actual_self_ty = self.deeply_resolve_ignoring_regions(
            ty::TraitRef::new_from_args(self.tcx, trait_def_id, actual_args).self_ty(),
        );
        let ty::Closure(closure_def_id, _) = actual_self_ty.kind() else { return };
        let Some(local_def_id) = closure_def_id.as_local() else { return };
        let hir::Node::Expr(hir::Expr { kind: hir::ExprKind::Closure(closure), .. }) =
            self.tcx.hir_node_by_def_id(local_def_id)
        else {
            return;
        };
        let body = self.tcx.hir_body(closure.body);
        let suggestions: Vec<_> = body
            .params
            .iter()
            .zip(expected_input_tys)
            .filter_map(|(param, ty)| {
                // ty_span == pat.span means no explicit type annotation was written.
                if param.ty_span == param.pat.span && ty.is_suggestable(self.tcx, false) {
                    Some((param.pat.span.shrink_to_hi(), format!(": {ty}")))
                } else {
                    None
                }
            })
            .collect();
        if !suggestions.is_empty() {
            let msg = if suggestions.len() == 1 {
                "consider adding an explicit type annotation to the closure's argument"
            } else {
                "consider adding explicit type annotations to the closure's arguments"
            };
            err.multipart_suggestion(msg, suggestions, Applicability::MaybeIncorrect);
        }
    }

    fn infer_closure_origin(
        &self,
        closure_def_id: DefId,
    ) -> Option<(Span, rustc_middle::hir::place::Place<'tcx>)> {
        let typeck_results = self.typeck_results.as_ref()?;
        let local_def_id = closure_def_id.as_local()?;
        let hir_id = self.tcx.local_def_id_to_hir_id(local_def_id);
        typeck_results.closure_kind_origins().get(hir_id).cloned()
    }

    fn report_ref_to_fn_once_error(
        &self,
        closure_def_id: DefId,
        trait_prefix: &'static str,
        kind_origin: Option<(Span, rustc_middle::hir::place::Place<'tcx>)>,
        cause_span: Span,
    ) -> Diag<'a> {
        let origin = kind_origin.or_else(|| self.infer_closure_origin(closure_def_id));

        let err = RefToFnOnce {
            cause_span,
            trait_prefix,
            fn_once_label: origin.map(|(span, place)| ClosureFnOnceLabel {
                span,
                place: ty::place_to_string_for_capture(self.tcx, &place),
                trait_prefix,
            }),
        };

        self.dcx().create_err(err)
    }

    fn report_closure_error(
        &self,
        obligation: &PredicateObligation<'tcx>,
        closure_def_id: DefId,
        found_kind: ty::ClosureKind,
        kind: ty::ClosureKind,
        trait_prefix: &'static str,
        kind_origin: Option<(Span, rustc_middle::hir::place::Place<'tcx>)>,
    ) -> Diag<'a> {
        let closure_span = self.tcx.def_span(closure_def_id);

        let mut err = ClosureKindMismatch {
            closure_span,
            expected: kind,
            found: found_kind,
            cause_span: obligation.cause.span,
            trait_prefix,
            fn_once_label: None,
            fn_mut_label: None,
        };

        // Additional context information explaining why the closure only implements
        // a particular trait.
        let origin = kind_origin.or_else(|| self.infer_closure_origin(closure_def_id));

        match (found_kind, origin) {
            (ty::ClosureKind::FnOnce, Some((span, place))) => {
                err.fn_once_label = Some(ClosureFnOnceLabel {
                    span,
                    place: ty::place_to_string_for_capture(self.tcx, &place),
                    trait_prefix,
                })
            }
            (ty::ClosureKind::FnMut, Some((span, place))) => {
                err.fn_mut_label = Some(ClosureFnMutLabel {
                    span,
                    place: ty::place_to_string_for_capture(self.tcx, &place),
                    trait_prefix,
                })
            }
            _ => {}
        }

        self.dcx().create_err(err)
    }

    fn report_cyclic_signature_error(
        &self,
        obligation: &PredicateObligation<'tcx>,
        found_trait_ref: ty::TraitRef<'tcx>,
        expected_trait_ref: ty::TraitRef<'tcx>,
        terr: TypeError<'tcx>,
    ) -> Diag<'a> {
        let self_ty = found_trait_ref.self_ty();
        let (cause, terr) = if let ty::Closure(def_id, _) = self_ty.kind() {
            (
                ObligationCause::dummy_with_span(self.tcx.def_span(def_id)),
                TypeError::CyclicTy(self_ty),
            )
        } else {
            (obligation.cause.clone(), terr)
        };
        self.report_and_explain_type_error(
            TypeTrace::trait_refs(&cause, expected_trait_ref, found_trait_ref),
            obligation.param_env,
            terr,
        )
    }

    fn report_signature_mismatch_error(
        &self,
        obligation: &PredicateObligation<'tcx>,
        span: Span,
        found_trait_ref: ty::TraitRef<'tcx>,
        expected_trait_ref: ty::TraitRef<'tcx>,
    ) -> Result<Diag<'a>, ErrorGuaranteed> {
        let found_trait_ref = self.deeply_resolve_ignoring_regions(found_trait_ref);
        let expected_trait_ref = self.deeply_resolve_ignoring_regions(expected_trait_ref);

        expected_trait_ref.self_ty().error_reported()?;
        let found_trait_ty = found_trait_ref.self_ty();

        let found_did = match found_trait_ty.kind() {
            ty::Closure(did, _) | ty::FnDef(did, _) | ty::Coroutine(did, ..) => Some(did),
            _ => None,
        };

        let found_node = found_did.and_then(|did| self.tcx.hir_get_if_local(did));
        let found_span = found_did.and_then(|did| self.tcx.hir_span_if_local(did));

        if !self.reported_signature_mismatch.borrow_mut().insert((span, found_span)) {
            // We check closures twice, with obligations flowing in different directions,
            // but we want to complain about them only once.
            return Err(self.dcx().span_delayed_bug(span, "already_reported"));
        }

        let mut not_tupled = false;

        let found = match found_trait_ref.args.type_at(1).kind() {
            ty::Tuple(tys) => vec![ArgKind::empty(); tys.len()],
            _ => {
                not_tupled = true;
                vec![ArgKind::empty()]
            }
        };

        let expected_ty = expected_trait_ref.args.type_at(1);
        let expected = match expected_ty.kind() {
            ty::Tuple(tys) => {
                tys.iter().map(|t| ArgKind::from_expected_ty(t, Some(span))).collect()
            }
            _ => {
                not_tupled = true;
                vec![ArgKind::Arg("_".to_owned(), expected_ty.to_string())]
            }
        };

        // If this is a `Fn` family trait and either the expected or found
        // is not tupled, then fall back to just a regular mismatch error.
        // This shouldn't be common unless manually implementing one of the
        // traits manually, but don't make it more confusing when it does
        // happen.
        if !self.tcx.is_lang_item(expected_trait_ref.def_id, LangItem::Coroutine) && not_tupled {
            return Ok(self.report_and_explain_type_error(
                TypeTrace::trait_refs(&obligation.cause, expected_trait_ref, found_trait_ref),
                obligation.param_env,
                ty::error::TypeError::Misc,
            ));
        }
        if found.len() != expected.len() {
            let (closure_span, closure_arg_span, found) = found_did
                .and_then(|did| {
                    let node = self.tcx.hir_get_if_local(did)?;
                    let (found_span, closure_arg_span, found) = self.get_fn_like_arguments(node)?;
                    Some((Some(found_span), closure_arg_span, found))
                })
                .unwrap_or((found_span, None, found));

            // If the coroutine take a single () as its argument,
            // the trait argument would found the coroutine take 0 arguments,
            // but get_fn_like_arguments would give 1 argument.
            // This would result in "Expected to take 1 argument, but it takes 1 argument".
            // Check again to avoid this.
            if found.len() != expected.len() {
                return Ok(self.report_arg_count_mismatch(
                    span,
                    closure_span,
                    expected,
                    found,
                    found_trait_ty.is_closure(),
                    closure_arg_span,
                ));
            }
        }
        Ok(self.report_closure_arg_mismatch(
            span,
            found_span,
            found_trait_ref,
            expected_trait_ref,
            obligation.cause.code(),
            found_node,
            obligation.param_env,
        ))
    }

    /// Given some node representing a fn-like thing in the HIR map,
    /// returns a span and `ArgKind` information that describes the
    /// arguments it expects. This can be supplied to
    /// `report_arg_count_mismatch`.
    pub fn get_fn_like_arguments(
        &self,
        node: Node<'_>,
    ) -> Option<(Span, Option<Span>, Vec<ArgKind>)> {
        let sm = self.tcx.sess.source_map();
        Some(match node {
            Node::Expr(&hir::Expr {
                kind: hir::ExprKind::Closure(&hir::Closure { body, fn_decl_span, fn_arg_span, .. }),
                ..
            }) => (
                fn_decl_span,
                fn_arg_span,
                self.tcx
                    .hir_body(body)
                    .params
                    .iter()
                    .map(|arg| {
                        if let hir::Pat { kind: hir::PatKind::Tuple(args, _), span, .. } = *arg.pat
                        {
                            Some(ArgKind::Tuple(
                                Some(span),
                                args.iter()
                                    .map(|pat| {
                                        sm.span_to_snippet(pat.span)
                                            .ok()
                                            .map(|snippet| (snippet, "_".to_owned()))
                                    })
                                    .collect::<Option<Vec<_>>>()?,
                            ))
                        } else {
                            let name = sm.span_to_snippet(arg.pat.span).ok()?;
                            Some(ArgKind::Arg(name, "_".to_owned()))
                        }
                    })
                    .collect::<Option<Vec<ArgKind>>>()?,
            ),
            Node::Item(&hir::Item { kind: hir::ItemKind::Fn { ref sig, .. }, .. })
            | Node::ImplItem(&hir::ImplItem { kind: hir::ImplItemKind::Fn(ref sig, _), .. })
            | Node::TraitItem(&hir::TraitItem {
                kind: hir::TraitItemKind::Fn(ref sig, _), ..
            })
            | Node::ForeignItem(&hir::ForeignItem {
                kind: hir::ForeignItemKind::Fn(ref sig, _, _),
                ..
            }) => (
                sig.span,
                None,
                sig.decl
                    .inputs
                    .iter()
                    .map(|arg| match arg.kind {
                        hir::TyKind::Tup(tys) => ArgKind::Tuple(
                            Some(arg.span),
                            vec![("_".to_owned(), "_".to_owned()); tys.len()],
                        ),
                        _ => ArgKind::empty(),
                    })
                    .collect::<Vec<ArgKind>>(),
            ),
            Node::Ctor(variant_data) => {
                let span = variant_data.ctor_hir_id().map_or(DUMMY_SP, |id| self.tcx.hir_span(id));
                (span, None, vec![ArgKind::empty(); variant_data.fields().len()])
            }
            _ => panic!("non-FnLike node found: {node:?}"),
        })
    }

    /// Reports an error when the number of arguments needed by a
    /// trait match doesn't match the number that the expression
    /// provides.
    pub fn report_arg_count_mismatch(
        &self,
        span: Span,
        found_span: Option<Span>,
        expected_args: Vec<ArgKind>,
        found_args: Vec<ArgKind>,
        is_closure: bool,
        closure_arg_span: Option<Span>,
    ) -> Diag<'a> {
        let kind = if is_closure { "closure" } else { "function" };

        let args_str = |arguments: &[ArgKind], other: &[ArgKind]| {
            let arg_length = arguments.len();
            let distinct = matches!(other, &[ArgKind::Tuple(..)]);
            match (arg_length, arguments.get(0)) {
                (1, Some(ArgKind::Tuple(_, fields))) => {
                    format!("a single {}-tuple as argument", fields.len())
                }
                _ => format!(
                    "{} {}argument{}",
                    arg_length,
                    if distinct && arg_length > 1 { "distinct " } else { "" },
                    pluralize!(arg_length)
                ),
            }
        };

        let expected_str = args_str(&expected_args, &found_args);
        let found_str = args_str(&found_args, &expected_args);

        let mut err = struct_span_code_err!(
            self.dcx(),
            span,
            E0593,
            "{} is expected to take {}, but it takes {}",
            kind,
            expected_str,
            found_str,
        );

        err.span_label(span, format!("expected {kind} that takes {expected_str}"));

        if let Some(found_span) = found_span {
            err.span_label(found_span, format!("takes {found_str}"));

            // Suggest to take and ignore the arguments with expected_args_length `_`s if
            // found arguments is empty (assume the user just wants to ignore args in this case).
            // For example, if `expected_args_length` is 2, suggest `|_, _|`.
            if found_args.is_empty() && is_closure {
                let underscores = vec!["_"; expected_args.len()].join(", ");
                err.span_suggestion_verbose(
                    closure_arg_span.unwrap_or(found_span),
                    format!(
                        "consider changing the closure to take and ignore the expected argument{}",
                        pluralize!(expected_args.len())
                    ),
                    format!("|{underscores}|"),
                    Applicability::MachineApplicable,
                );
            }

            if let &[ArgKind::Tuple(_, ref fields)] = &found_args[..] {
                if fields.len() == expected_args.len() {
                    let sugg = fields
                        .iter()
                        .map(|(name, _)| name.to_owned())
                        .collect::<Vec<String>>()
                        .join(", ");
                    err.span_suggestion_verbose(
                        found_span,
                        "change the closure to take multiple arguments instead of a single tuple",
                        format!("|{sugg}|"),
                        Applicability::MachineApplicable,
                    );
                }
            }
            if let &[ArgKind::Tuple(_, ref fields)] = &expected_args[..]
                && fields.len() == found_args.len()
                && is_closure
            {
                let sugg = format!(
                    "|({}){}|",
                    found_args
                        .iter()
                        .map(|arg| match arg {
                            ArgKind::Arg(name, _) => name.to_owned(),
                            _ => "_".to_owned(),
                        })
                        .collect::<Vec<String>>()
                        .join(", "),
                    // add type annotations if available
                    if found_args.iter().any(|arg| match arg {
                        ArgKind::Arg(_, ty) => ty != "_",
                        _ => false,
                    }) {
                        format!(
                            ": ({})",
                            fields
                                .iter()
                                .map(|(_, ty)| ty.to_owned())
                                .collect::<Vec<String>>()
                                .join(", ")
                        )
                    } else {
                        String::new()
                    },
                );
                err.span_suggestion_verbose(
                    found_span,
                    "change the closure to accept a tuple instead of individual arguments",
                    sugg,
                    Applicability::MachineApplicable,
                );
            }
        }

        err
    }

    /// Checks if the type implements one of `Fn`, `FnMut`, or `FnOnce`
    /// in that order, and returns the generic type corresponding to the
    /// argument of that trait (corresponding to the closure arguments).
    pub fn type_implements_fn_trait(
        &self,
        param_env: ty::ParamEnv<'tcx>,
        ty: ty::Binder<'tcx, Ty<'tcx>>,
        polarity: ty::ClausePolarity,
    ) -> Result<(ty::ClosureKind, ty::Binder<'tcx, Ty<'tcx>>), ()> {
        self.commit_if_ok(|_| {
            for trait_def_id in [
                self.tcx.lang_items().fn_trait(),
                self.tcx.lang_items().fn_mut_trait(),
                self.tcx.lang_items().fn_once_trait(),
            ] {
                let Some(trait_def_id) = trait_def_id else { continue };
                // Make a fresh inference variable so we can determine what the generic parameters
                // of the trait are.
                let var = self.next_ty_var(DUMMY_SP);
                // FIXME(const_trait_impl)
                let trait_ref = ty::TraitRef::new(self.tcx, trait_def_id, [ty.skip_binder(), var]);
                let obligation = Obligation::new(
                    self.tcx,
                    ObligationCause::dummy(),
                    param_env,
                    ty.rebind(ty::TraitClause { trait_ref, polarity }),
                );
                let ocx = ObligationCtxt::new(self);
                ocx.register_obligation(obligation);
                if ocx.evaluate_obligations_error_on_ambiguity().no_errors() {
                    return Ok((
                        self.tcx
                            .fn_trait_kind_from_def_id(trait_def_id)
                            .expect("expected to map DefId to ClosureKind"),
                        ty.rebind(self.deeply_resolve_ignoring_regions(var)),
                    ));
                }
            }

            Err(())
        })
    }

    fn report_not_const_evaluatable_error(
        &self,
        obligation: &PredicateObligation<'tcx>,
        span: Span,
    ) -> Result<Diag<'a>, ErrorGuaranteed> {
        if !self.tcx.features().generic_const_exprs() && !self.tcx.features().gca() {
            let guar = self
                .dcx()
                .struct_span_err(span, "constant expression depends on a generic parameter")
                // FIXME(const_generics): we should suggest to the user how they can resolve this
                // issue. However, this is currently not actually possible
                // (see https://github.com/rust-lang/rust/issues/66962#issuecomment-575907083).
                //
                // Note that with `feature(generic_const_exprs)` this case should not
                // be reachable.
                .with_note("this may fail depending on what value the parameter takes")
                .emit_err();
            return Err(guar);
        }

        match obligation.predicate.kind().skip_binder() {
            ty::PredicateKind::Clause(ty::ClauseKind::ConstEvaluatable(ct)) => match ct.kind() {
                ty::ConstKind::Alias(_, alias_const) => {
                    let mut err =
                        self.dcx().struct_span_err(span, "unconstrained generic constant");

                    let const_span = alias_const.kind.def_span(self.tcx);
                    let const_ty = alias_const.type_of(self.tcx).skip_norm_wip();

                    let msg = "try adding a `where` bound";
                    if let Ok(snippet) = self.tcx.sess.source_map().span_to_snippet(const_span) {
                        let code = if const_ty == self.tcx.types.usize {
                            format!("[(); {snippet}]:")
                        } else if let ty::AliasConstKind::Anon { def_id } = alias_const.kind
                            && let Some(local_def_id) = def_id.as_local()
                            && let Some(local_body) = self.tcx.hir_maybe_body_owned_by(local_def_id)
                            && expr_needs_parens(local_body.value)
                        {
                            format!("[(); ({snippet}) as usize]:")
                        } else {
                            format!("[(); {snippet} as usize]:")
                        };

                        let suggestion_def_id = if let ObligationCauseCode::CompareImplItem {
                            trait_item_def_id,
                            ..
                        } = obligation.cause.code()
                        {
                            trait_item_def_id.as_local()
                        } else {
                            Some(obligation.cause.body_def_id)
                        };

                        if let Some(suggestion_def_id) = suggestion_def_id
                            && let Some(generics) = self.tcx.hir_get_generics(suggestion_def_id)
                        {
                            err.span_suggestion_verbose(
                                generics.tail_span_for_predicate_suggestion(),
                                msg,
                                format!("{} {code}", generics.add_where_or_trailing_comma()),
                                Applicability::MaybeIncorrect,
                            );
                        } else {
                            err.help(format!("{msg}: where {code}"));
                        };
                    } else {
                        err.help(msg);
                    }
                    Ok(err)
                }
                ty::ConstKind::Expr(_) => {
                    let err = self
                        .dcx()
                        .struct_span_err(span, format!("unconstrained generic constant `{ct}`"));
                    Ok(err)
                }
                _ => {
                    bug!("const evaluatable failed for non-alias const `{ct:?}`");
                }
            },
            _ => {
                span_bug!(
                    span,
                    "unexpected non-ConstEvaluatable predicate, this should not be reachable"
                )
            }
        }
    }
}
