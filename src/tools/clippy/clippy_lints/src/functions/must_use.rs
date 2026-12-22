use hir::FnSig;
use rustc_attr_ir::{AttributesList, find_attr};
use rustc_errors::Applicability;
use rustc_hir::def::Res;
use rustc_hir::def_id::DefIdSet;
use rustc_hir::{self as hir, QPath};
use rustc_lint::unused::must_use::MustUsePath;
use rustc_lint::{LateContext, LintContext as _};
use rustc_middle::ty::{self, Ty};
use rustc_span::{Span, Symbol, sym};

use clippy_utils::attrs::is_proc_macro;
use clippy_utils::diagnostics::{span_lint_and_sugg, span_lint_and_then};
use clippy_utils::source::snippet_indent;
use clippy_utils::ty::{describe_must_use_type, opt_must_use_path};
use clippy_utils::visitors::for_each_expr_without_closures;
use clippy_utils::{is_entrypoint_fn, is_lint_allowed, return_ty, trait_ref_of_method};

use core::ops::ControlFlow;

use super::{DOUBLE_MUST_USE, MUST_USE_CANDIDATE, MUST_USE_UNIT, MUST_USE_WITHOUT_REASON};

pub(super) fn check_item<'tcx>(cx: &LateContext<'tcx>, item: &'tcx hir::Item<'_>) {
    let attrs = cx.tcx.hir_attrs(item.hir_id());
    let attr = find_attr!(cx.tcx, item.hir_id(), MustUse { span, reason } => (span, reason));
    if let hir::ItemKind::Fn {
        ref sig,
        body: ref body_id,
        ident,
        ..
    } = item.kind
        && !item.span.in_external_macro(cx.sess().source_map())
    {
        let is_public = cx.effective_visibilities.is_exported(item.owner_id.def_id);
        let fn_header_span = item.span.with_hi(sig.decl.output.span().hi());
        if let Some((attr_span, reason)) = attr {
            let is_needless_must_use = check_needless_must_use(
                cx,
                sig.decl,
                item.owner_id,
                fn_header_span,
                *attr_span,
                *reason,
                attrs,
                sig,
            );
            if !is_needless_must_use {
                check_must_use_without_reason(cx, *attr_span, *reason);
            }
        } else if is_public && !is_proc_macro(attrs) && !find_attr!(attrs, NoMangle(..)) {
            check_must_use_candidate(
                cx,
                sig.decl,
                cx.tcx.hir_body(*body_id),
                item.span,
                ident.span,
                item.owner_id,
                "this function could have a `#[must_use]` attribute",
            );
        }
    }
}

pub(super) fn check_impl_item<'tcx>(cx: &LateContext<'tcx>, item: &'tcx hir::ImplItem<'_>) {
    if let hir::ImplItemKind::Fn(ref sig, ref body_id) = item.kind
        && !item.span.in_external_macro(cx.sess().source_map())
    {
        let is_public = cx.effective_visibilities.is_exported(item.owner_id.def_id);
        let fn_header_span = item.span.with_hi(sig.decl.output.span().hi());
        let attrs = cx.tcx.hir_attrs(item.hir_id());
        let attr = find_attr!(cx.tcx, item.hir_id(), MustUse { span, reason } => (span, reason));
        if let Some((attr_span, reason)) = attr {
            let is_needless_must_use = check_needless_must_use(
                cx,
                sig.decl,
                item.owner_id,
                fn_header_span,
                *attr_span,
                *reason,
                attrs,
                sig,
            );
            if !is_needless_must_use {
                check_must_use_without_reason(cx, *attr_span, *reason);
            }
        } else if is_public && !is_proc_macro(attrs) && trait_ref_of_method(cx, item.owner_id).is_none() {
            check_must_use_candidate(
                cx,
                sig.decl,
                cx.tcx.hir_body(*body_id),
                item.span,
                item.ident.span,
                item.owner_id,
                "this method could have a `#[must_use]` attribute",
            );
        }
    }
}

pub(super) fn check_trait_item<'tcx>(cx: &LateContext<'tcx>, item: &'tcx hir::TraitItem<'_>) {
    if let hir::TraitItemKind::Fn(ref sig, ref eid) = item.kind
        && !item.span.in_external_macro(cx.sess().source_map())
    {
        let is_public = cx.effective_visibilities.is_exported(item.owner_id.def_id);
        let fn_header_span = item.span.with_hi(sig.decl.output.span().hi());

        let attrs = cx.tcx.hir_attrs(item.hir_id());
        let attr = find_attr!(cx.tcx, item.hir_id(), MustUse { span, reason } => (span, reason));
        if let Some((attr_span, reason)) = attr {
            let is_needless_must_use = check_needless_must_use(
                cx,
                sig.decl,
                item.owner_id,
                fn_header_span,
                *attr_span,
                *reason,
                attrs,
                sig,
            );
            if !is_needless_must_use {
                check_must_use_without_reason(cx, *attr_span, *reason);
            }
        } else if let hir::TraitFn::Provided(eid) = *eid {
            let body = cx.tcx.hir_body(eid);
            if attr.is_none() && is_public && !is_proc_macro(attrs) {
                check_must_use_candidate(
                    cx,
                    sig.decl,
                    body,
                    item.span,
                    item.ident.span,
                    item.owner_id,
                    "this method could have a `#[must_use]` attribute",
                );
            }
        }
    }
}

// FIXME: needs to be an EARLY LINT. all attribute lints should be
#[expect(clippy::too_many_arguments)]
fn check_needless_must_use(
    cx: &LateContext<'_>,
    decl: &hir::FnDecl<'_>,
    item_id: hir::OwnerId,
    fn_header_span: Span,
    attr_span: Span,
    reason: Option<Symbol>,
    attrs: Option<&AttributesList<'_>>,
    sig: &FnSig<'_>,
) -> bool {
    let attrs = attrs.unwrap_or(AttributesList::EMPTY).attributes();
    if attr_span.from_expansion() {
        return false;
    }
    if returns_unit(decl) {
        span_lint_and_then(
            cx,
            MUST_USE_UNIT,
            fn_header_span,
            "this unit-returning function has a `#[must_use]` attribute",
            |diag| {
                // When there are multiple attributes, it is not sufficient to simply make `must_use` empty, see
                // issue #12320.
                // FIXME(jdonszelmann): this used to give a machine-applicable fix. However, it was super fragile,
                // honestly looked incorrect, and is a little hard to support for a little bit now. Some day this
                // could be re-added.
                if attrs.len() == 1 {
                    diag.span_suggestion(attr_span, "remove the attribute", "", Applicability::MachineApplicable);
                } else {
                    diag.span_help(attr_span, "remove `must_use`");
                }
            },
        );
        return true;
    } else if reason.is_none()
        && let Some(return_must_use_path) = opt_must_use_path(cx, return_ty(cx, item_id))
    {
        // Ignore async functions unless Future::Output type is a must_use type
        if sig.header.is_async()
            && let Some(future_ty) = cx.tcx.get_impl_future_output_ty(return_ty(cx, item_id))
            && opt_must_use_path(cx, future_ty).is_none()
        {
            return false;
        }

        span_lint_and_then(
            cx,
            DOUBLE_MUST_USE,
            fn_header_span,
            "this function has a `#[must_use]` attribute with no message, but returns a type already considered as `#[must_use]`",
            |diag| {
                // Add info about the reason why the return type is `#[must_use]` if it is a compound type.
                if !matches!(return_must_use_path, MustUsePath::Def(..)) {
                    diag.span_note(
                        sig.decl.output.span(),
                        format!(
                            "the return type is {}",
                            describe_must_use_type(cx, &return_must_use_path)
                        ),
                    );
                }
                // When there are multiple attributes, it is not sufficient to simply make `must_use` empty, see
                // issue #12320.
                // FIXME(jdonszelmann): this used to give a machine-applicable fix. However, it was super fragile,
                // honestly looked incorrect, and is a little hard to support for a little bit now. Some day this
                // could be re-added.
                if attrs.len() == 1 {
                    diag.span_suggestion(attr_span, "remove the attribute", "", Applicability::MachineApplicable);
                } else {
                    diag.span_help(attr_span, "remove `must_use`");
                }
                diag.note("alternatively, you may add an explicit reason to the `must_use` attribute");
            },
        );
        return true;
    }

    false
}

/// Checks for `must_use` usage without a reason
fn check_must_use_without_reason(cx: &LateContext<'_>, attr_span: Span, reason: Option<Symbol>) {
    if reason.is_some() || attr_span.from_expansion() {
        return;
    }

    span_lint_and_sugg(
        cx,
        MUST_USE_WITHOUT_REASON,
        attr_span,
        "`#[must_use]` attribute without a reason",
        "add a reason why the value must be used",
        "#[must_use = \"<REASON>\"]".to_string(),
        Applicability::HasPlaceholders,
    );
}

fn check_must_use_candidate<'tcx>(
    cx: &LateContext<'tcx>,
    decl: &'tcx hir::FnDecl<'_>,
    body: &'tcx hir::Body<'_>,
    item_span: Span,
    ident_span: Span,
    item_id: hir::OwnerId,
    msg: &'static str,
) {
    if has_mutable_arg(cx, body)
        || mutates_static(cx, body)
        || returns_unit(decl)
        || !cx.effective_visibilities.is_exported(item_id.def_id)
        || opt_must_use_path(cx, return_ty(cx, item_id)).is_some()
        || item_span.from_expansion()
        || is_entrypoint_fn(cx, item_id.def_id.to_def_id())
    {
        return;
    }
    let hir_id = cx.tcx.local_def_id_to_hir_id(item_id.def_id);
    span_lint_and_then(cx, MUST_USE_CANDIDATE, ident_span, msg, |diag| {
        let indent = snippet_indent(cx, item_span).unwrap_or_default();
        // Suggest a reason as well, otherwise `must_use_without_reason` fires on the result.
        let (sugg, applicability) = if is_lint_allowed(cx, MUST_USE_WITHOUT_REASON, hir_id) {
            (format!("#[must_use]\n{indent}"), Applicability::MachineApplicable)
        } else {
            (
                format!("#[must_use = \"<REASON>\"]\n{indent}"),
                Applicability::HasPlaceholders,
            )
        };
        diag.span_suggestion(item_span.shrink_to_lo(), "add the attribute", sugg, applicability);
    });
}

fn returns_unit(decl: &hir::FnDecl<'_>) -> bool {
    match decl.output {
        hir::FnRetTy::DefaultReturn(_) => true,
        hir::FnRetTy::Return(ty) => match ty.kind {
            hir::TyKind::Tup(tys) => tys.is_empty(),
            hir::TyKind::Never => true,
            _ => false,
        },
    }
}

fn has_mutable_arg(cx: &LateContext<'_>, body: &hir::Body<'_>) -> bool {
    let mut tys = DefIdSet::default();
    body.params.iter().any(|param| is_mutable_pat(cx, param.pat, &mut tys))
}

fn is_mutable_pat(cx: &LateContext<'_>, pat: &hir::Pat<'_>, tys: &mut DefIdSet) -> bool {
    if let hir::PatKind::Wild = pat.kind {
        return false; // ignore `_` patterns
    }
    cx.tcx.has_typeck_results(pat.hir_id.owner.def_id)
        && is_mutable_ty(cx, cx.tcx.typeck(pat.hir_id.owner.def_id).pat_ty(pat), tys)
}

fn is_mutable_ty<'tcx>(cx: &LateContext<'tcx>, ty: Ty<'tcx>, tys: &mut DefIdSet) -> bool {
    match ty.kind() {
        // primitive types are never mutable
        ty::Bool | ty::Char | ty::Int(_) | ty::Uint(_) | ty::Float(_) | ty::Str => false,
        ty::Adt(adt, args) => {
            tys.insert(adt.did()) && !ty.is_freeze(cx.tcx, cx.typing_env())
                || matches!(cx.tcx.get_diagnostic_name(adt.did()), Some(sym::Rc | sym::Arc))
                    && args.types().any(|ty| is_mutable_ty(cx, ty, tys))
        },
        ty::Tuple(args) => args.iter().any(|ty| is_mutable_ty(cx, ty, tys)),
        ty::Array(ty, _) | ty::Slice(ty) => is_mutable_ty(cx, ty, tys),
        ty::RawPtr(ty, mutbl) | ty::Ref(_, ty, mutbl) => mutbl == hir::Mutability::Mut || is_mutable_ty(cx, ty, tys),
        // calling something constitutes a side effect, so return true on all callables
        // also never calls need not be used, so return true for them, too
        _ => true,
    }
}

fn is_mutated_static(e: &hir::Expr<'_>) -> bool {
    use hir::ExprKind::{Field, Index, Path};

    match e.kind {
        Path(QPath::Resolved(_, path)) => !matches!(path.res, Res::Local(_)),
        Path(_) => true,
        Field(inner, _) | Index(inner, _, _) => is_mutated_static(inner),
        _ => false,
    }
}

fn mutates_static<'tcx>(cx: &LateContext<'tcx>, body: &'tcx hir::Body<'_>) -> bool {
    for_each_expr_without_closures(body.value, |e| {
        use hir::ExprKind::{AddrOf, Assign, AssignOp, Call, MethodCall};

        match e.kind {
            Call(_, args) => {
                let mut tys = DefIdSet::default();
                for arg in args {
                    if cx.tcx.has_typeck_results(arg.hir_id.owner.def_id)
                        && is_mutable_ty(cx, cx.tcx.typeck(arg.hir_id.owner.def_id).expr_ty(arg), &mut tys)
                        && is_mutated_static(arg)
                    {
                        return ControlFlow::Break(());
                    }
                    tys.clear();
                }
                ControlFlow::Continue(())
            },
            MethodCall(_, receiver, args, _) => {
                let mut tys = DefIdSet::default();
                for arg in std::iter::once(receiver).chain(args.iter()) {
                    if cx.tcx.has_typeck_results(arg.hir_id.owner.def_id)
                        && is_mutable_ty(cx, cx.tcx.typeck(arg.hir_id.owner.def_id).expr_ty(arg), &mut tys)
                        && is_mutated_static(arg)
                    {
                        return ControlFlow::Break(());
                    }
                    tys.clear();
                }
                ControlFlow::Continue(())
            },
            Assign(target, ..) | AssignOp(_, target, _) | AddrOf(_, hir::Mutability::Mut, target)
                if is_mutated_static(target) =>
            {
                ControlFlow::Break(())
            },
            _ => ControlFlow::Continue(()),
        }
    })
    .is_some()
}
