use clippy_utils::diagnostics::span_lint_and_then;
use clippy_utils::msrvs::{self, Msrv};
use clippy_utils::sugg::Sugg;
use clippy_utils::ty::is_c_void;
use clippy_utils::{get_parent_expr, is_hir_ty_cfg_dependant, sym};
use rustc_errors::{Applicability, Diag};
use rustc_hir::{Expr, ExprKind, GenericArg};
use rustc_lint::LateContext;
use rustc_middle::ty::layout::LayoutOf as _;
use rustc_middle::ty::{self, Ty};

use super::CAST_PTR_ALIGNMENT;

pub(super) fn check<'tcx>(cx: &LateContext<'tcx>, expr: &Expr<'_>, cast_from: Ty<'tcx>, cast_to: Ty<'tcx>, msrv: Msrv) {
    lint_cast_ptr_alignment(cx, expr, cast_from, cast_to, msrv);
}

pub(super) fn check_cast_method(cx: &LateContext<'_>, expr: &Expr<'_>, msrv: Msrv) {
    if let ExprKind::MethodCall(method_path, self_arg, [], _) = &expr.kind
        && method_path.ident.name == sym::cast
        && let Some(generic_args) = method_path.args
        && let [GenericArg::Type(cast_to)] = generic_args.args
        // There probably is no obvious reason to do this, just to be consistent with `as` cases.
        && !is_hir_ty_cfg_dependant(cx, cast_to.as_unambig_ty())
    {
        let (cast_from, cast_to) = (cx.typeck_results().expr_ty(self_arg), cx.typeck_results().expr_ty(expr));
        lint_cast_ptr_alignment(cx, expr, cast_from, cast_to, msrv);
    }
}

fn lint_cast_ptr_alignment<'tcx>(
    cx: &LateContext<'tcx>,
    expr: &Expr<'_>,
    cast_from: Ty<'tcx>,
    cast_to: Ty<'tcx>,
    msrv: Msrv,
) {
    if let ty::RawPtr(from_ptr_ty, _) = cast_from.kind()
        && let ty::RawPtr(to_ptr_ty, _) = cast_to.kind()
        && let Ok(from_layout) = cx.layout_of(from_ptr_ty)
        && let Ok(to_layout) = cx.layout_of(to_ptr_ty)
        && from_layout.align < to_layout.align
        // with c_void, we inherently need to trust the user
        && !is_c_void(cx, from_ptr_ty)
        // when casting from a ZST, we don't know enough to properly lint
        && !from_layout.is_zst()
        && !is_used_as_unaligned(cx, expr)
        && !expr.span.in_external_macro(cx.tcx.sess.source_map())
    {
        span_lint_and_then(
            cx,
            CAST_PTR_ALIGNMENT,
            expr.span,
            format!(
                "casting from `{cast_from}` to a more-strictly-aligned pointer (`{cast_to}`) ({} < {} bytes)",
                from_layout.align.bytes(),
                to_layout.align.bytes(),
            ),
            |diag| offer_suggestion(cx, expr, diag, msrv),
        );
    }
}

fn is_used_as_unaligned(cx: &LateContext<'_>, e: &Expr<'_>) -> bool {
    let Some(parent) = get_parent_expr(cx, e) else {
        return false;
    };
    match parent.kind {
        ExprKind::MethodCall(name, self_arg, ..) if self_arg.hir_id == e.hir_id => {
            if matches!(name.ident.name, sym::read_unaligned | sym::write_unaligned)
                && let Some(def_id) = cx.typeck_results().type_dependent_def_id(parent.hir_id)
                && let Some(def_id) = cx.tcx.impl_of_assoc(def_id)
                && cx
                    .tcx
                    .type_of(def_id)
                    .instantiate_identity()
                    .skip_norm_wip()
                    .is_raw_ptr()
            {
                true
            } else {
                false
            }
        },
        ExprKind::Call(func, [arg, ..]) if arg.hir_id == e.hir_id => {
            if let ExprKind::Path(path) = &func.kind
                && let Some(def_id) = cx.qpath_res(path, func.hir_id).opt_def_id()
                && let Some(name) = cx.tcx.get_diagnostic_name(def_id)
                && matches!(
                    name,
                    sym::ptr_write_unaligned
                        | sym::ptr_read_unaligned
                        | sym::intrinsics_unaligned_volatile_load
                        | sym::intrinsics_unaligned_volatile_store
                )
            {
                true
            } else {
                false
            }
        },
        _ => false,
    }
}

fn offer_suggestion(cx: &LateContext<'_>, expr: &Expr<'_>, diag: &mut Diag<'_>, msrv: Msrv) {
    if !msrv.meets(cx, msrvs::PTR_TRY_CAST_ALIGNED) {
        return;
    }

    match expr.kind {
        ExprKind::MethodCall(method, ..) => {
            diag.span_suggestion_verbose(
                method.ident.span,
                "try checking the pointer alignment with",
                "try_cast_aligned",
                Applicability::MaybeIncorrect,
            );
        },
        ExprKind::Cast(source, _) if let ty::RawPtr(target_ty, _) = cx.typeck_results().expr_ty(expr).kind() => {
            let source = Sugg::hir(cx, source, "..").maybe_paren();
            let suggestion = format!("{source}.try_cast_aligned::<{target_ty}>()");

            diag.span_suggestion_verbose(
                expr.span,
                "try checking the pointer alignment with",
                suggestion,
                Applicability::MaybeIncorrect,
            );
        },
        _ => {},
    }
}
