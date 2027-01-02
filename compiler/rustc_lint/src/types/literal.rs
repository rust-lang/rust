use hir::{ExprKind, Node};
use rustc_abi::{Integer, Size};
use rustc_apfloat::Float;
use rustc_apfloat::ieee::{DoubleS, HalfS, IeeeFloat, QuadS, Semantics, SingleS};
use rustc_ast as ast;
use rustc_attr_ir as attrs;
use rustc_hir as hir;
use rustc_hir::HirId;
use rustc_middle::ty;
use rustc_middle::ty::Ty;
use rustc_middle::ty::layout::IntegerExt;
use rustc_span::{Span, Symbol, bug};

use crate::LateContext;
use crate::context::LintContext;
use crate::diagnostics::{
    OnlyCastu8ToChar, OverflowingBinHex, OverflowingBinHexSign, OverflowingBinHexSignBitSub,
    OverflowingBinHexSub, OverflowingConst, OverflowingInt, OverflowingIntHelp, OverflowingLiteral,
    OverflowingUInt, OverflowingVariantDiscriminant, RangeEndpointOutOfRange, SurrogateCharCast,
    TooLargeCharCast, UseInclusiveRange,
};
use crate::types::{
    OVERFLOWING_CONSTS, OVERFLOWING_DISCRIMINANTS, OVERFLOWING_LITERALS,
    OVERFLOWING_NEGATIVE_LITERALS,
};

/// Attempts to special-case the overflowing literal lint when it occurs as a range endpoint (`expr..MAX+1`).
/// Returns `true` iff the lint was emitted.
fn lint_overflowing_range_endpoint<'tcx>(
    cx: &LateContext<'tcx>,
    lit: &hir::Lit,
    lit_val: u128,
    max: u128,
    hir_id: HirId,
    lit_span: Span,
    ty: &str,
) -> bool {
    // Look past casts to support cases like `0..256 as u8`
    let (hir_id, span) = if let Node::Expr(par_expr) = cx.tcx.parent_hir_node(hir_id)
        && let ExprKind::Cast(_, _) = par_expr.kind
    {
        (par_expr.hir_id, par_expr.span)
    } else {
        (hir_id, lit_span)
    };

    // We only want to handle exclusive (`..`) ranges,
    // which are represented as `ExprKind::Struct`.
    let Node::ExprField(field) = cx.tcx.parent_hir_node(hir_id) else {
        return false;
    };
    let Node::Expr(struct_expr) = cx.tcx.parent_hir_node(field.hir_id) else {
        return false;
    };
    let Some(range_span) = struct_expr.range_span() else {
        return false;
    };
    let ExprKind::Struct(_, [start, end], _) = &struct_expr.kind else {
        return false;
    };

    // We can suggest using an inclusive range
    // (`..=`) instead only if it is the `end` that is
    // overflowing and only by 1.
    if !(end.expr.hir_id == hir_id && lit_val - 1 == max) {
        return false;
    };

    use rustc_ast::{LitIntType, LitKind};
    let suffix = match lit.node {
        LitKind::Int(_, LitIntType::Signed(s)) => s.name_str(),
        LitKind::Int(_, LitIntType::Unsigned(s)) => s.name_str(),
        LitKind::Int(_, LitIntType::Unsuffixed) => "",
        _ => bug!(),
    };

    let sub_sugg = if span.lo() == lit_span.lo() {
        let Ok(start) = cx.sess().source_map().span_to_snippet(start.span) else {
            return false;
        };
        UseInclusiveRange::WithoutParen {
            sugg: range_span.shrink_to_lo().to(lit_span.shrink_to_hi()),
            start,
            literal: lit_val - 1,
            suffix,
        }
    } else {
        UseInclusiveRange::WithParen {
            eq_sugg: span.shrink_to_lo(),
            lit_sugg: lit_span,
            literal: lit_val - 1,
            suffix,
        }
    };

    cx.emit_span_lint(
        OVERFLOWING_LITERALS,
        range_span,
        RangeEndpointOutOfRange { ty, sub: sub_sugg },
    );

    // We've just emitted a lint, special cased for `(...)..MAX+1` ranges,
    // return `true` so the callers don't also emit a lint
    true
}

// For `isize` & `usize`, be conservative with the warnings, so that the
// warnings are consistent between 32- and 64-bit platforms.
pub(crate) fn int_ty_range(int_ty: ty::IntTy) -> (i128, i128) {
    match int_ty {
        ty::IntTy::Isize => (i64::MIN.into(), i64::MAX.into()),
        ty::IntTy::I8 => (i8::MIN.into(), i8::MAX.into()),
        ty::IntTy::I16 => (i16::MIN.into(), i16::MAX.into()),
        ty::IntTy::I32 => (i32::MIN.into(), i32::MAX.into()),
        ty::IntTy::I64 => (i64::MIN.into(), i64::MAX.into()),
        ty::IntTy::I128 => (i128::MIN, i128::MAX),
    }
}

pub(crate) fn uint_ty_range(uint_ty: ty::UintTy) -> (u128, u128) {
    let max = match uint_ty {
        ty::UintTy::Usize => u64::MAX.into(),
        ty::UintTy::U8 => u8::MAX.into(),
        ty::UintTy::U16 => u16::MAX.into(),
        ty::UintTy::U32 => u32::MAX.into(),
        ty::UintTy::U64 => u64::MAX.into(),
        ty::UintTy::U128 => u128::MAX,
    };
    (0, max)
}

fn get_bin_hex_repr(cx: &LateContext<'_>, lit: &hir::Lit) -> Option<String> {
    let src = cx.sess().source_map().span_to_snippet(lit.span).ok()?;
    let firstch = src.chars().next()?;

    if firstch == '0' {
        match src.chars().nth(1) {
            Some('x' | 'b') => return Some(src),
            _ => return None,
        }
    }

    None
}

fn report_bin_hex_error(
    cx: &LateContext<'_>,
    hir_id: HirId,
    span: Span,
    ty: attrs::IntType,
    size: Size,
    repr_str: String,
    val: u128,
    negative: bool,
) {
    let (t, actually) = match ty {
        attrs::IntType::SignedInt(t) => {
            let actually = if negative { -(size.sign_extend(val)) } else { size.sign_extend(val) };
            (t.name_str(), actually.to_string())
        }
        attrs::IntType::UnsignedInt(t) => {
            let actually = size.truncate(val);
            (t.name_str(), actually.to_string())
        }
    };
    let sign = if negative {
        OverflowingBinHexSign::Negative {
            lit: repr_str.clone(),
            dec: val,
            actually: actually.clone(),
            ty: t,
        }
    } else {
        OverflowingBinHexSign::Positive {
            lit: repr_str.clone(),
            dec: val,
            actually: actually.clone(),
            ty: t,
        }
    };
    let sub = get_type_suggestion(cx.typeck_results().node_type(hir_id), val, negative).map(
        |suggestion_ty| {
            if let Some(pos) = repr_str.chars().position(|c| c == 'i' || c == 'u') {
                let (sans_suffix, _) = repr_str.split_at(pos);
                OverflowingBinHexSub::Suggestion { span, suggestion_ty, sans_suffix }
            } else {
                OverflowingBinHexSub::Help { suggestion_ty }
            }
        },
    );
    let sign_bit_sub = (!negative)
        .then(|| {
            let ty::Int(int_ty) = cx.typeck_results().node_type(hir_id).kind() else {
                return None;
            };

            let Some(bit_width) = int_ty.bit_width() else {
                return None; // isize case
            };

            // Skip if sign bit is not set
            if (val & (1 << (bit_width - 1))) == 0 {
                return None;
            }

            let lit_no_suffix =
                if let Some(pos) = repr_str.chars().position(|c| c == 'i' || c == 'u') {
                    repr_str.split_at(pos).0
                } else {
                    &repr_str
                };

            let uint_ty = Integer::fit_unsigned(val);
            // `cast_signed` only supports equal-width integer casts.
            if uint_ty.size() == size {
                Some(OverflowingBinHexSignBitSub::CastSigned {
                    span,
                    lit_no_suffix,
                    negative_val: actually,
                    uint_ty: uint_ty.uint_ty_str(),
                    int_ty: int_ty.name_str(),
                })
            } else {
                Some(OverflowingBinHexSignBitSub::AsCast {
                    span,
                    lit_no_suffix,
                    negative_val: actually,
                    uint_ty: uint_ty.uint_ty_str(),
                    int_ty: int_ty.name_str(),
                })
            }
        })
        .flatten();

    cx.emit_span_lint(
        OVERFLOWING_LITERALS,
        span,
        OverflowingBinHex { ty: t, sign, sub, sign_bit_sub },
    )
}

// Find the "next" fitting integer and return a suggestion string
//
// No suggestion is offered for `{i,u}size`. Otherwise, we try to suggest an equal-sized type.
fn get_type_suggestion(t: Ty<'_>, val: u128, negative: bool) -> Option<&'static str> {
    match t.kind() {
        ty::Uint(ty::UintTy::Usize) | ty::Int(ty::IntTy::Isize) => None,
        ty::Uint(_) => Some(Integer::fit_unsigned(val).uint_ty_str()),
        ty::Int(_) => {
            let signed = literal_to_i128(val, negative).map(Integer::fit_signed);
            if negative {
                signed.map(Integer::int_ty_str)
            } else {
                let unsigned = Integer::fit_unsigned(val);
                Some(if let Some(signed) = signed {
                    if unsigned.size() < signed.size() {
                        unsigned.uint_ty_str()
                    } else {
                        signed.int_ty_str()
                    }
                } else {
                    unsigned.uint_ty_str()
                })
            }
        }
        _ => None,
    }
}

pub(crate) fn literal_to_abs_u128(val: i128, negative: bool) -> u128 {
    if negative {
        if val == i128::MIN {
            i128::MAX as u128 + 1
        } else {
            let (v, overflow) = val.overflowing_neg();
            if overflow {
                // This shouldn't happen, the only negative i128 that can't be represented is MIN.
                panic!("negating {val} caused an overflow, resulting in {v}")
            } else {
                v.try_into().unwrap()
            }
        }
    } else {
        val.try_into().unwrap()
    }
}

fn literal_to_i128(val: u128, negative: bool) -> Option<i128> {
    if negative {
        (val <= i128::MAX as u128 + 1).then(|| val.wrapping_neg() as i128)
    } else {
        val.try_into().ok()
    }
}

pub(crate) fn find_cast_expr<'tcx>(
    cx: &LateContext<'tcx>,
    hir_id: HirId,
) -> Option<&'tcx hir::Expr<'tcx>> {
    let Node::Expr(mut par_e) = cx.tcx.parent_hir_node(hir_id) else { return None };
    match cx.tcx.parent_hir_node(par_e.hir_id) {
        hir::Node::ExprField(field)
            if let Node::Expr(parent) = cx.tcx.parent_hir_node(field.hir_id)
                && hir::is_range_literal(parent) =>
        {
            // Handled elsewhere for more accurate wording.
            return None;
        }
        Node::Expr(parent) if let hir::ExprKind::Unary(hir::UnOp::Neg, _) = par_e.kind => {
            // `-42`, so we want to look at *that* expr's parent
            par_e = parent;
        }
        _ => {}
    }
    match par_e.kind {
        hir::ExprKind::Cast(..) => Some(par_e),
        _ => None,
    }
}

pub(crate) fn lint_cast<'tcx>(
    cx: &LateContext<'tcx>,
    par_e: &'tcx hir::Expr<'tcx>,
    v: u128,
    negative: bool,
    const_span: Option<(String, Span)>,
    variant_spans: Option<(String, Span, Span, Span)>,
) -> bool {
    let cast_ty = cx.typeck_results().expr_ty(par_e);
    match cast_ty.kind() {
        ty::Char if negative => {
            cx.emit_span_lint(
                OVERFLOWING_LITERALS,
                par_e.span,
                OnlyCastu8ToChar { span: par_e.span, literal: v },
            );
            return true;
        }
        ty::Char if v > u8::MAX.into() => {
            if v > 0x10FFFF {
                cx.emit_span_lint(
                    OVERFLOWING_LITERALS,
                    par_e.span,
                    TooLargeCharCast { literal: v },
                );
            } else if (0xD800..=0xDFFF).contains(&v) {
                cx.emit_span_lint(
                    OVERFLOWING_LITERALS,
                    par_e.span,
                    SurrogateCharCast { literal: v },
                );
            } else {
                cx.emit_span_lint(
                    OVERFLOWING_LITERALS,
                    par_e.span,
                    OnlyCastu8ToChar { span: par_e.span, literal: v },
                );
            }
            return true;
        }
        ty::Int(t) => {
            let (min, max) = int_ty_range(t);
            let max = max as u128;
            if v > literal_to_abs_u128(min, true) {
                let lit = format!("{}{v}", if negative { "-" } else { "" });
                let help = get_type_suggestion(cast_ty, v, negative)
                    .map(|suggestion_ty| OverflowingIntHelp { suggestion_ty });
                if let Some((item, value_span)) = const_span {
                    cx.emit_span_lint(
                        OVERFLOWING_CONSTS,
                        par_e.span,
                        OverflowingConst {
                            item,
                            span: par_e.span,
                            value_span,
                            ty: t.name_str(),
                            lit,
                            min,
                            max,
                            help,
                        },
                    );
                } else if let Some((item, enum_span, variant, discriminant)) = variant_spans {
                    cx.emit_span_lint(
                        OVERFLOWING_DISCRIMINANTS,
                        par_e.span,
                        OverflowingVariantDiscriminant {
                            item,
                            span: par_e.span,
                            enum_span,
                            variant,
                            discriminant,
                            ty: t.name_str(),
                            lit,
                            min,
                            max,
                            help,
                        },
                    );
                } else {
                    cx.emit_span_lint(
                        OVERFLOWING_LITERALS,
                        par_e.span,
                        OverflowingInt { ty: t.name_str(), lit, min, max, help },
                    );
                }
                return true;
            }
        }
        ty::Uint(t) if negative => {
            let (min, max) = uint_ty_range(t);
            if let Some((item, value_span)) = const_span {
                cx.emit_span_lint(
                    OVERFLOWING_CONSTS,
                    par_e.span,
                    OverflowingConst {
                        item,
                        span: par_e.span,
                        value_span,
                        ty: t.name_str(),
                        lit: format!("-{v}"),
                        min: min as i128,
                        max,
                        help: None,
                    },
                );
            } else if let Some((item, enum_span, variant, discriminant)) = variant_spans {
                cx.emit_span_lint(
                    OVERFLOWING_DISCRIMINANTS,
                    par_e.span,
                    OverflowingVariantDiscriminant {
                        item,
                        span: par_e.span,
                        enum_span,
                        variant,
                        discriminant,
                        ty: t.name_str(),
                        lit: format!("-{v}"),
                        min: min as i128,
                        max,
                        help: None,
                    },
                );
            } else {
                cx.emit_span_lint(
                    OVERFLOWING_NEGATIVE_LITERALS,
                    par_e.span,
                    OverflowingUInt { ty: t.name_str(), lit: format!("-{v}"), min, max },
                );
            }
            return true;
        }
        ty::Uint(t) => {
            let (min, max) = uint_ty_range(t);
            if v < min || v > max {
                if let Some((item, value_span)) = const_span {
                    cx.emit_span_lint(
                        OVERFLOWING_CONSTS,
                        par_e.span,
                        OverflowingConst {
                            item,
                            span: par_e.span,
                            value_span,
                            ty: t.name_str(),
                            lit: v.to_string(),
                            min: min as i128,
                            max,
                            help: None,
                        },
                    );
                } else if let Some((item, enum_span, variant, discriminant)) = variant_spans {
                    cx.emit_span_lint(
                        OVERFLOWING_DISCRIMINANTS,
                        par_e.span,
                        OverflowingVariantDiscriminant {
                            item,
                            span: par_e.span,
                            enum_span,
                            variant,
                            discriminant,
                            ty: t.name_str(),
                            lit: v.to_string(),
                            min: min as i128,
                            max,
                            help: None,
                        },
                    );
                } else {
                    cx.emit_span_lint(
                        OVERFLOWING_LITERALS,
                        par_e.span,
                        OverflowingUInt { ty: t.name_str(), lit: v.to_string(), min, max },
                    );
                }
                return true;
            }
        }
        _ => {}
    }
    false
}

fn lint_int_literal<'tcx>(
    cx: &LateContext<'tcx>,
    hir_id: HirId,
    span: Span,
    lit: &hir::Lit,
    t: ty::IntTy,
    v: u128,
    surrounding_negation: Option<Span>,
) {
    let int_type = t.normalize(cx.sess().target.pointer_width);
    let (min, max) = int_ty_range(int_type);
    let max = max as u128;
    let negative = surrounding_negation.is_some();

    if let Some(par_e) = find_cast_expr(cx, hir_id)
        && lint_cast(cx, par_e, v, negative, None, None)
    {
        return;
    }
    if (negative && v > max + 1) || (!negative && v > max) {
        // Detect literal value out of range [min, max] inclusive
        // avoiding use of -min to prevent overflow/panic
        if let Some(repr_str) = get_bin_hex_repr(cx, lit) {
            report_bin_hex_error(
                cx,
                hir_id,
                span,
                attrs::IntType::SignedInt(t),
                Integer::from_int_ty(cx, t).size(),
                repr_str,
                v,
                negative,
            );
            return;
        }

        if lint_overflowing_range_endpoint(cx, lit, v, max, hir_id, span, t.name_str()) {
            // The overflowing literal lint was emitted by `lint_overflowing_range_endpoint`.
            return;
        }

        let span = surrounding_negation.unwrap_or(span);
        let lit = cx
            .sess()
            .source_map()
            .span_to_snippet(span)
            .unwrap_or_else(|_| if negative { format!("-{v}") } else { v.to_string() });
        let help = get_type_suggestion(cx.typeck_results().node_type(hir_id), v, negative)
            .map(|suggestion_ty| OverflowingIntHelp { suggestion_ty });

        cx.emit_span_lint(
            OVERFLOWING_LITERALS,
            span,
            OverflowingInt { ty: t.name_str(), lit, min, max, help },
        );
    }
}

fn lint_uint_literal<'tcx>(
    cx: &LateContext<'tcx>,
    hir_id: HirId,
    span: Span,
    lit: &hir::Lit,
    t: ty::UintTy,
) {
    let uint_type = t.normalize(cx.sess().target.pointer_width);
    let (min, max) = uint_ty_range(uint_type);
    let lit_val: u128 = match lit.node {
        // _v is u8, within range by definition
        ast::LitKind::Byte(_v) => return,
        ast::LitKind::Int(v, _) => v.get(),
        _ => bug!(),
    };

    if let Some(par_e) = find_cast_expr(cx, hir_id)
        && lint_cast(cx, par_e, lit_val, false, None, None)
    {
        return;
    }
    if lit_val < min || lit_val > max {
        if lint_overflowing_range_endpoint(cx, lit, lit_val, max, hir_id, span, t.name_str()) {
            // The overflowing literal lint was emitted by `lint_overflowing_range_endpoint`.
            return;
        }
        if let Some(repr_str) = get_bin_hex_repr(cx, lit) {
            report_bin_hex_error(
                cx,
                hir_id,
                span,
                attrs::IntType::UnsignedInt(t),
                Integer::from_uint_ty(cx, t).size(),
                repr_str,
                lit_val,
                false,
            );
            return;
        }
        cx.emit_span_lint(
            OVERFLOWING_LITERALS,
            span,
            OverflowingUInt {
                ty: t.name_str(),
                lit: cx
                    .sess()
                    .source_map()
                    .span_to_snippet(lit.span)
                    .unwrap_or_else(|_| lit_val.to_string()),
                min,
                max,
            },
        );
    }
}

/// `None` if `v` does not parse as the float type, otherwise indicates whether a literal rounds
/// to infinity.
fn float_is_infinite<S: Semantics>(v: Symbol) -> Option<bool> {
    let x: IeeeFloat<S> = v.as_str().parse().ok()?;
    Some(x.is_infinite())
}

pub(crate) fn lint_literal<'tcx>(
    cx: &LateContext<'tcx>,
    hir_id: HirId,
    span: Span,
    lit: &hir::Lit,
    surrounding_negation: Option<Span>,
) {
    match cx.typeck_results().node_type(hir_id).kind() {
        ty::Int(t) => {
            match lit.node {
                ast::LitKind::Int(v, ast::LitIntType::Signed(_) | ast::LitIntType::Unsuffixed) => {
                    lint_int_literal(cx, hir_id, span, lit, t, v.get(), surrounding_negation)
                }
                _ => bug!(),
            };
        }
        ty::Uint(t) => {
            assert!(surrounding_negation.is_none());
            lint_uint_literal(cx, hir_id, span, lit, t)
        }
        ty::Float(t) => {
            let ast::LitKind::Float(v, _) = lit.node else {
                bug!();
            };

            let is_infinite = match t {
                ty::FloatTy::F16 => float_is_infinite::<HalfS>(v),
                ty::FloatTy::F32 => float_is_infinite::<SingleS>(v),
                ty::FloatTy::F64 => float_is_infinite::<DoubleS>(v),
                ty::FloatTy::F128 => float_is_infinite::<QuadS>(v),
            };

            if is_infinite == Some(true) {
                cx.emit_span_lint(
                    OVERFLOWING_LITERALS,
                    span,
                    OverflowingLiteral {
                        ty: t.name_str(),
                        lit: cx
                            .sess()
                            .source_map()
                            .span_to_snippet(lit.span)
                            .unwrap_or_else(|_| v.to_string()),
                    },
                );
            }
        }
        _ => {}
    }
}
