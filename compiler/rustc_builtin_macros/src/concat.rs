use rustc_ast::tokenstream::TokenStream;
use rustc_ast::{ExprKind, LitKind, UnOp};
use rustc_expand::base::{DummyResult, ExpandResult, ExtCtxt, MacEager, MacroExpanderResult};
use rustc_session::diagnostics::report_lit_error;
use rustc_span::{Symbol, sym};

use crate::diagnostics;
use crate::util::get_exprs_from_tts;

pub(crate) fn expand_concat(
    cx: &mut ExtCtxt<'_>,
    sp: rustc_span::Span,
    tts: TokenStream,
) -> MacroExpanderResult<'static> {
    let ExpandResult::Ready(mac) = get_exprs_from_tts(cx, tts) else {
        return ExpandResult::Retry(());
    };
    let es = match mac {
        Ok(es) => es,
        Err(guar) => return ExpandResult::Ready(DummyResult::any(sp, guar)),
    };
    let mut accumulator = String::new();
    // Parts between the numbers of `line!()` and `column!()` that are left to THIR.
    let mut late_parts = vec![];
    let late = !cx.force_mode && crate::source_util::late_position_available(cx);
    let mut missing_literal = vec![];
    let mut guar = None;
    for e in es {
        match e.kind {
            ExprKind::Lit(token_lit) => match LitKind::from_token_lit(token_lit) {
                Ok(LitKind::Str(s, _) | LitKind::Float(s, _)) => {
                    accumulator.push_str(s.as_str());
                }
                Ok(LitKind::Char(c)) => {
                    accumulator.push(c);
                }
                Ok(LitKind::Int(i, _)) => {
                    match late_position(cx, e.span, i.get()).filter(|_| late) {
                        Some(intrinsic) => late_parts.push((
                            std::mem::take(&mut accumulator),
                            u8::from(intrinsic == sym::source_column),
                        )),
                        None => accumulator.push_str(&i.to_string()),
                    }
                }
                Ok(LitKind::Bool(b)) => {
                    accumulator.push_str(&b.to_string());
                }
                Ok(LitKind::CStr(..)) => {
                    guar = Some(cx.dcx().emit_err(diagnostics::ConcatCStrLit { span: e.span }));
                }
                Ok(LitKind::Byte(..) | LitKind::ByteStr(..)) => {
                    guar = Some(cx.dcx().emit_err(diagnostics::ConcatBytestr { span: e.span }));
                }
                Ok(LitKind::Err(guarantee)) => {
                    guar = Some(guarantee);
                }
                Err(err) => {
                    guar = Some(report_lit_error(&cx.sess.psess, err, e.span));
                }
            },
            // We also want to allow negative numeric literals.
            ExprKind::Unary(UnOp::Neg, ref expr) if let ExprKind::Lit(token_lit) = expr.kind => {
                match LitKind::from_token_lit(token_lit) {
                    Ok(LitKind::Int(i, _)) => accumulator.push_str(&format!("-{i}")),
                    Ok(LitKind::Float(f, _)) => accumulator.push_str(&format!("-{f}")),
                    Err(err) => {
                        guar = Some(report_lit_error(&cx.sess.psess, err, e.span));
                    }
                    _ => missing_literal.push(e.span),
                }
            }
            ExprKind::IncludedBytes(..) => {
                cx.dcx().emit_err(diagnostics::ConcatBytestr { span: e.span });
            }
            ExprKind::Err(guarantee) => {
                guar = Some(guarantee);
            }
            ExprKind::Dummy => cx.dcx().span_bug(e.span, "concatenating `ExprKind::Dummy`"),
            _ => {
                missing_literal.push(e.span);
            }
        }
    }

    ExpandResult::Ready(if !missing_literal.is_empty() {
        let guar = cx.dcx().emit_err(diagnostics::ConcatMissingLiteral { spans: missing_literal });
        DummyResult::any(sp, guar)
    } else if let Some(guar) = guar {
        DummyResult::any(sp, guar)
    } else if !late_parts.is_empty() {
        // `source_concat(template)`, replaced by the string before the MIR is optimized.
        let sp = cx.with_def_site_ctxt(sp);
        let escape = |s: &str| s.replace('\0', "\0\0");
        let mut template = String::new();
        for (part, kind) in late_parts {
            template.push_str(&escape(&part));
            template.push_str(if kind == 0 { "\0L" } else { "\0C" });
        }
        template.push_str(&escape(&accumulator));
        let path = cx.std_path(sp, &[sym::intrinsics, sym::source_concat]);
        let args = thin_vec::thin_vec![cx.expr_str(sp, Symbol::intern(&template))];
        MacEager::expr(cx.expr_call_global(sp, path, args))
    } else {
        let sp = cx.with_def_site_ctxt(sp);
        MacEager::expr(cx.expr_str(sp, Symbol::intern(&accumulator)))
    })
}

/// Whether `span` is the literal of an eagerly expanded `line!()` or `column!()` whose value
/// THIR computes the same from the outermost call of this `concat!`. Returns the intrinsic.
fn late_position(cx: &ExtCtxt<'_>, span: rustc_span::Span, value: u128) -> Option<Symbol> {
    let intrinsic = *cx.late_positions.get(&span.ctxt().outer_expn())?;
    let topmost = cx.expansion_cause()?;
    let loc = cx.source_map().lookup_char_pos(topmost.lo());
    let here = if intrinsic == sym::source_line { loc.line } else { loc.col.0 + 1 };
    (here as u128 == value).then_some(intrinsic)
}
