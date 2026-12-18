//! `line!()`, `column!()`, and `concat!` with them, expand to calls of the `source_line`,
//! `source_column` and `source_concat` intrinsics, which are replaced by their values here,
//! before the bodies are optimized or evaluated. The bodies before this, and everything that is
//! computed from them, like borrow checking, do not change when the code only moves.

use rustc_middle::mir::interpret::{CTFE_ALLOC_SALT, Scalar};
use rustc_middle::mir::*;
use rustc_middle::ty::{self, Ty, TyCtxt};
use rustc_span::def_id::LocalDefId;
use rustc_span::{Span, Symbol, sym};

pub(crate) fn lower_source_positions<'tcx>(tcx: TyCtxt<'tcx>, body: &mut Body<'tcx>) {
    let owner = body.source.def_id().as_local();
    for block in body.basic_blocks.as_mut() {
        let terminator = &block.terminator;
        let TerminatorKind::Call { func, args, destination, target: Some(target), .. } =
            &terminator.kind
        else {
            continue;
        };
        let Some((def_id, _)) = func.const_fn_def() else { continue };
        let name: Symbol = match tcx.intrinsic(def_id).map(|i| i.name) {
            Some(ty::Intrinsic::Rustc(
                name @ (sym::source_line | sym::source_column | sym::source_concat),
            )) => name,
            _ => continue,
        };
        let span = terminator.source_info.span;
        let (line, column) = position(tcx, owner, span);
        let const_ = match name {
            sym::source_line => Const::from_scalar(tcx, Scalar::from_u32(line), tcx.types.u32),
            sym::source_column => Const::from_scalar(tcx, Scalar::from_u32(column), tcx.types.u32),
            _ => {
                let [template] = &args[..] else { continue };
                let Some(template) = template.node.constant().and_then(|c| match c.const_ {
                    Const::Val(value, _) => value.try_get_slice_bytes_for_diagnostics(tcx),
                    _ => None,
                }) else {
                    continue;
                };
                let string = fill_template(template, line, column);
                let alloc_id = tcx.allocate_bytes_dedup(string.as_bytes(), CTFE_ALLOC_SALT);
                let value = ConstValue::Slice { alloc_id, meta: string.len() as u64 };
                Const::Val(value, Ty::new_imm_ref(tcx, tcx.lifetimes.re_erased, tcx.types.str_))
            }
        };
        let (destination, target, source_info) = (*destination, *target, terminator.source_info);
        let constant = Operand::Constant(Box::new(ConstOperand { span, user_ty: None, const_ }));
        block.statements.push(Statement::new(
            source_info,
            StatementKind::Assign(Box::new((destination, Rvalue::Use(constant, WithRetag::Yes)))),
        ));
        block.terminator.kind = TerminatorKind::goto(target);
    }
}

/// The line and column of the outermost macro call that `span` comes from, like the location of a
/// panic. Reading it depends on the span of the closest enclosing definition.
fn position(tcx: TyCtxt<'_>, owner: Option<LocalDefId>, span: Span) -> (u32, u32) {
    let topmost = span.ctxt().outer_expn().expansion_cause().unwrap_or(span).data_untracked();
    let mut owner = owner;
    while let Some(def_id) = owner {
        if tcx.source_span(def_id).contains(topmost.span()) {
            break;
        }
        owner = tcx.opt_local_parent(def_id);
    }
    if owner.is_none() {
        let _ = tcx.source_span(rustc_span::def_id::CRATE_DEF_ID);
    }
    let loc = tcx.sess.source_map().lookup_char_pos(topmost.lo);
    (loc.line as u32, loc.col.0 as u32 + 1)
}

/// The template that `concat!` passes to `source_concat`: `\0L` stands for the line, `\0C` for the
/// column and `\0\0` for a NUL character.
fn fill_template(template: &[u8], line: u32, column: u32) -> String {
    let template = String::from_utf8_lossy(template);
    let mut out = String::with_capacity(template.len() + 8);
    let mut chars = template.chars();
    while let Some(c) = chars.next() {
        if c != '\0' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('L') => out.push_str(&line.to_string()),
            Some('C') => out.push_str(&column.to_string()),
            _ => out.push('\0'),
        }
    }
    out
}
