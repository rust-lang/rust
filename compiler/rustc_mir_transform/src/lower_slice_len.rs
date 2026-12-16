//! This pass lowers calls to core::slice::len to PtrMetadata op + len assume.
//! It should run before inlining!

use rustc_hir::def_id::DefId;
use rustc_index::IndexVec;
use rustc_middle::mir::*;
use rustc_middle::ty::TyCtxt;

use crate::PassPolicy;

pub(super) struct LowerSliceLenCalls;

impl<'tcx> crate::MirPass<'tcx> for LowerSliceLenCalls {
    fn policy(&self, ctx: &crate::PassCtx<'_>) -> PassPolicy {
        PassPolicy::optional(ctx.mir_opt_level() >= 1)
    }

    fn run_pass(&self, tcx: TyCtxt<'tcx>, body: &mut Body<'tcx>) {
        let language_items = tcx.lang_items();
        let Some(slice_len_fn_item_def_id) = language_items.slice_len_fn() else {
            // there is no lang item to compare to :)
            return;
        };
        let Some(max_slice_len_def_id) = language_items.max_slice_len() else {
            return;
        };

        // The one successor remains unchanged, so no need to invalidate
        let basic_blocks = body.basic_blocks.as_mut_preserves_cfg();
        for block in basic_blocks {
            // lower `<[_]>::len` calls
            lower_slice_len_call(
                tcx,
                block,
                &mut body.local_decls,
                slice_len_fn_item_def_id,
                max_slice_len_def_id,
            );
        }
    }
}

fn lower_slice_len_call<'tcx>(
    tcx: TyCtxt<'tcx>,
    block: &mut BasicBlockData<'tcx>,
    local_decls: &mut IndexVec<Local, LocalDecl<'tcx>>,
    slice_len_fn_item_def_id: DefId,
    max_slice_len_def_id: DefId,
) {
    let terminator = &block.terminator;
    if let TerminatorKind::Call {
        func,
        args,
        destination,
        target: Some(bb),
        call_source: CallSource::Normal,
        ..
    } = &terminator.kind
        // some heuristics for fast rejection
        && let [arg] = &args[..]
        && let Some((fn_def_id, fn_args)) = func.const_fn_def()
        && fn_def_id == slice_len_fn_item_def_id
    {
        // perform modifications from something like:
        //     _5 = core::slice::<impl [u8]>::len(move _6) -> bb1
        // into:
        //     _10 = PtrMetadata(move _6)
        //     _11 = Le(copy _10, const <u8 as SizedTypeProperties>::MAX_SLICE_LEN)
        //     assume(move _11)
        //     _5 = move _10
        //     goto bb1

        let source_info = terminator.source_info;
        // create _10 temp
        let len = local_decls.push(LocalDecl::with_source_info(tcx.types.usize, source_info));
        // create _11 temp
        let in_range = local_decls.push(LocalDecl::with_source_info(tcx.types.bool, source_info));

        let stmts = [
            StatementKind::StorageLive(len), // mark _10 alive
            // _10 = PtrMetadata(move _6)
            StatementKind::Assign(Box::new((
                len.into(),
                Rvalue::UnaryOp(UnOp::PtrMetadata, arg.node.clone()),
            ))),
            StatementKind::StorageLive(in_range), // mark _11 alive
            // _11 = Le(copy _10, const <u8 as SizedTypeProperties>::MAX_SLICE_LEN)
            StatementKind::Assign(Box::new((
                in_range.into(),
                Rvalue::BinaryOp(
                    BinOp::Le,
                    Box::new((
                        Operand::Copy(len.into()),
                        Operand::unevaluated_constant(
                            tcx,
                            max_slice_len_def_id,
                            fn_args,
                            source_info.span,
                        ),
                    )),
                ),
            ))),
            // assume(move _11)
            StatementKind::Intrinsic(Box::new(NonDivergingIntrinsic::Assume(Operand::Move(
                in_range.into(),
            )))),
            StatementKind::StorageDead(in_range), // mark _11 dead
            // _5 = move _10
            StatementKind::Assign(Box::new((
                *destination,
                Rvalue::Use(Operand::Move(len.into()), WithRetag::No),
            ))),
            StatementKind::StorageDead(len), // mark _10 dead
        ];

        block.statements.extend(stmts.map(|kind| Statement::new(source_info, kind)));
        block.terminator.kind = TerminatorKind::goto(*bb);
    }
}
