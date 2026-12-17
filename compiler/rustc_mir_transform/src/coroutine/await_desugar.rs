use rustc_abi::FieldIdx;
use rustc_ast::Mutability;
use rustc_attr_ir::LangItem;
use rustc_middle::mir::visit::Visitor;
use rustc_middle::mir::{
    BasicBlock, BasicBlockData, Body, BorrowKind, CallSource, Local, Location, MirDumper,
    MutBorrowKind, Operand, Place, Rvalue, SourceInfo, SwitchTargets, Terminator, TerminatorKind,
    UnwindAction, WithRetag,
};
use rustc_middle::ty::{self, Ty, TyCtxt, Unnormalized};
use rustc_span::Span;
use tracing::instrument;

use crate::PassPolicy;
use crate::patch::MirPatch;

/// Desugar all await terminators in the body
pub(crate) struct AwaitDesugar;

impl<'tcx> crate::MirPass<'tcx> for AwaitDesugar {
    #[instrument(level = "debug", skip(self, tcx, body), ret)]
    fn run_pass(&self, tcx: TyCtxt<'tcx>, body: &mut Body<'tcx>) {
        if body.coroutine.is_none() {
            return;
        }

        if let Some(dumper) = MirDumper::new(tcx, "await_desugar_before", body) {
            dumper.dump_mir(body);
        }

        let mut collect_visitor = CollectAwaitsVisitor { awaits: Vec::new() };
        collect_visitor.visit_body(body);
        let awaits = collect_visitor.awaits;

        for await_point in awaits {
            desugar_await(tcx, body, await_point);
        }

        if let Some(dumper) = MirDumper::new(tcx, "await_desugar_resume", body) {
            dumper.dump_mir(body);
        }
    }

    fn policy(&self, _ctx: &crate::PassCtx<'_>) -> PassPolicy {
        PassPolicy::Required
    }
}

/// ```ignore (pseudo-rust)
/// // 1
/// let awaitee = <value>;
/// // 2
/// loop {
///     // 3
///     let awaitee_ref = &mut awaitee;
///     let awaitee_pin = <::std::pin::Pin>::new_unchecked(awaitee_ref);
///     // 4
///     let cx = ::std::future::get_context(task_context);
///     // 5
///     let poll = ::std::future::Future::poll(awaitee_pin, cx);
///     // 6
///     match poll {
///         // 7
///         ready => break ready.0,
///         // 8
///         pending => yield (),
///         // 9
///         _ => unreachable,
///     }
/// }
/// ```
fn desugar_await<'tcx>(tcx: TyCtxt<'tcx>, body: &mut Body<'tcx>, await_data: Await<'tcx>) {
    let dummy_terminator =
        Terminator { source_info: await_data.source_info, kind: TerminatorKind::Unreachable };

    // 1: Get the awaitee
    let awaitee = await_data.awaitee.place().unwrap();

    // Collect all the types we'll need
    let awaitee_ty = awaitee.ty(&body.local_decls, tcx).ty;
    let future_output_projection_ty = Ty::new_projection(
        tcx,
        ty::IsRigid::No,
        tcx.require_lang_item(LangItem::FutureOutput, await_data.span()),
        [awaitee_ty],
    );
    let future_output_ty = tcx.normalize_erasing_regions(
        body.typing_env(tcx),
        Unnormalized::new(future_output_projection_ty),
    );
    let awaitee_ref_ty = Ty::new_mut_ref(tcx, tcx.lifetimes.re_erased, awaitee_ty);
    let awaitee_pin_ty =
        Ty::new_pinned_ref(tcx, tcx.lifetimes.re_erased, awaitee_ty, Mutability::Mut);
    let context_mut_ref_ty = Ty::new_task_context(tcx); // &mut Context<'_>
    let poll_did = tcx.require_lang_item(LangItem::Poll, await_data.span());
    let poll_adt_def = tcx.adt_def(poll_did);
    let poll_args = tcx.mk_args(&[future_output_ty.into()]);
    let poll_ty = Ty::new_adt(tcx, poll_adt_def, poll_args);
    let discriminant_ty = poll_ty.discriminant_ty(tcx);

    let mut patch = MirPatch::new(body);

    let pin_awaitee_block = await_data.location.block;
    let get_context_block = patch.new_block(BasicBlockData::new(dummy_terminator.clone(), false));
    let poll_block = patch.new_block(BasicBlockData::new(dummy_terminator.clone(), false));
    let poll_switch_block = patch.new_block(BasicBlockData::new(dummy_terminator.clone(), false));
    let ready_block = patch.new_block(BasicBlockData::new(dummy_terminator.clone(), false));
    let pending_block = patch.new_block(BasicBlockData::new(dummy_terminator.clone(), false));
    let otherwise_block = patch.new_block(BasicBlockData::new(dummy_terminator.clone(), false));

    // 3: Pin the awaitee
    let awaitee_ref = patch.new_temp(awaitee_ref_ty, await_data.span());
    // FIXME: StorageLive
    let awaitee_pin = patch.new_temp(awaitee_pin_ty, await_data.span());
    // FIXME: StorageLive
    patch.add_assign(
        Location { block: pin_awaitee_block, statement_index: 0 },
        Place::from(awaitee_ref),
        Rvalue::Ref(
            tcx.lifetimes.re_erased,
            BorrowKind::Mut { kind: MutBorrowKind::Default },
            awaitee,
        ),
    );
    patch.patch_terminator(
        pin_awaitee_block,
        TerminatorKind::Call {
            func: Operand::function_handle(
                tcx,
                tcx.require_lang_item(LangItem::PinNewUnchecked, await_data.span()),
                &[awaitee_ref_ty.into()],
                await_data.span(),
            ),
            args: vec![rustc_span::respan(await_data.span(), Operand::Move(awaitee_ref.into()))]
                .into_boxed_slice(),
            destination: awaitee_pin.into(),
            target: Some(get_context_block),
            unwind: UnwindAction::Continue,
            call_source: CallSource::Misc,
            fn_span: await_data.span(),
        },
    );

    // 4: Get context `cx`
    let cx = patch.new_temp(context_mut_ref_ty, await_data.span());
    // FIXME: StorageLive
    let resume_ty_arg = Place::from(Local::arg(1));
    patch.patch_terminator(
        get_context_block,
        TerminatorKind::Call {
            func: Operand::function_handle(
                tcx,
                tcx.require_lang_item(LangItem::GetContext, await_data.span()),
                &[tcx.lifetimes.re_erased.into(), tcx.lifetimes.re_erased.into()],
                await_data.span(),
            ),
            args: vec![rustc_span::respan(await_data.span(), Operand::Copy(resume_ty_arg))]
                .into_boxed_slice(),
            destination: cx.into(),
            target: Some(poll_block),
            unwind: UnwindAction::Continue,
            call_source: CallSource::Misc,
            fn_span: await_data.span(),
        },
    );

    // 5: Poll on pinned awaitee and cx
    let poll_result = patch.new_temp(context_mut_ref_ty, await_data.span());
    // FIXME: StorageLive
    patch.patch_terminator(
        poll_block,
        TerminatorKind::Call {
            func: Operand::function_handle(
                tcx,
                tcx.require_lang_item(LangItem::FuturePoll, await_data.span()),
                &[awaitee_ty.into()],
                await_data.span(),
            ),
            args: vec![
                rustc_span::respan(await_data.span(), Operand::Move(awaitee_pin.into())),
                rustc_span::respan(await_data.span(), Operand::Move(cx.into())),
            ]
            .into_boxed_slice(),
            destination: poll_result.into(),
            target: Some(poll_switch_block),
            unwind: UnwindAction::Continue,
            call_source: CallSource::Misc,
            fn_span: await_data.span(),
        },
    );

    // 6: Get poll discriminant and switch on it
    let poll_discriminant = patch.new_temp(discriminant_ty, await_data.span());
    // FIXME: StorageLive
    patch.add_assign(
        Location { block: poll_switch_block, statement_index: 0 },
        poll_discriminant.into(),
        Rvalue::Discriminant(poll_result.into()),
    );
    patch.patch_terminator(
        poll_switch_block,
        TerminatorKind::SwitchInt {
            discr: Operand::Move(poll_discriminant.into()),
            targets: SwitchTargets::new(
                [(0, ready_block), (1, pending_block)].into_iter(),
                otherwise_block,
            ),
        },
    );

    // 7: Ready
    let ready_idx = poll_adt_def
        .variant_index_with_id(tcx.require_lang_item(LangItem::PollReady, await_data.span()));
    let ready_place = tcx.mk_place_downcast(poll_result.into(), poll_adt_def, ready_idx);
    let ready_val_place = tcx.mk_place_field(ready_place, FieldIdx::ZERO, future_output_ty);
    patch.add_assign(
        Location { block: ready_block, statement_index: 0 },
        await_data.resume_arg,
        Rvalue::Use(Operand::Move(ready_val_place), WithRetag::Yes),
    );
    // FIXME: StorageDead everything
    patch.patch_terminator(
        ready_block,
        TerminatorKind::Goto { target: await_data.resume, loop_hint_attrs: Default::default() },
    );

    // 8: Pending:
    // FIXME: StorageDead everything
    patch.patch_terminator(
        pending_block,
        TerminatorKind::Yield {
            value: Operand::zero_sized_constant(tcx.types.unit, await_data.span()),
            resume: await_data.location.block, // Loop back to start
            resume_arg: resume_ty_arg,
            drop: None, // FIXME: Drop everything
        },
    );

    // 9: Not pending or ready, so unreachable
    // Already done

    patch.apply(body);
}

struct CollectAwaitsVisitor<'tcx> {
    awaits: Vec<Await<'tcx>>,
}

impl<'tcx> Visitor<'tcx> for CollectAwaitsVisitor<'tcx> {
    fn visit_terminator(&mut self, terminator: &Terminator<'tcx>, location: Location) {
        let TerminatorKind::Await { value, resume, resume_arg } = terminator.kind.clone() else {
            self.super_terminator(terminator, location);
            return;
        };

        self.awaits.push(Await {
            awaitee: value,
            resume,
            resume_arg,
            location,
            source_info: terminator.source_info,
        });
    }
}

struct Await<'tcx> {
    awaitee: Operand<'tcx>,
    resume: BasicBlock,
    resume_arg: Place<'tcx>,
    location: Location,
    source_info: SourceInfo,
}

impl<'tcx> Await<'tcx> {
    fn span(&self) -> Span {
        self.source_info.span
    }
}
