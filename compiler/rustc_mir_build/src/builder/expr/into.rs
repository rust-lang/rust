//! See docs in build/expr/mod.rs

use rustc_abi::FieldIdx;
use rustc_ast::{AsmMacro, InlineAsmOptions};
use rustc_attr_ir::lang_items::LangItem;
use rustc_data_structures::fx::FxHashMap;
use rustc_data_structures::thin_vec::ThinVec;
use rustc_hir as hir;
use rustc_middle::mir::*;
use rustc_middle::thir::*;
use rustc_middle::ty::adjustment::PointerCoercion;
use rustc_middle::ty::{self, CanonicalUserTypeAnnotation, Intrinsic, Ty};
use rustc_span::{Span, Spanned, span_bug, sym};
use rustc_trait_selection::infer::InferCtxtExt;
use tracing::{debug, instrument};

use crate::builder::expr::category::{Category, RvalueFunc};
use crate::builder::matches::{DeclareLetBindings, Exhaustive, HasMatchGuard, LowerIfCondArgs};
use crate::builder::scope::LintLevel;
use crate::builder::{BlockAnd, BlockAndExtension, BlockFrame, Builder, NeedsTemporary};
use crate::diagnostics::{LoopMatchArmWithGuard, LoopMatchUnsupportedType};

impl<'a, 'tcx> Builder<'a, 'tcx> {
    /// Compile `expr`, storing the result into `destination`, which
    /// is assumed to be uninitialized.
    #[instrument(level = "debug", skip(self))]
    pub(crate) fn expr_into_dest(
        &mut self,
        destination: Place<'tcx>,
        mut block: BasicBlock,
        expr_id: ExprId,
    ) -> BlockAnd<()> {
        // since we frequently have to reference `self` from within a
        // closure, where `self` would be shadowed, it's easier to
        // just use the name `this` uniformly
        let this = self; // See "LET_THIS_SELF".
        let expr = &this.thir[expr_id];
        let expr_span = expr.span;
        let source_info = this.source_info(expr_span);

        let expr_is_block_or_scope =
            matches!(expr.kind, ExprKind::Block { .. } | ExprKind::Scope { .. });

        if !expr_is_block_or_scope {
            this.block_context.push(BlockFrame::SubExpr);
        }

        let block_and = match expr.kind {
            ExprKind::Scope { region_scope, hir_id, value } => {
                let region_scope = (region_scope, source_info);
                this.in_scope(region_scope, LintLevel::Explicit(hir_id), |this| {
                    this.push_coverage_point_for_expr(block, source_info, hir_id);
                    this.expr_into_dest(destination, block, value)
                })
            }
            ExprKind::Block { block: ast_block } => {
                this.ast_block(destination, block, ast_block, source_info)
            }
            ExprKind::Match { scrutinee, ref arms, .. } => {
                this.match_expr(destination, block, scrutinee, arms, expr_span)
            }
            ExprKind::If { cond, then, else_opt, if_then_scope } => {
                let then_span = this.thir[then].span;
                let then_source_info = this.source_info(then_span);
                let condition_scope = this.local_scope();

                let true_and_false_blocks = this.in_scope(
                    (if_then_scope, then_source_info),
                    LintLevel::Inherited,
                    |this| {
                        // FIXME: Does this need extra logic to handle let-chains?
                        let source_info = if this.is_let(cond) {
                            let variable_scope =
                                this.new_source_scope(then_span, LintLevel::Inherited);
                            this.source_scope = variable_scope;
                            SourceInfo { span: then_span, scope: variable_scope }
                        } else {
                            this.source_info(then_span)
                        };

                        // Lower the condition, and have it branch into *true* and *false* blocks.
                        let (true_block, false_block) =
                            this.in_if_then_scope(condition_scope, then_span, |this| {
                                let true_block = this
                                    .lower_if_condition(
                                        block,
                                        cond,
                                        LowerIfCondArgs {
                                            temp_scope_override: Some(condition_scope),
                                            variable_source_info: source_info,
                                            declare_let_bindings: DeclareLetBindings::Yes,
                                        },
                                    )
                                    .into_block();

                                // Lower the `then` arm into its block.
                                this.expr_into_dest(destination, true_block, then)
                            });

                        // Pack `(true_block, false_block)` into `BlockAnd<BasicBlock>`.
                        true_block.and(false_block)
                    },
                );

                // Unpack `BlockAnd<BasicBlock>` into `(true_block, false_block)`.
                let (true_block, mut false_block);
                false_block = unpack!(true_block = true_and_false_blocks);

                // If there is an `else` arm, lower it into `false_block`.
                if let Some(else_expr) = else_opt {
                    false_block =
                        this.expr_into_dest(destination, false_block, else_expr).into_block();
                } else {
                    // There is no `else` arm, so we know both arms have type `()`.
                    // Generate the implicit `else {}` by assigning unit.
                    let correct_si = this.source_info(expr_span.shrink_to_hi());
                    this.push_coverage_point_for_implicit_else(false_block, correct_si, expr);
                    this.cfg.push_assign_unit(false_block, correct_si, destination, this.tcx);
                }

                // The `then` and `else` arms have been lowered into their respective
                // blocks, so make both of them meet up in a new block.
                let join_block = this.cfg.start_new_block();
                this.cfg.goto(true_block, source_info, join_block);
                this.cfg.goto(false_block, source_info, join_block);
                join_block.unit()
            }
            ExprKind::Let { .. } => {
                // After desugaring, `let` expressions should only appear inside `if`
                // expressions or `match` guards, possibly nested within a let-chain.
                // In both cases they are specifically handled by the lowerings of
                // those expressions, so this case is currently unreachable.
                span_bug!(expr_span, "unexpected let expression outside of if or match-guard");
            }
            ExprKind::NeverToAny { source } => {
                let source_expr = &this.thir[source];
                let is_call =
                    matches!(source_expr.kind, ExprKind::Call { .. } | ExprKind::InlineAsm { .. });

                // (#66975) Source could be a const of type `!`, so has to
                // exist in the generated MIR.
                unpack!(
                    block =
                        this.as_temp(block, this.local_temp_lifetime(), source, Mutability::Mut)
                );

                // This is an optimization. If the expression was a call then we already have an
                // unreachable block. Don't bother to terminate it and create a new one.
                if is_call {
                    block.unit()
                } else {
                    this.cfg.terminate(block, source_info, TerminatorKind::Unreachable);
                    let end_block = this.cfg.start_new_block();
                    end_block.unit()
                }
            }
            ExprKind::LogicalOp { op, lhs, rhs } => {
                let condition_scope = this.local_scope();
                let source_info = this.source_info(expr.span);

                // We first evaluate the left-hand side of the predicate ...
                let (true_block, false_block) =
                    this.in_if_then_scope(condition_scope, expr.span, |this| {
                        this.lower_if_condition(
                            block,
                            lhs,
                            LowerIfCondArgs {
                                temp_scope_override: Some(condition_scope),
                                variable_source_info: source_info,
                                declare_let_bindings: DeclareLetBindings::LetNotPermitted,
                            },
                        )
                    });

                // At this point, the control flow splits into a short-circuiting path
                // and a continuation path.
                // - If the operator is `&&`, passing `lhs` leads to continuation of evaluation on `rhs`;
                //   failing it leads to the short-circuting path which assigns `false` to the place.
                // - If the operator is `||`, failing `lhs` leads to continuation of evaluation on `rhs`;
                //   passing it leads to the short-circuting path which assigns `true` to the place.
                let (short_circuit_block, short_circuit_value, continue_block) = match op {
                    LogicalOp::And => (false_block, false, true_block),
                    LogicalOp::Or => (true_block, true, false_block),
                };
                this.cfg.push_assign_constant(
                    short_circuit_block,
                    source_info,
                    destination,
                    ConstOperand {
                        span: expr.span,
                        user_ty: None,
                        const_: Const::from_bool(this.tcx, short_circuit_value),
                    },
                );
                let mut rhs_block =
                    this.expr_into_dest(destination, continue_block, rhs).into_block();
                // Instrument the lowered RHS's value for condition coverage.
                // (Does nothing if condition coverage is not enabled.)
                this.visit_coverage_standalone_condition(rhs, destination, &mut rhs_block);

                // Reunite the continuation path and the short-circuit path.
                let join_block = this.cfg.start_new_block();
                this.cfg.goto(rhs_block, source_info, join_block);
                this.cfg.goto(short_circuit_block, source_info, join_block);
                join_block.unit()
            }
            ExprKind::Loop { body } => {
                // [block]
                //    |
                //   [loop_block] -> [body_block] -/eval. body/-> [body_block_end]
                //    |        ^                                         |
                // false link  |                                         |
                //    |        +-----------------------------------------+
                //    +-> [diverge_cleanup]
                // The false link is required to make sure borrowck considers unwinds through the
                // body, even when the exact code in the body cannot unwind

                let loop_block = this.cfg.start_new_block();

                // Start the loop.
                this.cfg.goto(block, source_info, loop_block);

                this.in_breakable_scope(Some(loop_block), destination, expr_span, move |this| {
                    // conduct the test, if necessary
                    let body_block = this.cfg.start_new_block();
                    this.cfg.terminate(
                        loop_block,
                        source_info,
                        TerminatorKind::FalseUnwind {
                            real_target: body_block,
                            unwind: UnwindAction::Continue,
                        },
                    );
                    this.diverge_from(loop_block);

                    // The “return” value of the loop body must always be a unit. We therefore
                    // introduce a unit temporary as the destination for the loop body.
                    let tmp = this.get_unit_temp();
                    // Execute the body, branching back to the test.
                    let body_block_end = this.expr_into_dest(tmp, body_block, body).into_block();

                    let loop_hint_attrs = this
                        .thir
                        .loop_hint_attrs
                        .get(&expr_id)
                        .map(|attrs| attrs.clone())
                        .unwrap_or_else(|| ThinVec::new());
                    this.cfg.goto_with_hints(
                        body_block_end,
                        source_info,
                        loop_block,
                        loop_hint_attrs,
                    );

                    // Loops are only exited by `break` expressions.
                    None
                })
            }
            ExprKind::LoopMatch {
                state,
                region_scope,
                match_data: LoopMatchMatchData { ref arms, span: match_span, scrutinee },
            } => {
                // Intuitively, this is a combination of a loop containing a labeled block
                // containing a match.
                //
                // The only new bit here is that the lowering of the match is wrapped in a
                // `in_const_continuable_scope`, which makes the match arms and their target basic
                // block available to the lowering of `#[const_continue]`.

                fn is_supported_loop_match_type(ty: Ty<'_>) -> bool {
                    match ty.kind() {
                        ty::Uint(_) | ty::Int(_) | ty::Float(_) | ty::Bool | ty::Char => true,
                        ty::Adt(adt_def, _) => match adt_def.adt_kind() {
                            ty::AdtKind::Struct | ty::AdtKind::Union => false,
                            ty::AdtKind::Enum => {
                                adt_def.variants().iter().all(|v| v.fields.is_empty())
                            }
                        },
                        _ => false,
                    }
                }

                let state_ty = this.thir.exprs[state].ty;
                if !is_supported_loop_match_type(state_ty) {
                    let span = this.thir.exprs[state].span;
                    this.tcx.dcx().emit_fatal(LoopMatchUnsupportedType { span, ty: state_ty })
                }

                let loop_block = this.cfg.start_new_block();

                // Start the loop.
                this.cfg.goto(block, source_info, loop_block);

                this.in_breakable_scope(Some(loop_block), destination, expr_span, |this| {
                    // Logic for `loop`.
                    let mut body_block = this.cfg.start_new_block();
                    this.cfg.terminate(
                        loop_block,
                        source_info,
                        TerminatorKind::FalseUnwind {
                            real_target: body_block,
                            unwind: UnwindAction::Continue,
                        },
                    );
                    this.diverge_from(loop_block);

                    // Logic for `match`.
                    let scrutinee_span = this.thir.exprs[scrutinee].span;
                    let scrutinee_place_builder =
                        unpack!(body_block = this.lower_scrutinee(body_block, scrutinee));

                    let match_start_span = match_span.shrink_to_lo().to(scrutinee_span);

                    let mut patterns = Vec::with_capacity(arms.len());
                    for &arm_id in arms.iter() {
                        let arm = &this.thir[arm_id];

                        if let Some(guard) = arm.guard {
                            let span = this.thir.exprs[guard].span;
                            this.tcx.dcx().emit_fatal(LoopMatchArmWithGuard { span })
                        }

                        patterns.push((&*arm.pattern, HasMatchGuard::No));
                    }

                    // The `built_tree` maps match arms to their basic block (where control flow
                    // jumps to when a value matches the arm). This structure is stored so that a
                    // `#[const_continue]` can figure out what basic block to jump to.
                    let built_tree = this.lower_match_tree(
                        body_block,
                        scrutinee_span,
                        &scrutinee_place_builder,
                        match_start_span,
                        &patterns,
                        Exhaustive::Yes,
                    );

                    let state_place = scrutinee_place_builder.to_place(this);
                    let state_result = this.temp(state_ty, expr_span);
                    let state_result_place = Place::from(state_result);

                    // This is logic for the labeled block: a block is a drop scope, hence
                    // `in_scope`, and a labeled block can be broken out of with a `break 'label`,
                    // hence the `in_breakable_scope`.
                    //
                    // The state update is still modeled like `state = 'blk: { ... }`: normal
                    // match arm results and ordinary breaks to the block are first written to
                    // `state_result_place`, then written back to `state_place`. This avoids
                    // building an overlapping assignment like `state = state`.
                    //
                    // Then `in_const_continuable_scope` stores information for the lowering of
                    // `#[const_continue]`, which still updates the actual `state_place` directly
                    // so it can jump to the statically known next match branch.
                    unpack!(
                        body_block = this.in_scope(
                            (region_scope, source_info),
                            LintLevel::Inherited,
                            move |this| {
                                this.in_const_continuable_scope(
                                    arms.clone(),
                                    built_tree.clone(),
                                    state_place,
                                    expr_span,
                                    |this| {
                                        let block = this
                                            .in_breakable_scope(
                                                None,
                                                state_result_place,
                                                expr_span,
                                                |this| {
                                                    Some(this.lower_match_arms(
                                                        state_result_place,
                                                        scrutinee_place_builder,
                                                        scrutinee_span,
                                                        arms,
                                                        built_tree,
                                                        this.source_info(match_span),
                                                    ))
                                                },
                                            )
                                            .into_block();

                                        this.cfg.push_assign(
                                            block,
                                            source_info,
                                            state_place,
                                            Rvalue::Use(
                                                this.consume_by_copy_or_move(state_result_place),
                                                WithRetag::Yes,
                                            ),
                                        );
                                        block.unit()
                                    },
                                )
                            }
                        )
                    );

                    this.cfg.goto(body_block, source_info, loop_block);

                    // Loops are only exited by `break` expressions.
                    None
                })
            }
            // Some intrinsics are handled here because they desperately want to avoid introducing
            // unnecessary copies.
            ExprKind::Call { ty, fun, ref args, .. }
                if let ty::FnDef(def_id, generic_args) = ty.kind()
                    && let Some(intrinsic) = this.tcx.intrinsic(def_id)
                    && matches!(
                        intrinsic.name,
                        Intrinsic::Rustc(sym::write_via_move | sym::write_box_via_move)
                    ) =>
            {
                let generic_args = generic_args.no_bound_vars().unwrap();
                // We still have to evaluate the callee expression as normal (but we don't care
                // about its result).
                let _fun = unpack!(block = this.as_local_operand(block, fun));

                match intrinsic.name {
                    Intrinsic::Rustc(sym::write_via_move) => {
                        // `write_via_move(ptr, val)` becomes `*ptr = val` but without any dropping.

                        // The destination must have unit type.
                        assert!(destination.ty(&this.local_decls, this.tcx).ty.is_unit());

                        // Compile this to an assignment of the argument into the destination.
                        let [ptr, val] = **args else {
                            span_bug!(expr_span, "invalid write_via_move call")
                        };
                        let Some(ptr) = unpack!(block = this.as_local_operand(block, ptr)).place()
                        else {
                            span_bug!(expr_span, "invalid write_via_move call")
                        };
                        let ptr_deref = ptr.project_deeper(&[ProjectionElem::Deref], this.tcx);
                        unpack!(block = this.expr_into_dest(ptr_deref, block, val));
                        this.cfg.push_assign_unit(block, source_info, destination, this.tcx);
                        block.unit()
                    }
                    Intrinsic::Rustc(sym::write_box_via_move) => {
                        // The signature is:
                        // `fn write_box_via_move<T>(b: Box<MaybeUninit<T>>, val: T) -> Box<MaybeUninit<T>>`.
                        // `write_box_via_move(b, val)` becomes
                        // ```
                        // (*b).value.value.value = val;
                        // b
                        // ```
                        // One crucial aspect of this lowering is that the generated code must
                        // cause the borrow checker to enforce that `val` lives sufficiently
                        // long to be stored in `b`. The above lowering does this; anything that
                        // involves a `*const T` or a `NonNull<T>` does not as those are covariant.

                        // Extract the operands, compile `b`.
                        let [b, val] = **args else {
                            span_bug!(expr_span, "invalid init_box_via_move call")
                        };
                        let Some(b) = unpack!(block = this.as_local_operand(block, b)).place()
                        else {
                            span_bug!(expr_span, "invalid init_box_via_move call")
                        };
                        let tcx = this.tcx;
                        let decls = &this.local_decls;

                        // `b` is a `Box<MaybeUninit<T>>`.
                        let place = b.project_deeper(&[ProjectionElem::Deref], tcx);
                        // Current type: `MaybeUninit<T>`. Field #1 is `ManuallyDrop<T>`.
                        let place = place.project_to_field(FieldIdx::from_u32(1), decls, tcx);
                        // Current type: `ManuallyDrop<T>`. Field #0 is `T`.
                        let place = place.project_to_field(FieldIdx::ZERO, decls, tcx);
                        // Sanity check.
                        assert_eq!(place.ty(decls, tcx).ty, generic_args.type_at(0));

                        // Store `val` into place.
                        unpack!(block = this.expr_into_dest(place, block, val));

                        // Return `b`
                        this.cfg.push_assign(
                            block,
                            source_info,
                            destination,
                            // Move from `b` so that does not get dropped any more.
                            Rvalue::Use(Operand::Move(b), WithRetag::Yes),
                        );
                        block.unit()
                    }
                    _ => rustc_span::bug!(),
                }
            }
            ExprKind::Call { ty: _, fun, ref args, from_hir_call, fn_span } => {
                let fun = unpack!(block = this.as_local_operand(block, fun));
                let args: Box<[_]> = args
                    .into_iter()
                    .copied()
                    .map(|arg| Spanned {
                        node: unpack!(block = this.as_local_call_operand(block, arg)),
                        span: this.thir.exprs[arg].span,
                    })
                    .collect();

                let success = this.cfg.start_new_block();

                this.record_operands_moved(&args);

                debug!("expr_into_dest: fn_span={:?}", fn_span);

                this.cfg.terminate(
                    block,
                    source_info,
                    TerminatorKind::Call {
                        func: fun,
                        args,
                        unwind: UnwindAction::Continue,
                        destination,
                        target: Some(success),
                        call_source: if from_hir_call {
                            CallSource::Normal
                        } else {
                            CallSource::OverloadedOperator
                        },
                        fn_span,
                    },
                );
                this.diverge_from(block);
                success.unit()
            }
            ExprKind::ByUse { expr, span } => {
                if this.use_expr_must_clone(expr) {
                    let source = unpack!(block = this.as_read_only_place(block, expr));
                    let ty = source.ty(&this.local_decls, this.tcx).ty;

                    if this.infcx.type_is_copy_modulo_regions(this.param_env, ty) {
                        this.cfg.push_assign(
                            block,
                            source_info,
                            destination,
                            Rvalue::Use(Operand::Copy(source), WithRetag::Yes),
                        );
                        block.unit()
                    } else {
                        // Convert `place.use` to a call like `Clone::clone(&place)`.

                        let mut success = this.cfg.start_new_block();
                        let clone_trait = this.tcx.require_lang_item(LangItem::Clone, span);
                        let clone_fn = this.tcx.associated_item_def_ids(clone_trait)[0];
                        let func = Operand::function_handle(this.tcx, clone_fn, &[ty.into()], span);
                        let ref_ty = Ty::new_imm_ref(this.tcx, this.tcx.lifetimes.re_erased, ty);
                        let ref_place = this.temp(ref_ty, span);

                        let (place, mut_ptr_place) = unpack!(
                            block = this.make_aligned_copy_of_place(block, source, expr_span)
                        );

                        this.cfg.push_assign(
                            block,
                            source_info,
                            ref_place,
                            Rvalue::Ref(this.tcx.lifetimes.re_erased, BorrowKind::Shared, place),
                        );
                        this.cfg.terminate(
                            block,
                            source_info,
                            TerminatorKind::Call {
                                func,
                                args: [Spanned { node: Operand::Move(ref_place), span: expr_span }]
                                    .into(),
                                destination,
                                target: Some(success),
                                unwind: UnwindAction::Terminate(UnwindTerminateReason::Abi),
                                call_source: CallSource::Use,
                                fn_span: expr_span,
                            },
                        );

                        if let Some(mut_ptr_place) = mut_ptr_place {
                            unpack!(
                                success = this.write_through_ptr_unaligned(
                                    success,
                                    place,
                                    Operand::Move(mut_ptr_place),
                                    expr_span
                                )
                            )
                        };

                        success.unit()
                    }
                } else {
                    this.expr_into_dest(destination, block, expr)
                }
            }
            ExprKind::RepeatUse { value, count } => {
                let count_as_target_usize = count.try_to_target_usize(this.tcx);
                let use_expr_must_clone = this.use_expr_must_clone(value);
                // Needs to match `build_zero_repeat()`
                let const_for_zero_repeat = this.check_constness(&this.thir[value].kind);
                let value_ty = this.thir[value].ty;
                let ty_is_copy = this.tcx.type_is_copy_modulo_regions(this.typing_env(), value_ty);

                if const_for_zero_repeat
                    || ty_is_copy
                    || (matches!(count_as_target_usize, Some(0 | 1)) && !use_expr_must_clone)
                {
                    // handle in `as_rvalue`
                    let rvalue = unpack!(block = this.as_local_rvalue(block, expr_id));
                    this.cfg.push_assign(block, source_info, destination, rvalue);
                    block.unit()
                } else {
                    // Type definitions
                    let value_ty_generic_args = this.tcx.mk_args(&[value_ty.into()]);
                    let manuallydrop_value_ty = Ty::new_adt(
                        this.tcx,
                        this.tcx
                            .adt_def(this.tcx.require_lang_item(LangItem::ManuallyDrop, expr_span)),
                        value_ty_generic_args,
                    );
                    let maybeuninit_value_ty = Ty::new_adt(
                        this.tcx,
                        this.tcx
                            .adt_def(this.tcx.require_lang_item(LangItem::MaybeUninit, expr_span)),
                        value_ty_generic_args,
                    );
                    let maybeuninit_array_ty =
                        Ty::new_array_with_const_len(this.tcx, maybeuninit_value_ty, count);

                    // We perform the following steps:
                    // 1. Make an uninit array of MaybeUninit<`value_ty`>, with length `count`
                    // 2. Initialize each element of the array with `.use`
                    // 3. `transmute()` into our target

                    // We want to clone `count` times if `place_expr_for_use`,
                    // but only `count` - 1 times otherwise.

                    // Create an array of uninit `MaybeUninit`s.

                    let uninit_array_temp = this.temp(maybeuninit_array_ty, expr_span);

                    // get the `DefId` of `MaybeUninit::UNINIT`
                    let maybeuninit_uninit_def_id =
                        this.tcx.require_lang_item(LangItem::MaybeUninitUninit, expr_span);
                    let maybeuninit_const = Const::Unevaluated(
                        UnevaluatedConst {
                            def: maybeuninit_uninit_def_id,
                            args: this.tcx.mk_args(&[value_ty.into()]),
                            promoted: None,
                        },
                        maybeuninit_value_ty,
                    );
                    this.cfg.push_assign(
                        block,
                        source_info,
                        uninit_array_temp,
                        Rvalue::Repeat(
                            Operand::Constant(Box::new(ConstOperand {
                                span: expr_span,
                                user_ty: None,
                                const_: maybeuninit_const,
                            })),
                            count,
                        ),
                    );

                    // post loop block
                    let mut end_block = this.cfg.start_new_block();

                    // If `const_for_zero_repeat`, we evaluate `value` only if `count` is non-zero,
                    // and only after performing that check.
                    // Otherwise, we always evaluate it.

                    // special handling for zero-length repeat
                    let (value_place, mut block) = if const_for_zero_repeat || !use_expr_must_clone
                    {
                        let continue_block = this.cfg.start_new_block();
                        let return_early_block = this.cfg.start_new_block();

                        let (continue_post_init_block, value_place) = if const_for_zero_repeat {
                            // Don't evaluate `value` at all if len == 0
                            this.cfg.goto(return_early_block, source_info, end_block);

                            // Otherwise, evaluate it in `continue_block`
                            let BlockAnd(continue_post_init_block, value_place) =
                                this.as_read_only_place(continue_block, value);
                            (continue_post_init_block, value_place)
                        } else {
                            // Always evaluate `value`,
                            // and drop it on the return-early path.

                            // Evaluate `value` in `block`
                            let value_place =
                                unpack!(block = this.as_read_only_place(block, value));

                            // Drop the value, in the `count` == 0 early-return block
                            this.cfg.terminate(
                                return_early_block,
                                source_info,
                                TerminatorKind::Drop {
                                    place: value_place,
                                    target: end_block,
                                    unwind: UnwindAction::Continue,
                                    replace: false,
                                    drop: None,
                                },
                            );
                            this.diverge_from(return_early_block);

                            (continue_block, value_place)
                        };

                        // if `count` == 0, return early
                        let condition_temp = this.temp(this.tcx.types.bool, expr_span);
                        this.cfg.push_assign(
                            block,
                            source_info,
                            condition_temp,
                            Rvalue::BinaryOp(
                                BinOp::Eq,
                                Box::new((
                                    Operand::Constant(Box::new(ConstOperand {
                                        span: expr_span,
                                        user_ty: None,
                                        const_: Const::Ty(this.tcx.types.usize, count),
                                    })),
                                    Operand::Constant(Box::new(ConstOperand {
                                        span: expr_span,
                                        user_ty: None,
                                        const_: Const::from_usize(this.tcx, 0),
                                    })),
                                )),
                            ),
                        );
                        this.cfg.terminate(
                            block,
                            source_info,
                            TerminatorKind::if_(
                                Operand::Move(condition_temp),
                                return_early_block,
                                continue_block,
                            ),
                        );

                        (value_place, continue_post_init_block)
                    } else {
                        // We clone `count` times, so no need to special case `count` == 0
                        let value_place = unpack!(block = this.as_read_only_place(block, value));

                        (value_place, block)
                    };

                    // If `place_expr_for_use`, we clone `N` times, once for each element of the array.
                    // Otherwise, we move the expression result into the first array element,
                    // and clone that for the remaining ones.

                    let (value_place, mut_ptr_place) = if use_expr_must_clone {
                        unpack!(
                            block = this.make_aligned_copy_of_place(block, value_place, expr_span)
                        )
                    } else {
                        // move the value into the first element of the array.

                        // local for the zero index
                        let zero_local =
                            this.local_decls.push(LocalDecl::new(this.tcx.types.usize, expr_span));
                        let zero = Place::from(zero_local);
                        this.cfg.push_assign(
                            block,
                            source_info,
                            zero,
                            Rvalue::Use(
                                Operand::Constant(Box::new(ConstOperand {
                                    span: expr_span,
                                    user_ty: None,
                                    const_: Const::from_usize(this.tcx, 0),
                                })),
                                WithRetag::Yes,
                            ),
                        );

                        let array_elem_place = uninit_array_temp.project_deeper(
                            &[
                                PlaceElem::Index(zero_local),
                                PlaceElem::Field(FieldIdx::ONE, manuallydrop_value_ty),
                                PlaceElem::Field(FieldIdx::ZERO, value_ty),
                            ],
                            this.tcx,
                        );
                        this.cfg.push_assign(
                            block,
                            source_info,
                            array_elem_place,
                            Rvalue::Use(Operand::Move(value_place), WithRetag::Yes),
                        );

                        (array_elem_place, None)
                    };

                    // Now, initialize each entry in a loop.

                    // Create a loop counter
                    let counter_start = if use_expr_must_clone { 0 } else { 1 };
                    let counter_local =
                        this.local_decls.push(LocalDecl::new(this.tcx.types.usize, expr_span));
                    let counter = Place::from(counter_local);
                    this.cfg.push_assign(
                        block,
                        source_info,
                        counter,
                        Rvalue::Use(
                            Operand::Constant(Box::new(ConstOperand {
                                span: expr_span,
                                user_ty: None,
                                const_: Const::from_usize(this.tcx, counter_start),
                            })),
                            WithRetag::Yes,
                        ),
                    );

                    // Take a shared reference to the value
                    let borrow_temp = this.temp(
                        Ty::new_imm_ref(this.tcx, this.tcx.lifetimes.re_erased, value_ty),
                        expr_span,
                    );

                    if use_expr_must_clone {
                        this.cfg.push_assign(
                            block,
                            source_info,
                            borrow_temp,
                            Rvalue::Ref(
                                this.tcx.lifetimes.re_erased,
                                BorrowKind::Shared,
                                value_place,
                            ),
                        );
                    } else {
                        // We need to launder via a raw pointer
                        // so that indexing into adjacent array elements
                        // doesn't invalidate the borrow
                        let rawborrow_temp =
                            this.temp(Ty::new_imm_ptr(this.tcx, value_ty), expr_span);

                        this.cfg.push_assign(
                            block,
                            source_info,
                            rawborrow_temp,
                            Rvalue::RawPtr(RawPtrKind::Const, value_place),
                        );

                        this.cfg.push_assign(
                            block,
                            source_info,
                            borrow_temp,
                            Rvalue::Ref(
                                this.tcx.lifetimes.re_erased,
                                BorrowKind::Shared,
                                rawborrow_temp.project_deeper(&[PlaceElem::Deref], this.tcx),
                            ),
                        );
                    };

                    // loop body block - `.use`s an element
                    let use_block = this.cfg.start_new_block();

                    // counter increment block
                    let counter_increment_block = this.cfg.start_new_block();

                    // loop condition block
                    let condition_block = this.cfg.start_new_block();
                    this.cfg.goto(block, source_info, condition_block);
                    let condition_temp = this.temp(this.tcx.types.bool, expr_span);
                    this.cfg.push_assign(
                        condition_block,
                        source_info,
                        condition_temp,
                        Rvalue::BinaryOp(
                            BinOp::Eq,
                            Box::new((
                                Operand::Copy(counter),
                                Operand::Constant(Box::new(ConstOperand {
                                    span: expr_span,
                                    user_ty: None,
                                    const_: Const::Ty(this.tcx.types.usize, count),
                                })),
                            )),
                        ),
                    );
                    this.cfg.terminate(
                        condition_block,
                        source_info,
                        TerminatorKind::if_(Operand::Move(condition_temp), end_block, use_block),
                    );

                    // loop body block contents
                    let clone_trait = this.tcx.require_lang_item(LangItem::Clone, expr_span);
                    let clone_fn = this.tcx.associated_item_def_ids(clone_trait)[0];
                    let func =
                        Operand::function_handle(this.tcx, clone_fn, &[value_ty.into()], expr_span);
                    let array_elem_place = uninit_array_temp.project_deeper(
                        &[
                            PlaceElem::Index(counter_local),
                            PlaceElem::Field(FieldIdx::ONE, manuallydrop_value_ty),
                            PlaceElem::Field(FieldIdx::ZERO, value_ty),
                        ],
                        this.tcx,
                    );
                    this.cfg.terminate(
                        use_block,
                        source_info,
                        TerminatorKind::Call {
                            func,
                            args: [Spanned { node: Operand::Copy(borrow_temp), span: expr_span }]
                                .into(),
                            destination: array_elem_place,
                            target: Some(counter_increment_block),
                            unwind: UnwindAction::Terminate(UnwindTerminateReason::Abi),
                            call_source: CallSource::Use,
                            fn_span: expr_span,
                        },
                    );

                    // counter increment block contents
                    this.cfg.push_assign(
                        counter_increment_block,
                        source_info,
                        counter,
                        Rvalue::BinaryOp(
                            BinOp::AddUnchecked,
                            Box::new((
                                Operand::Copy(counter),
                                Operand::Constant(Box::new(ConstOperand {
                                    span: expr_span,
                                    user_ty: None,
                                    const_: Const::from_usize(this.tcx, 1),
                                })),
                            )),
                        ),
                    );
                    this.cfg.goto(counter_increment_block, source_info, condition_block);

                    // packed place writeback
                    if let Some(mut_ptr_place) = mut_ptr_place {
                        unpack!(
                            end_block = this.write_through_ptr_unaligned(
                                end_block,
                                value_place,
                                Operand::Move(mut_ptr_place),
                                expr_span
                            )
                        );
                    }

                    // transmute the initialized array
                    let success: BasicBlock = this.cfg.start_new_block();
                    let assume_init_fn =
                        this.tcx.require_lang_item(LangItem::MaybeUninitArrayAssumeInit, expr_span);
                    let func = Operand::function_handle(
                        this.tcx,
                        assume_init_fn,
                        &[value_ty.into(), count.into()],
                        expr_span,
                    );
                    this.cfg.terminate(
                        end_block,
                        source_info,
                        TerminatorKind::Call {
                            func,
                            args: [Spanned {
                                node: Operand::Move(uninit_array_temp),
                                span: expr_span,
                            }]
                            .into(),
                            destination,
                            target: Some(success),
                            unwind: UnwindAction::Unreachable,
                            call_source: CallSource::Misc,
                            fn_span: expr_span,
                        },
                    );

                    success.unit()
                }
            }
            ExprKind::ValueExpr { source } => this.expr_into_dest(destination, block, source),
            ExprKind::Borrow { arg, borrow_kind } => {
                // We don't do this in `as_rvalue` because we use `as_place`
                // for borrow expressions, so we cannot create an `RValue` that
                // remains valid across user code. `as_rvalue` is usually called
                // by this method anyway, so this shouldn't cause too many
                // unnecessary temporaries.
                let arg_place = match borrow_kind {
                    BorrowKind::Shared => {
                        unpack!(block = this.as_read_only_place(block, arg))
                    }
                    _ => unpack!(block = this.as_place(block, arg)),
                };
                let borrow = Rvalue::Ref(this.tcx.lifetimes.re_erased, borrow_kind, arg_place);
                this.cfg.push_assign(block, source_info, destination, borrow);
                block.unit()
            }
            ExprKind::RawBorrow { mutability, arg } => {
                let place = match mutability {
                    hir::Mutability::Not => this.as_read_only_place(block, arg),
                    hir::Mutability::Mut => this.as_place(block, arg),
                };
                let address_of = Rvalue::RawPtr(mutability.into(), unpack!(block = place));
                this.cfg.push_assign(block, source_info, destination, address_of);
                block.unit()
            }
            ExprKind::Adt(AdtExpr {
                adt_def,
                variant_index,
                args,
                ref user_ty,
                ref fields,
                ref base,
            }) => {
                // See the notes for `ExprKind::Array` in `as_rvalue` and for
                // `ExprKind::Borrow` above.
                let is_union = adt_def.is_union();
                let active_field_index = is_union.then(|| fields[0].name);

                let scope = this.local_temp_lifetime();

                // first process the set of fields that were provided
                // (evaluating them in order given by user)
                let fields_map: FxHashMap<_, _> = fields
                    .into_iter()
                    .map(|f| {
                        (
                            f.name,
                            unpack!(
                                block = this.as_operand(
                                    block,
                                    scope,
                                    f.expr,
                                    LocalInfo::AggregateTemp,
                                    NeedsTemporary::Maybe,
                                )
                            ),
                        )
                    })
                    .collect();

                let variant = adt_def.variant(variant_index);
                let field_names = variant.fields.indices();

                let fields = match base {
                    AdtExprBase::None => {
                        field_names.filter_map(|n| fields_map.get(&n).cloned()).collect()
                    }
                    AdtExprBase::Base(FruInfo { base, field_types }) => {
                        let place_builder = unpack!(block = this.as_place_builder(block, *base));

                        // We desugar FRU as we lower to MIR, so for each
                        // base-supplied field, generate an operand that
                        // reads it from the base.
                        itertools::zip_eq(field_names, &**field_types)
                            .map(|(n, ty)| match fields_map.get(&n) {
                                Some(v) => v.clone(),
                                None => {
                                    let place =
                                        place_builder.clone_project(PlaceElem::Field(n, *ty));
                                    this.consume_by_copy_or_move(place.to_place(this))
                                }
                            })
                            .collect()
                    }
                    AdtExprBase::DefaultFields(field_types) => {
                        itertools::zip_eq(field_names, field_types)
                            .map(|(n, &ty)| match fields_map.get(&n) {
                                Some(v) => v.clone(),
                                None => match variant.fields[n].value {
                                    Some(def) => {
                                        let value = Const::Unevaluated(
                                            UnevaluatedConst::new(def, args),
                                            ty,
                                        );
                                        Operand::Constant(Box::new(ConstOperand {
                                            span: expr_span,
                                            user_ty: None,
                                            const_: value,
                                        }))
                                    }
                                    None => {
                                        let name = variant.fields[n].name;
                                        span_bug!(
                                            expr_span,
                                            "missing mandatory field `{name}` of type `{ty}`",
                                        );
                                    }
                                },
                            })
                            .collect()
                    }
                };

                let inferred_ty = expr.ty;
                let user_ty = user_ty.as_ref().map(|user_ty| {
                    this.canonical_user_type_annotations.push(CanonicalUserTypeAnnotation {
                        span: source_info.span,
                        user_ty: user_ty.clone(),
                        inferred_ty,
                    })
                });
                let adt = Box::new(AggregateKind::Adt(
                    adt_def.did(),
                    variant_index,
                    args,
                    user_ty,
                    active_field_index,
                ));
                this.cfg.push_assign(
                    block,
                    source_info,
                    destination,
                    Rvalue::Aggregate(adt, fields),
                );
                block.unit()
            }
            ExprKind::InlineAsm(InlineAsmExpr {
                asm_macro,
                template,
                ref operands,
                options,
                line_spans,
            }) => {
                use rustc_middle::{mir, thir};

                let destination_block = this.cfg.start_new_block();
                let mut targets =
                    if asm_macro.diverges(options) { vec![] } else { vec![destination_block] };

                let operands = operands
                    .into_iter()
                    .map(|op| match *op {
                        thir::InlineAsmOperand::In { reg, expr } => mir::InlineAsmOperand::In {
                            reg,
                            value: unpack!(block = this.as_local_operand(block, expr)),
                        },
                        thir::InlineAsmOperand::Out { reg, late, expr } => {
                            mir::InlineAsmOperand::Out {
                                reg,
                                late,
                                place: expr.map(|expr| unpack!(block = this.as_place(block, expr))),
                            }
                        }
                        thir::InlineAsmOperand::InOut { reg, late, expr } => {
                            let place = unpack!(block = this.as_place(block, expr));
                            mir::InlineAsmOperand::InOut {
                                reg,
                                late,
                                // This works because asm operands must be Copy
                                in_value: Operand::Copy(place),
                                out_place: Some(place),
                            }
                        }
                        thir::InlineAsmOperand::SplitInOut { reg, late, in_expr, out_expr } => {
                            mir::InlineAsmOperand::InOut {
                                reg,
                                late,
                                in_value: unpack!(block = this.as_local_operand(block, in_expr)),
                                out_place: out_expr.map(|out_expr| {
                                    unpack!(block = this.as_place(block, out_expr))
                                }),
                            }
                        }
                        thir::InlineAsmOperand::Const { value, span } => {
                            mir::InlineAsmOperand::Const {
                                value: Box::new(ConstOperand {
                                    span,
                                    user_ty: None,
                                    const_: value,
                                }),
                            }
                        }
                        thir::InlineAsmOperand::SymFn { value } => mir::InlineAsmOperand::SymFn {
                            value: Box::new(this.as_constant(&this.thir[value])),
                        },
                        thir::InlineAsmOperand::SymStatic { def_id } => {
                            mir::InlineAsmOperand::SymStatic { def_id }
                        }
                        thir::InlineAsmOperand::Label { block } => {
                            let target = this.cfg.start_new_block();
                            let target_index = targets.len();
                            targets.push(target);

                            let tmp = this.get_unit_temp();
                            let target =
                                this.ast_block(tmp, target, block, source_info).into_block();
                            this.cfg.terminate(
                                target,
                                source_info,
                                TerminatorKind::goto(destination_block),
                            );

                            mir::InlineAsmOperand::Label { target_index }
                        }
                    })
                    .collect();

                if !expr.ty.is_never() {
                    this.cfg.push_assign_unit(block, source_info, destination, this.tcx);
                }

                let asm_macro = match asm_macro {
                    AsmMacro::Asm | AsmMacro::GlobalAsm => InlineAsmMacro::Asm,
                    AsmMacro::NakedAsm => InlineAsmMacro::NakedAsm,
                };

                this.cfg.terminate(
                    block,
                    source_info,
                    TerminatorKind::InlineAsm {
                        asm_macro,
                        template,
                        operands,
                        options,
                        line_spans,
                        targets: targets.into_boxed_slice(),
                        unwind: if options.contains(InlineAsmOptions::MAY_UNWIND) {
                            UnwindAction::Continue
                        } else {
                            UnwindAction::Unreachable
                        },
                    },
                );
                if options.contains(InlineAsmOptions::MAY_UNWIND) {
                    this.diverge_from(block);
                }
                destination_block.unit()
            }

            // These cases don't actually need a destination
            ExprKind::Assign { .. } | ExprKind::AssignOp { .. } => {
                block = this.stmt_expr(block, expr_id, None).into_block();
                this.cfg.push_assign_unit(block, source_info, destination, this.tcx);
                block.unit()
            }

            ExprKind::Continue { .. }
            | ExprKind::ConstContinue { .. }
            | ExprKind::Break { .. }
            | ExprKind::Return { .. }
            | ExprKind::Become { .. } => {
                block = this.stmt_expr(block, expr_id, None).into_block();
                // No assign, as these have type `!`.
                block.unit()
            }

            // Avoid creating a temporary
            ExprKind::VarRef { .. }
            | ExprKind::UpvarRef { .. }
            | ExprKind::PlaceTypeAscription { .. }
            | ExprKind::ValueTypeAscription { .. }
            | ExprKind::PlaceUnwrapUnsafeBinder { .. }
            | ExprKind::ValueUnwrapUnsafeBinder { .. } => {
                debug_assert!(Category::of(&expr.kind) == Some(Category::Place));

                let place = unpack!(block = this.as_place(block, expr_id));
                let rvalue = Rvalue::Use(this.consume_by_copy_or_move(place), WithRetag::Yes);
                this.cfg.push_assign(block, source_info, destination, rvalue);
                block.unit()
            }
            ExprKind::Index { .. } | ExprKind::Deref { .. } | ExprKind::Field { .. } => {
                debug_assert_eq!(Category::of(&expr.kind), Some(Category::Place));

                // Create a "fake" temporary variable so that we check that the
                // value is Sized. Usually, this is caught in type checking, but
                // in the case of box expr there is no such check.
                if !destination.projection.is_empty() {
                    this.local_decls.push(LocalDecl::new(expr.ty, expr.span));
                }

                let place = unpack!(block = this.as_place(block, expr_id));
                let rvalue = Rvalue::Use(this.consume_by_copy_or_move(place), WithRetag::Yes);
                this.cfg.push_assign(block, source_info, destination, rvalue);
                block.unit()
            }

            ExprKind::Yield { value } => {
                let scope = this.local_temp_lifetime();
                let value = unpack!(
                    block =
                        this.as_operand(block, scope, value, LocalInfo::Boring, NeedsTemporary::No)
                );
                let resume = this.cfg.start_new_block();
                this.cfg.terminate(
                    block,
                    source_info,
                    TerminatorKind::Yield { value, resume, resume_arg: destination, drop: None },
                );
                this.coroutine_drop_cleanup(block);
                resume.unit()
            }

            // these are the cases that are more naturally handled by some other mode
            ExprKind::Unary { .. }
            | ExprKind::Binary { .. }
            | ExprKind::Cast { .. }
            | ExprKind::PointerCoercion { .. }
            | ExprKind::Repeat { .. }
            | ExprKind::Array { .. }
            | ExprKind::Tuple { .. }
            | ExprKind::Closure { .. }
            | ExprKind::ConstBlock { .. }
            | ExprKind::Literal { .. }
            | ExprKind::NamedConst { .. }
            | ExprKind::NonHirLiteral { .. }
            | ExprKind::ZstLiteral { .. }
            | ExprKind::ConstParam { .. }
            | ExprKind::ThreadLocalRef(_)
            | ExprKind::StaticRef { .. }
            | ExprKind::WrapUnsafeBinder { .. } => {
                debug_assert!(match Category::of(&expr.kind).unwrap() {
                    // should be handled above
                    Category::Rvalue(RvalueFunc::Into) => false,

                    // must be handled above or else we get an
                    // infinite loop in the builder; see
                    // e.g., `ExprKind::VarRef` above
                    Category::Place => false,

                    _ => true,
                });

                let rvalue = unpack!(block = this.as_local_rvalue(block, expr_id));
                this.cfg.push_assign(block, source_info, destination, rvalue);
                block.unit()
            }
            ExprKind::Reborrow { source, mutability, target } => {
                let place = unpack!(block = this.as_place(block, source));
                this.cfg.push_assign(
                    block,
                    source_info,
                    destination,
                    Rvalue::Reborrow(target, mutability, place),
                );
                block.unit()
            }

            // FIXME(scrabsha):
            ExprKind::ViewProjection { .. } => unimplemented!(),
        };

        if !expr_is_block_or_scope {
            let popped = this.block_context.pop();
            assert!(popped.is_some());
        }

        block_and
    }

    fn is_let(&self, expr: ExprId) -> bool {
        match self.thir[expr].kind {
            ExprKind::Let { .. } => true,
            ExprKind::Scope { value, .. } => self.is_let(value),
            _ => false,
        }
    }

    /// If `source` is unaligned, make an aligned copy of it,
    /// uniquely borrowing the unaligned place in the process.
    /// Otherwise, return the original place unchanged.
    /// The second element of the tuple is a mutable pointer to the unaligned place.
    ///
    /// Use [`Self::write_through_ptr_unaligned`] once you are done with the aligned copy.
    fn make_aligned_copy_of_place(
        &mut self,
        block: BasicBlock,
        source: Place<'tcx>,
        span: Span,
    ) -> BlockAnd<(Place<'tcx>, Option<Place<'tcx>>)> {
        let this = self; // See "LET_THIS_SELF".

        if alignment::place_unalignment(this.tcx, &this.local_decls, this.typing_env(), source)
            .is_some()
        {
            let ty = source.ty(&this.local_decls, this.tcx).ty;
            let source_info = this.source_info(span);
            let mut_ptr_ty = Ty::new_mut_ptr(this.tcx, ty);
            let mut_ptr_place = this.temp(mut_ptr_ty, span);
            this.cfg.push_assign(
                block,
                source_info,
                mut_ptr_place,
                Rvalue::RawPtr(
                    RawPtrKind::Mut { kind: RawMutBorrowKind::DotUseOfPackedField },
                    source,
                ),
            );

            let const_ptr_ty = Ty::new_imm_ptr(this.tcx, ty);
            let const_ptr_place = this.temp(const_ptr_ty, span);
            this.cfg.push_assign(
                block,
                source_info,
                const_ptr_place,
                Rvalue::Cast(
                    CastKind::PointerCoercion(
                        PointerCoercion::MutToConstPointer,
                        CoercionSource::Implicit,
                    ),
                    Operand::Copy(mut_ptr_place),
                    const_ptr_ty,
                ),
            );

            let aligned_place = this.temp(ty, span);
            let post_read_block = this.cfg.start_new_block();

            let ptr_read_unaligned_def =
                this.tcx.require_lang_item(LangItem::PtrReadUnaligned, span);
            let ptr_read_unaligned_fn =
                Operand::function_handle(this.tcx, ptr_read_unaligned_def, &[ty.into()], span);

            this.cfg.terminate(
                block,
                source_info,
                TerminatorKind::Call {
                    func: ptr_read_unaligned_fn,
                    args: [Spanned { node: Operand::Move(const_ptr_place), span }].into(),
                    unwind: UnwindAction::Unreachable,
                    destination: aligned_place,
                    target: Some(post_read_block),
                    call_source: CallSource::Misc,
                    fn_span: span,
                },
            );

            BlockAnd(post_read_block, (aligned_place, Some(mut_ptr_place)))
        } else {
            BlockAnd(block, (source, None))
        }
    }

    /// Write the value in `source` through the mutable, unaligned pointer in `ptr`.
    fn write_through_ptr_unaligned(
        &mut self,
        block: BasicBlock,
        source: Place<'tcx>,
        ptr: Operand<'tcx>,
        span: Span,
    ) -> BlockAnd<()> {
        let this = self; // See "LET_THIS_SELF".

        let ty = source.ty(&this.local_decls, this.tcx).ty;
        let source_info = this.source_info(span);

        let post_write_block = this.cfg.start_new_block();

        let ptr_write_unaligned_def = this.tcx.require_lang_item(LangItem::PtrWriteUnaligned, span);
        let ptr_write_unaligned_fn =
            Operand::function_handle(this.tcx, ptr_write_unaligned_def, &[ty.into()], span);

        let unit_temp = this.get_unit_temp();

        this.cfg.terminate(
            block,
            source_info,
            TerminatorKind::Call {
                func: ptr_write_unaligned_fn,
                args: [Spanned { node: ptr, span }, Spanned { node: Operand::Move(source), span }]
                    .into(),
                destination: unit_temp,
                target: Some(post_write_block),
                unwind: UnwindAction::Unreachable,
                call_source: CallSource::Misc,
                fn_span: span,
            },
        );

        BlockAnd(post_write_block, ())
    }
}
