//! Emulate x86 LLVM intrinsics

use rustc_ast::ast::{InlineAsmOptions, InlineAsmTemplatePiece};
use rustc_target::asm::*;

use crate::inline_asm::{CInlineAsmOperand, codegen_inline_asm_inner};
use crate::intrinsics::*;
use crate::prelude::*;

/// Maps the x86 compare immediate (the `_CMP_*` encoding, copied from
/// stdarch) used by the `cmp.ps`/`cmp.pd`/`cmp.ss`/`cmp.sd` intrinsics to a
/// Cranelift `FloatCC`. Shared by the vector and scalar compare arms.
fn cmp_pred_to_float_cc(kind: i32) -> FloatCC {
    /// Equal (ordered, non-signaling)
    const _CMP_EQ_OQ: i32 = 0x00;
    /// Less-than (ordered, signaling)
    const _CMP_LT_OS: i32 = 0x01;
    /// Less-than-or-equal (ordered, signaling)
    const _CMP_LE_OS: i32 = 0x02;
    /// Unordered (non-signaling)
    const _CMP_UNORD_Q: i32 = 0x03;
    /// Not-equal (unordered, non-signaling)
    const _CMP_NEQ_UQ: i32 = 0x04;
    /// Not-less-than (unordered, signaling)
    const _CMP_NLT_US: i32 = 0x05;
    /// Not-less-than-or-equal (unordered, signaling)
    const _CMP_NLE_US: i32 = 0x06;
    /// Ordered (non-signaling)
    const _CMP_ORD_Q: i32 = 0x07;
    /// Equal (unordered, non-signaling)
    const _CMP_EQ_UQ: i32 = 0x08;
    /// Not-greater-than-or-equal (unordered, signaling)
    const _CMP_NGE_US: i32 = 0x09;
    /// Not-greater-than (unordered, signaling)
    const _CMP_NGT_US: i32 = 0x0a;
    /// False (ordered, non-signaling)
    const _CMP_FALSE_OQ: i32 = 0x0b;
    /// Not-equal (ordered, non-signaling)
    const _CMP_NEQ_OQ: i32 = 0x0c;
    /// Greater-than-or-equal (ordered, signaling)
    const _CMP_GE_OS: i32 = 0x0d;
    /// Greater-than (ordered, signaling)
    const _CMP_GT_OS: i32 = 0x0e;
    /// True (unordered, non-signaling)
    const _CMP_TRUE_UQ: i32 = 0x0f;
    /// Equal (ordered, signaling)
    const _CMP_EQ_OS: i32 = 0x10;
    /// Less-than (ordered, non-signaling)
    const _CMP_LT_OQ: i32 = 0x11;
    /// Less-than-or-equal (ordered, non-signaling)
    const _CMP_LE_OQ: i32 = 0x12;
    /// Unordered (signaling)
    const _CMP_UNORD_S: i32 = 0x13;
    /// Not-equal (unordered, signaling)
    const _CMP_NEQ_US: i32 = 0x14;
    /// Not-less-than (unordered, non-signaling)
    const _CMP_NLT_UQ: i32 = 0x15;
    /// Not-less-than-or-equal (unordered, non-signaling)
    const _CMP_NLE_UQ: i32 = 0x16;
    /// Ordered (signaling)
    const _CMP_ORD_S: i32 = 0x17;
    /// Equal (unordered, signaling)
    const _CMP_EQ_US: i32 = 0x18;
    /// Not-greater-than-or-equal (unordered, non-signaling)
    const _CMP_NGE_UQ: i32 = 0x19;
    /// Not-greater-than (unordered, signaling)
    const _CMP_NGT_UQ: i32 = 0x1a;
    /// False (ordered, signaling)
    const _CMP_FALSE_OS: i32 = 0x1b;
    /// Not-equal (ordered, signaling)
    const _CMP_NEQ_OS: i32 = 0x1c;
    /// Greater-than-or-equal (ordered, non-signaling)
    const _CMP_GE_OQ: i32 = 0x1d;
    /// Greater-than (ordered, non-signaling)
    const _CMP_GT_OQ: i32 = 0x1e;
    /// True (unordered, signaling)
    const _CMP_TRUE_US: i32 = 0x1f;

    match kind {
        _CMP_EQ_OQ | _CMP_EQ_OS => FloatCC::Equal,
        _CMP_LT_OS | _CMP_LT_OQ => FloatCC::LessThan,
        _CMP_LE_OS | _CMP_LE_OQ => FloatCC::LessThanOrEqual,
        _CMP_UNORD_Q | _CMP_UNORD_S => FloatCC::Unordered,
        _CMP_NEQ_UQ | _CMP_NEQ_US => FloatCC::NotEqual,
        _CMP_NLT_US | _CMP_NLT_UQ => FloatCC::UnorderedOrGreaterThanOrEqual,
        _CMP_NLE_US | _CMP_NLE_UQ => FloatCC::UnorderedOrGreaterThan,
        _CMP_ORD_Q | _CMP_ORD_S => FloatCC::Ordered,
        _CMP_EQ_UQ | _CMP_EQ_US => FloatCC::UnorderedOrEqual,
        _CMP_NGE_US | _CMP_NGE_UQ => FloatCC::UnorderedOrLessThan,
        _CMP_NGT_US | _CMP_NGT_UQ => FloatCC::UnorderedOrLessThanOrEqual,
        _CMP_FALSE_OQ | _CMP_FALSE_OS => todo!(),
        _CMP_NEQ_OQ | _CMP_NEQ_OS => FloatCC::OrderedNotEqual,
        _CMP_GE_OS | _CMP_GE_OQ => FloatCC::GreaterThanOrEqual,
        _CMP_GT_OS | _CMP_GT_OQ => FloatCC::GreaterThan,
        _CMP_TRUE_UQ | _CMP_TRUE_US => todo!(),

        kind => unreachable!("kind {:?}", kind),
    }
}

pub(super) fn codegen_x86_llvm_intrinsic_call<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    intrinsic: &str,
    args: &[Spanned<mir::Operand<'tcx>>],
    ret: CPlace<'tcx>,
    target: Option<BasicBlock>,
    span: Span,
) {
    match intrinsic {
        "llvm.x86.sse2.pause" | "llvm.aarch64.isb" => {
            // Spin loop hint
        }

        "llvm.x86.avx.vzeroupper" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm256_zeroupper&ig_expand=7218
            // Do nothing. It is a perf hint anyway.
        }

        // Used by is_x86_feature_detected!();
        "llvm.x86.xgetbv" => {
            intrinsic_args!(fx, args => (xcr_no); intrinsic);

            let xcr_no = xcr_no.load_scalar(fx);

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String(
                    "
                    xgetbv
                    // out = rdx << 32 | rax
                    shl rdx, 32
                    or rax, rdx
                    "
                    .into(),
                )],
                &[
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::cx)),
                        value: xcr_no,
                    },
                    CInlineAsmOperand::Out {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::ax)),
                        late: true,
                        place: Some(ret),
                    },
                    CInlineAsmOperand::Out {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::dx)),
                        late: true,
                        place: None,
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.sse3.ldu.dq" | "llvm.x86.avx.ldu.dq.256" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_lddqu_si128&ig_expand=4009
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm256_lddqu_si256&ig_expand=4010
            intrinsic_args!(fx, args => (ptr); intrinsic);

            // FIXME correctly handle unalignedness
            let val = CValue::by_ref(Pointer::new(ptr.load_scalar(fx)), ret.layout());
            ret.write_cvalue(fx, val);
        }

        "llvm.x86.avx2.gather.d.d"
        | "llvm.x86.avx2.gather.d.q"
        | "llvm.x86.avx2.gather.d.ps"
        | "llvm.x86.avx2.gather.d.pd"
        | "llvm.x86.avx2.gather.d.d.256"
        | "llvm.x86.avx2.gather.d.q.256"
        | "llvm.x86.avx2.gather.d.ps.256"
        | "llvm.x86.avx2.gather.d.pd.256"
        | "llvm.x86.avx2.gather.q.d"
        | "llvm.x86.avx2.gather.q.q"
        | "llvm.x86.avx2.gather.q.ps"
        | "llvm.x86.avx2.gather.q.pd"
        | "llvm.x86.avx2.gather.q.d.256"
        | "llvm.x86.avx2.gather.q.q.256"
        | "llvm.x86.avx2.gather.q.ps.256"
        | "llvm.x86.avx2.gather.q.pd.256" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_i64gather_pd&ig_expand=3818
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_mask_i64gather_pd&ig_expand=3819
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm256_i64gather_pd&ig_expand=3821
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm256_mask_i64gather_pd&ig_expand=3822
            // ...

            intrinsic_args!(fx, args => (src, ptr, index, mask, scale); intrinsic);

            let (src_lane_count, src_lane_ty) = src.layout().ty.simd_size_and_type(fx.tcx);
            let (index_lane_count, index_lane_ty) = index.layout().ty.simd_size_and_type(fx.tcx);
            let (mask_lane_count, mask_lane_ty) = mask.layout().ty.simd_size_and_type(fx.tcx);
            let (ret_lane_count, ret_lane_ty) = ret.layout().ty.simd_size_and_type(fx.tcx);
            assert_eq!(src_lane_ty, ret_lane_ty);
            assert!(index_lane_ty.is_integral());
            assert_eq!(src_lane_count, mask_lane_count);
            assert_eq!(src_lane_count, ret_lane_count);

            let lane_clif_ty = fx.clif_type(ret_lane_ty).unwrap();
            let index_lane_clif_ty = fx.clif_type(index_lane_ty).unwrap();
            let mask_lane_clif_ty = fx.clif_type(mask_lane_ty).unwrap();
            let ret_lane_layout = fx.layout_of(ret_lane_ty);

            let ptr = ptr.load_scalar(fx);
            let scale = scale.load_scalar(fx);
            let scale = fx.bcx.ins().uextend(types::I64, scale);
            for lane_idx in 0..std::cmp::min(src_lane_count, index_lane_count) {
                let src_lane = src.value_lane(fx, lane_idx).load_scalar(fx);
                let index_lane = index.value_lane(fx, lane_idx).load_scalar(fx);
                let mask_lane = mask.value_lane(fx, lane_idx).load_scalar(fx);
                let mask_lane = fx.bcx.ins().bitcast(
                    mask_lane_clif_ty.as_int(),
                    MemFlagsData::new(),
                    mask_lane,
                );

                let if_enabled = fx.bcx.create_block();
                let if_disabled = fx.bcx.create_block();
                let next = fx.bcx.create_block();
                let res_lane = fx.bcx.append_block_param(next, lane_clif_ty);

                let mask_lane = match mask_lane_clif_ty {
                    types::I32 | types::F32 => {
                        fx.bcx.ins().band_imm_u(mask_lane, 0x8000_0000u64 as i64)
                    }
                    types::I64 | types::F64 => {
                        fx.bcx.ins().band_imm_u(mask_lane, 0x8000_0000_0000_0000u64 as i64)
                    }
                    _ => unreachable!(),
                };
                fx.bcx.ins().brif(mask_lane, if_enabled, &[], if_disabled, &[]);
                fx.bcx.seal_block(if_enabled);
                fx.bcx.seal_block(if_disabled);

                fx.bcx.switch_to_block(if_enabled);
                let index_lane = if index_lane_clif_ty != types::I64 {
                    fx.bcx.ins().sextend(types::I64, index_lane)
                } else {
                    index_lane
                };
                let offset = fx.bcx.ins().imul(index_lane, scale);
                let lane_ptr = fx.bcx.ins().iadd(ptr, offset);
                let res = fx.bcx.ins().load(lane_clif_ty, MemFlagsData::trusted(), lane_ptr, 0);
                fx.bcx.ins().jump(next, &[res.into()]);

                fx.bcx.switch_to_block(if_disabled);
                fx.bcx.ins().jump(next, &[src_lane.into()]);

                fx.bcx.seal_block(next);
                fx.bcx.switch_to_block(next);

                fx.bcx.ins().nop();

                ret.place_lane(fx, lane_idx)
                    .write_cvalue(fx, CValue::by_val(res_lane, ret_lane_layout));
            }

            for lane_idx in std::cmp::min(src_lane_count, index_lane_count)..ret_lane_count {
                let zero_lane = fx.bcx.ins().iconst(mask_lane_clif_ty.as_int(), 0);
                let zero_lane =
                    fx.bcx.ins().bitcast(mask_lane_clif_ty, MemFlagsData::new(), zero_lane);
                ret.place_lane(fx, lane_idx)
                    .write_cvalue(fx, CValue::by_val(zero_lane, ret_lane_layout));
            }
        }

        "llvm.x86.sse.cmp.ps" | "llvm.x86.sse2.cmp.pd"
        | "llvm.x86.avx.cmp.pd.256" | "llvm.x86.avx.cmp.ps.256" => {
            let (x, y, kind) = match args {
                [x, y, kind] => (x, y, kind),
                _ => bug!("wrong number of args for intrinsic {intrinsic}"),
            };
            let x = codegen_operand(fx, &x.node);
            let y = codegen_operand(fx, &y.node);
            let pred = if let Some(pred) =
                crate::constant::mir_operand_get_const_val(fx, &kind.node)
            {
                pred
            } else {
                fx.tcx
                    .dcx()
                    .span_fatal(span, "immediate argument for cmp is not a constant");
            };
            let flt_cc = cmp_pred_to_float_cc(pred.to_u8() as i32);

            simd_pair_for_each_lane(fx, x, y, ret, &|fx, lane_ty, res_lane_ty, x_lane, y_lane| {
                let res_lane = match lane_ty.kind() {
                    ty::Float(_) => fx.bcx.ins().fcmp(flt_cc, x_lane, y_lane),
                    _ => unreachable!("{:?}", lane_ty),
                };
                bool_to_zero_or_max_uint(fx, res_lane_ty, res_lane)
            });
        }
        // COMISS/COMISD and UCOMISS/UCOMISD (all six predicates, both
        // widths): the returned i32 is the result of the corresponding
        // quiet IEEE comparison (0/1); NaN makes the ordered predicates
        // false and `neq` true. comi vs ucomi differ only in exception
        // signalling (masked by default), never in the result. Verified on
        // hardware (Project Ferrum B17).
        "llvm.x86.sse2.comieq.sd"
        | "llvm.x86.sse2.comilt.sd"
        | "llvm.x86.sse2.comile.sd"
        | "llvm.x86.sse2.comigt.sd"
        | "llvm.x86.sse2.comige.sd"
        | "llvm.x86.sse2.comineq.sd"
        | "llvm.x86.sse2.ucomieq.sd"
        | "llvm.x86.sse2.ucomilt.sd"
        | "llvm.x86.sse2.ucomile.sd"
        | "llvm.x86.sse2.ucomigt.sd"
        | "llvm.x86.sse2.ucomige.sd"
        | "llvm.x86.sse2.ucomineq.sd"
        | "llvm.x86.sse.comieq.ss"
        | "llvm.x86.sse.comilt.ss"
        | "llvm.x86.sse.comile.ss"
        | "llvm.x86.sse.comigt.ss"
        | "llvm.x86.sse.comige.ss"
        | "llvm.x86.sse.comineq.ss"
        | "llvm.x86.sse.ucomieq.ss"
        | "llvm.x86.sse.ucomilt.ss"
        | "llvm.x86.sse.ucomile.ss"
        | "llvm.x86.sse.ucomigt.ss"
        | "llvm.x86.sse.ucomige.ss"
        | "llvm.x86.sse.ucomineq.ss" => {
            intrinsic_args!(fx, args => (a, b); intrinsic);

            let flt_cc = if intrinsic.contains("neq") {
                FloatCC::NotEqual
            } else if intrinsic.contains("eq") {
                FloatCC::Equal
            } else if intrinsic.contains("lt") {
                FloatCC::LessThan
            } else if intrinsic.contains("le") {
                FloatCC::LessThanOrEqual
            } else if intrinsic.contains("gt") {
                FloatCC::GreaterThan
            } else {
                FloatCC::GreaterThanOrEqual
            };

            let a_lane = a.value_lane(fx, 0).load_scalar(fx);
            let b_lane = b.value_lane(fx, 0).load_scalar(fx);
            let res = fx.bcx.ins().fcmp(flt_cc, a_lane, b_lane);
            let res = CValue::by_val(
                fx.bcx.ins().uextend(types::I32, res),
                fx.layout_of(fx.tcx.types.i32),
            );
            ret.write_cvalue(fx, res);
        }
        // MAXPS/MAXPD/MAXSD/MAXSS/MINPS/MINPD/MINSD/MINSS and the VEX
        // 256-bit forms:
        // result lane = (a > b) ? a : b for max, (a < b) ? a : b for min,
        // with ordered comparisons (NaN or equal operands yield `b`). For
        // the scalar forms the upper lanes come from `a`. Verified on
        // hardware (Project Ferrum B17).
        //
        // NOTE: the former `sse.max.ps`/`sse.min.ps` arms used Cranelift
        // `fmax`/`fmin`, which propagate NaN; the hardware instructions
        // (MAXPS/MAXPD/... per Intel SDM and verified on AMD EPYC 9355P)
        // return `b` when `a` is NaN, e.g. MAXPS(NaN, 3.0) = 3.0. The
        // differential test caught the divergence, so all forms are lowered
        // here with the explicit compare+select rule.
        // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_max_ps&ig_expand=4357
        // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_min_ps&ig_expand=4489
        "llvm.x86.sse.max.ps"
        | "llvm.x86.sse.min.ps"
        | "llvm.x86.sse2.max.pd"
        | "llvm.x86.sse2.max.sd"
        | "llvm.x86.sse2.min.pd"
        | "llvm.x86.sse2.min.sd"
        | "llvm.x86.sse.max.ss"
        | "llvm.x86.sse.min.ss"
        | "llvm.x86.avx.max.ps.256"
        | "llvm.x86.avx.max.pd.256"
        | "llvm.x86.avx.min.ps.256"
        | "llvm.x86.avx.min.pd.256" => {
            intrinsic_args!(fx, args => (a, b); intrinsic);

            let flt_cc = if intrinsic.contains("max") {
                FloatCC::GreaterThan
            } else {
                FloatCC::LessThan
            };
            let (lane_count, lane_ty) = a.layout().ty.simd_size_and_type(fx.tcx);
            let scalar = intrinsic.ends_with(".sd") || intrinsic.ends_with(".ss");

            if scalar {
                let lane_layout = fx.layout_of(lane_ty);
                let a0 = a.value_lane(fx, 0).load_scalar(fx);
                let b0 = b.value_lane(fx, 0).load_scalar(fx);
                let cond = fx.bcx.ins().fcmp(flt_cc, a0, b0);
                let res0 = fx.bcx.ins().select(cond, a0, b0);
                ret.place_lane(fx, 0)
                    .write_cvalue(fx, CValue::by_val(res0, lane_layout));
                for i in 1..lane_count {
                    let a_lane = a.value_lane(fx, i).load_scalar(fx);
                    ret.place_lane(fx, i)
                        .write_cvalue(fx, CValue::by_val(a_lane, lane_layout));
                }
            } else {
                // FIXME use vector instructions when possible
                simd_pair_for_each_lane(fx, a, b, ret, &|fx, _lane_ty, _res_lane_ty, a_lane, b_lane| {
                    let cond = fx.bcx.ins().fcmp(flt_cc, a_lane, b_lane);
                    fx.bcx.ins().select(cond, a_lane, b_lane)
                });
            }
        }
        // Scalar CMPSS/CMPSD (all predicates): lane 0 gets the comparison
        // mask (all-ones or 0); the upper lanes are copied from `a` (stdarch
        // documentation). Shares the immediate mapping with the vector arm.
        "llvm.x86.sse.cmp.ss" | "llvm.x86.sse2.cmp.sd" => {
            let (x, y, kind) = match args {
                [x, y, kind] => (x, y, kind),
                _ => bug!("wrong number of args for intrinsic {intrinsic}"),
            };
            let x = codegen_operand(fx, &x.node);
            let y = codegen_operand(fx, &y.node);
            let pred = if let Some(pred) =
                crate::constant::mir_operand_get_const_val(fx, &kind.node)
            {
                pred
            } else {
                fx.tcx
                    .dcx()
                    .span_fatal(span, "immediate argument for cmp is not a constant");
            };
            let flt_cc = cmp_pred_to_float_cc(pred.to_u8() as i32);

            let (lane_count, lane_ty) = x.layout().ty.simd_size_and_type(fx.tcx);
            let lane_layout = fx.layout_of(lane_ty);
            let x0 = x.value_lane(fx, 0).load_scalar(fx);
            let y0 = y.value_lane(fx, 0).load_scalar(fx);
            let res = fx.bcx.ins().fcmp(flt_cc, x0, y0);
            let mask = bool_to_zero_or_max_uint(fx, lane_ty, res);
            ret.place_lane(fx, 0)
                .write_cvalue(fx, CValue::by_val(mask, lane_layout));
            for i in 1..lane_count {
                let x_lane = x.value_lane(fx, i).load_scalar(fx);
                ret.place_lane(fx, i)
                    .write_cvalue(fx, CValue::by_val(x_lane, lane_layout));
            }
        }
        // ROUNDPS/ROUNDPD/ROUNDSS/ROUNDSD (SSE4.1) and VROUNDPS/VROUNDPD
        // (AVX 256-bit): per-lane rounding selected by imm8[1:0] (00
        // nearest-even, 01 floor, 10 ceiling, 11 truncate); imm8[2] (MC)
        // selects the MXCSR rounding mode instead of the imm bits. NaN
        // keeps its sign; inf/+-0 are preserved; the scalar forms round the
        // second operand's lane 0 and keep the upper lanes from the first.
        // Lowered with inline asm so the instruction itself implements
        // MC/NaN/signed-zero exactly like hardware (Cranelift 0.135 has no
        // rounding instructions). The 256-bit forms are split into two
        // 128-bit halves that are rounded independently (VROUNDPS/VROUNDPD
        // treat each 128-bit lane group independently, and Cranelift 0.135's
        // inline-asm operand path rejects vectors wider than 128 bits - the
        // x64 ABI rc_for_type). Verified on hardware (Project Ferrum B17,
        // documentation/round-semantica.md).
        "llvm.x86.sse41.round.pd"
        | "llvm.x86.sse41.round.ps"
        | "llvm.x86.sse41.round.sd"
        | "llvm.x86.sse41.round.ss"
        | "llvm.x86.avx.round.pd.256"
        | "llvm.x86.avx.round.ps.256" => {
            let scalar = intrinsic.ends_with(".ss") || intrinsic.ends_with(".sd");
            let f32_form = intrinsic.contains(".ps") || intrinsic.ends_with(".ss");
            let imm_node = &args[if scalar { 2 } else { 1 }].node;
            let imm8 = if let Some(imm) =
                crate::constant::mir_operand_get_const_val(fx, imm_node)
            {
                // o imediato do round chega como i32 (ScalarInt de 4 bytes)
                imm.to_u32()
            } else {
                fx.tcx
                    .dcx()
                    .span_fatal(span, "rounding immediate is not a constant");
            };

            // Emite um round de 128 bits (vetor ou escalar) via inline asm.
            fn emit_round_128<'tcx>(
                fx: &mut FunctionCx<'_, '_, 'tcx>,
                a: Value,
                b: Option<Value>,
                imm8: u32,
                ret: CPlace<'tcx>,
                scalar: bool,
                f32_form: bool,
            ) {
                let (template, operands) = if scalar {
                    let b = b.unwrap();
                    let mnemonic = if f32_form { "roundss" } else { "roundsd" };
                    (
                        format!("{mnemonic} xmm0, xmm1, {imm8}"),
                        vec![
                            CInlineAsmOperand::InOut {
                                reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                    X86InlineAsmReg::xmm0,
                                )),
                                _late: true,
                                in_value: a,
                                out_place: Some(ret),
                            },
                            CInlineAsmOperand::In {
                                reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                    X86InlineAsmReg::xmm1,
                                )),
                                value: b,
                            },
                        ],
                    )
                } else {
                    let mnemonic = if f32_form { "roundps" } else { "roundpd" };
                    (
                        format!("{mnemonic} xmm0, xmm0, {imm8}"),
                        vec![CInlineAsmOperand::InOut {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::xmm0,
                            )),
                            _late: true,
                            in_value: a,
                            out_place: Some(ret),
                        }],
                    )
                };
                codegen_inline_asm_inner(
                    fx,
                    &[InlineAsmTemplatePiece::String(template.into())],
                    &operands,
                    InlineAsmOptions::NOSTACK | InlineAsmOptions::NOMEM,
                );
            }

            if scalar {
                let a = codegen_operand(fx, &args[0].node).load_scalar(fx);
                let b = codegen_operand(fx, &args[1].node).load_scalar(fx);
                emit_round_128(fx, a, Some(b), imm8, ret, true, f32_form);
            } else if intrinsic.ends_with(".256") {
                // Divide o vetor de 256 bits em duas metades de 128 bits,
                // arredonda cada uma separadamente e escreve direto em ret.
                let (lane_count, lane_ty) = ret.layout().ty.simd_size_and_type(fx.tcx);
                let half_lanes = lane_count / 2;
                let half_clif_ty = fx
                    .clif_type(lane_ty)
                    .unwrap()
                    .by(u32::try_from(half_lanes).unwrap())
                    .unwrap();
                // O lugar de cada metade usa o layout de i128 (16 bytes): a
                // saida do inline asm e uma copia de 16 bytes de bits, e o
                // loop de saida de call_inline_asm so aceita tipos que
                // clif_type mapeia (arrays simples retornam None). i128 e um
                // contêiner de 16 bytes adequado; a escrita e uma copia de
                // bits identica.
                let half_layout = fx.layout_of(fx.tcx.types.i128);
                // Carrega as duas metades de 128 bits diretamente da memoria
                // do argumento, evitando materializar o valor f32x8 de 256
                // bits (o codegen de vetores > 128 bits esbarra em uma
                // limitacao do Cranelift 0.135). O argumento de um intrinsic
                // AVX 256-bit vive em memoria.
                let a_cvalue = codegen_operand(fx, &args[0].node);
                let (a_ptr, _) = a_cvalue
                    .try_to_ptr()
                    .expect("round 256-bit: o argumento deve estar em memoria");
                let lo = a_ptr
                    .offset_i64(fx, 0)
                    .load(fx, half_clif_ty, MemFlagsData::trusted());
                let hi = a_ptr
                    .offset_i64(fx, 16)
                    .load(fx, half_clif_ty, MemFlagsData::trusted());
                let ret_ptr = ret.to_ptr();
                let hi_ptr = ret_ptr.offset_i64(fx, 16);
                emit_round_128(
                    fx,
                    lo,
                    None,
                    imm8,
                    CPlace::for_ptr(ret_ptr, half_layout),
                    false,
                    f32_form,
                );
                emit_round_128(
                    fx,
                    hi,
                    None,
                    imm8,
                    CPlace::for_ptr(hi_ptr, half_layout),
                    false,
                    f32_form,
                );
            } else {
                let a = codegen_operand(fx, &args[0].node).load_scalar(fx);
                emit_round_128(fx, a, None, imm8, ret, false, f32_form);
            }
        }
        "llvm.x86.ssse3.pshuf.b.128" | "llvm.x86.avx2.pshuf.b" => {
            let (a, b) = match args {
                [a, b] => (a, b),
                _ => bug!("wrong number of args for intrinsic {intrinsic}"),
            };
            let a = codegen_operand(fx, &a.node);
            let b = codegen_operand(fx, &b.node);

            // Based on the pseudocode at https://github.com/rust-lang/stdarch/blob/1cfbca8b38fd9b4282b2f054f61c6ca69fc7ce29/crates/core_arch/src/x86/avx2.rs#L2319-L2332
            let zero = fx.bcx.ins().iconst(types::I8, 0);
            for i in 0..16 {
                let b_lane = b.value_lane(fx, i).load_scalar(fx);
                let is_zero = fx.bcx.ins().band_imm_u(b_lane, 0x80);
                let a_idx = fx.bcx.ins().band_imm_u(b_lane, 0xf);
                let a_idx = fx.bcx.ins().uextend(fx.pointer_type, a_idx);
                let a_lane = a.value_lane_dyn(fx, a_idx).load_scalar(fx);
                let res = fx.bcx.ins().select(is_zero, zero, a_lane);
                ret.place_lane(fx, i).to_ptr().store(fx, res, MemFlagsData::trusted());
            }

            if intrinsic == "llvm.x86.avx2.pshuf.b" {
                for i in 16..32 {
                    let b_lane = b.value_lane(fx, i).load_scalar(fx);
                    let is_zero = fx.bcx.ins().band_imm_u(b_lane, 0x80);
                    let b_lane_masked = fx.bcx.ins().band_imm_u(b_lane, 0xf);
                    let a_idx = fx.bcx.ins().iadd_imm_u(b_lane_masked, 16);
                    let a_idx = fx.bcx.ins().uextend(fx.pointer_type, a_idx);
                    let a_lane = a.value_lane_dyn(fx, a_idx).load_scalar(fx);
                    let res = fx.bcx.ins().select(is_zero, zero, a_lane);
                    ret.place_lane(fx, i).to_ptr().store(fx, res, MemFlagsData::trusted());
                }
            }
        }
        "llvm.x86.avx2.permd" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm256_permutevar8x32_epi32
            intrinsic_args!(fx, args => (a, idx); intrinsic);

            for j in 0..=7 {
                let index = idx.value_typed_lane(fx, fx.tcx.types.u32, j).load_scalar(fx);
                let index = fx.bcx.ins().uextend(fx.pointer_type, index);
                let value = a.value_lane_dyn(fx, index).load_scalar(fx);
                ret.place_typed_lane(fx, fx.tcx.types.u32, j).to_ptr().store(
                    fx,
                    value,
                    MemFlagsData::trusted(),
                );
            }
        }
        "llvm.x86.avx2.vperm2i128"
        | "llvm.x86.avx.vperm2f128.ps.256"
        | "llvm.x86.avx.vperm2f128.pd.256" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm256_permute2x128_si256
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm256_permute2f128_ps
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm256_permute2f128_pd
            let (a, b, imm8) = match args {
                [a, b, imm8] => (a, b, imm8),
                _ => bug!("wrong number of args for intrinsic {intrinsic}"),
            };
            let a = codegen_operand(fx, &a.node);
            let b = codegen_operand(fx, &b.node);
            let imm8 = codegen_operand(fx, &imm8.node).load_scalar(fx);

            let a_low = a.value_typed_lane(fx, fx.tcx.types.u128, 0).load_scalar(fx);
            let a_high = a.value_typed_lane(fx, fx.tcx.types.u128, 1).load_scalar(fx);

            let b_low = b.value_typed_lane(fx, fx.tcx.types.u128, 0).load_scalar(fx);
            let b_high = b.value_typed_lane(fx, fx.tcx.types.u128, 1).load_scalar(fx);

            fn select4(
                fx: &mut FunctionCx<'_, '_, '_>,
                a_high: Value,
                a_low: Value,
                b_high: Value,
                b_low: Value,
                control: Value,
            ) -> Value {
                let a_or_b = fx.bcx.ins().band_imm_u(control, 0b0010);
                let high_or_low = fx.bcx.ins().band_imm_u(control, 0b0001);
                let is_zero = fx.bcx.ins().band_imm_u(control, 0b1000);

                let zero = fx.bcx.ins().iconst(types::I64, 0);
                let zero = fx.bcx.ins().iconcat(zero, zero);

                let res_a = fx.bcx.ins().select(high_or_low, a_high, a_low);
                let res_b = fx.bcx.ins().select(high_or_low, b_high, b_low);
                let res = fx.bcx.ins().select(a_or_b, res_b, res_a);
                fx.bcx.ins().select(is_zero, zero, res)
            }

            let control0 = imm8;
            let res_low = select4(fx, a_high, a_low, b_high, b_low, control0);

            let control1 = fx.bcx.ins().ushr_imm_u(imm8, 4);
            let res_high = select4(fx, a_high, a_low, b_high, b_low, control1);

            ret.place_typed_lane(fx, fx.tcx.types.u128, 0).to_ptr().store(
                fx,
                res_low,
                MemFlagsData::trusted(),
            );
            ret.place_typed_lane(fx, fx.tcx.types.u128, 1).to_ptr().store(
                fx,
                res_high,
                MemFlagsData::trusted(),
            );
        }
        "llvm.x86.ssse3.pabs.b.128" | "llvm.x86.ssse3.pabs.w.128" | "llvm.x86.ssse3.pabs.d.128" => {
            intrinsic_args!(fx, args => (a); intrinsic);

            simd_for_each_lane(fx, a, ret, &|fx, _lane_ty, _res_lane_ty, lane| {
                fx.bcx.ins().iabs(lane)
            });
        }
        "llvm.x86.sse2.cvttps2dq" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_cvttps_epi32&ig_expand=2429
            intrinsic_args!(fx, args => (a); intrinsic);
            let a = a.load_scalar(fx);

            let value = fx.bcx.ins().x86_cvtt2dq(types::I32X4, a);
            let cvalue = CValue::by_val(value, ret.layout());
            ret.write_cvalue(fx, cvalue);
        }
        "llvm.x86.sse2.cvtps2dq" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_cvtps_epi32
            intrinsic_args!(fx, args => (a); intrinsic);
            let a = a.load_scalar(fx);

            // Using inline asm instead of fcvt_to_sint_sat as unrepresentable values are turned
            // into 0x80000000 for which Cranelift doesn't have a native instruction.
            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String("cvtps2dq xmm0, xmm0".into())],
                &[CInlineAsmOperand::InOut {
                    reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                    _late: true,
                    in_value: a,
                    out_place: Some(ret),
                }],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }
        // Packed double->int conversions (Project Ferrum, backlog B17 lote
        // e). cvtpd2dq rounds per MXCSR, cvttpd2dq truncates; both convert
        // the two packed doubles of a __m128d to two i32 (low 64 bits of the
        // result, upper zeroed). Like cvtps2dq, lowered with inline asm so
        // unrepresentable values become 0x80000000 (Cranelift has no native
        // instruction for that).
        "llvm.x86.sse2.cvtpd2dq" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_cvtpd_epi32
            intrinsic_args!(fx, args => (a); intrinsic);
            let a = a.load_scalar(fx);
            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String("cvtpd2dq xmm0, xmm0".into())],
                &[CInlineAsmOperand::InOut {
                    reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                    _late: true,
                    in_value: a,
                    out_place: Some(ret),
                }],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }
        "llvm.x86.sse2.cvttpd2dq" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_cvttpd_epi32
            intrinsic_args!(fx, args => (a); intrinsic);
            let a = a.load_scalar(fx);
            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String("cvttpd2dq xmm0, xmm0".into())],
                &[CInlineAsmOperand::InOut {
                    reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                    _late: true,
                    in_value: a,
                    out_place: Some(ret),
                }],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }
        "llvm.x86.addcarry.32" | "llvm.x86.addcarry.64" => {
            intrinsic_args!(fx, args => (c_in, a, b); intrinsic);
            let c_in = c_in.load_scalar(fx);

            let (cb_out, c) = llvm_add_sub(fx, BinOp::Add, c_in, a, b);

            let layout = fx.layout_of(Ty::new_tup(fx.tcx, &[fx.tcx.types.u8, a.layout().ty]));
            let val = CValue::by_val_pair(cb_out, c, layout);
            ret.write_cvalue(fx, val);
        }
        "llvm.x86.addcarryx.u32" | "llvm.x86.addcarryx.u64" => {
            intrinsic_args!(fx, args => (c_in, a, b, out); intrinsic);
            let c_in = c_in.load_scalar(fx);

            let (cb_out, c) = llvm_add_sub(fx, BinOp::Add, c_in, a, b);

            Pointer::new(out.load_scalar(fx)).store(fx, c, MemFlagsData::trusted());
            ret.write_cvalue(fx, CValue::by_val(cb_out, fx.layout_of(fx.tcx.types.u8)));
        }
        "llvm.x86.subborrow.32" | "llvm.x86.subborrow.64" => {
            intrinsic_args!(fx, args => (b_in, a, b); intrinsic);
            let b_in = b_in.load_scalar(fx);

            let (cb_out, c) = llvm_add_sub(fx, BinOp::Sub, b_in, a, b);

            let layout = fx.layout_of(Ty::new_tup(fx.tcx, &[fx.tcx.types.u8, a.layout().ty]));
            let val = CValue::by_val_pair(cb_out, c, layout);
            ret.write_cvalue(fx, val);
        }
        "llvm.x86.sse2.pavg.b" | "llvm.x86.sse2.pavg.w" => {
            intrinsic_args!(fx, args => (a, b); intrinsic);

            // FIXME use vector instructions when possible
            simd_pair_for_each_lane(
                fx,
                a,
                b,
                ret,
                &|fx, _lane_ty, _res_lane_ty, a_lane, b_lane| {
                    // (a + b + 1) >> 1
                    let lane_ty = fx.bcx.func.dfg.value_type(a_lane);
                    let a_lane = fx.bcx.ins().uextend(lane_ty.double_width().unwrap(), a_lane);
                    let b_lane = fx.bcx.ins().uextend(lane_ty.double_width().unwrap(), b_lane);
                    let sum = fx.bcx.ins().iadd(a_lane, b_lane);
                    let num_plus_one = fx.bcx.ins().iadd_imm_u(sum, 1);
                    let res = fx.bcx.ins().ushr_imm_u(num_plus_one, 1);
                    fx.bcx.ins().ireduce(lane_ty, res)
                },
            );
        }
        // PSRAW/VPSRAW (all widths): the shift count is a single value shared
        // by all lanes — the low 64 bits of the count operand (Intel SDM; the
        // VEX 256-bit forms take a 128-bit count operand, same rule). Counts
        // >= the lane width sign-fill the result, which `umin` to width-1
        // reproduces exactly. Verified on hardware (Project Ferrum B17).
        "llvm.x86.sse2.psra.w" | "llvm.x86.sse2.psra.d"
        | "llvm.x86.avx2.psra.w" | "llvm.x86.avx2.psra.d" => {
            intrinsic_args!(fx, args => (a, count); intrinsic);

            let count_lane = count.force_stack(fx).0.load(fx, types::I64, MemFlagsData::trusted());
            let lane_ty = fx.clif_type(a.layout().ty.simd_size_and_type(fx.tcx).1).unwrap();
            let max_count = fx.bcx.ins().iconst(types::I64, i64::from(lane_ty.bits() - 1));
            let saturated_count = fx.bcx.ins().umin(count_lane, max_count);

            // FIXME use vector instructions when possible
            simd_for_each_lane(fx, a, ret, &|fx, _lane_ty, _res_lane_ty, a_lane| {
                fx.bcx.ins().sshr(a_lane, saturated_count)
            });
        }
        // PSLLW/PSLLD/PSLLQ, PSRLW/PSRLD/PSRLQ and the VEX 256-bit forms
        // (VPSLL*/VPSRL* ymm, xmm): the shift count is a single value shared
        // by all lanes — the low 64 bits of the count operand (Intel SDM;
        // verified on hardware and against the SDM, Project Ferrum B17).
        // Counts >= the lane width ZERO the result (unlike PSRAW, which
        // sign-fills).
        "llvm.x86.sse2.psll.w"
        | "llvm.x86.sse2.psll.d"
        | "llvm.x86.sse2.psll.q"
        | "llvm.x86.sse2.psrl.w"
        | "llvm.x86.sse2.psrl.d"
        | "llvm.x86.sse2.psrl.q"
        | "llvm.x86.avx2.psll.w"
        | "llvm.x86.avx2.psll.d"
        | "llvm.x86.avx2.psll.q"
        | "llvm.x86.avx2.psrl.w"
        | "llvm.x86.avx2.psrl.d"
        | "llvm.x86.avx2.psrl.q" => {
            intrinsic_args!(fx, args => (a, count); intrinsic);

            let count_lane = count.force_stack(fx).0.load(fx, types::I64, MemFlagsData::trusted());
            let lane_ty = fx.clif_type(a.layout().ty.simd_size_and_type(fx.tcx).1).unwrap();
            let lane_bits = i64::from(lane_ty.bits());
            let in_range = fx
                .bcx
                .ins()
                .icmp_imm_u(IntCC::UnsignedLessThan, count_lane, lane_bits);
            let max_i64 = fx.bcx.ins().iconst(types::I64, lane_bits - 1);
            let safe_count = fx.bcx.ins().umin(count_lane, max_i64);
            let is_sll = intrinsic.contains("psll");

            // FIXME use vector instructions when possible
            simd_for_each_lane(fx, a, ret, &|fx, lane_ty, _res_lane_ty, a_lane| {
                let shifted = if is_sll {
                    fx.bcx.ins().ishl(a_lane, safe_count)
                } else {
                    fx.bcx.ins().ushr(a_lane, safe_count)
                };
                let zero_ty = fx.clif_type(lane_ty).unwrap();
                let zero = fx.bcx.ins().iconst(zero_ty, 0);
                fx.bcx.ins().select(in_range, shifted, zero)
            });
        }
        // VPSLLVD/VPSLLVQ, VPSRLVD/VPSRLVQ, VPSRAVD (128 and 256-bit forms):
        // PER-LANE shift counts. Counts >= the lane width zero the result
        // (VPSLLV*/VPSRLV*) or sign-fill it (VPSRAVD); negative counts behave
        // as large unsigned values. Verified on hardware (Project Ferrum B17).
        "llvm.x86.avx2.psllv.d"
        | "llvm.x86.avx2.psllv.d.256"
        | "llvm.x86.avx2.psllv.q"
        | "llvm.x86.avx2.psllv.q.256"
        | "llvm.x86.avx2.psrlv.d"
        | "llvm.x86.avx2.psrlv.d.256"
        | "llvm.x86.avx2.psrlv.q"
        | "llvm.x86.avx2.psrlv.q.256"
        | "llvm.x86.avx2.psrav.d"
        | "llvm.x86.avx2.psrav.d.256" => {
            intrinsic_args!(fx, args => (a, count); intrinsic);

            let lane_rust_ty = a.layout().ty.simd_size_and_type(fx.tcx).1;
            let lane_clif_ty = fx.clif_type(lane_rust_ty).unwrap();
            let lane_bits = i64::from(lane_clif_ty.bits());
            let max_count = fx.bcx.ins().iconst(lane_clif_ty, lane_bits - 1);
            let is_psrav = intrinsic.contains("psrav");
            let is_sll = intrinsic.contains("psll");

            // FIXME use vector instructions when possible
            simd_pair_for_each_lane(fx, a, count, ret, &|fx, _lane_ty, _res_lane_ty, a_lane, c_lane| {
                // umin to width-1 reproduces sign-fill for VPSRAVD; for the
                // zero-fill forms an explicit select is required.
                let safe_count = fx.bcx.ins().umin(c_lane, max_count);
                let shifted = if is_psrav {
                    fx.bcx.ins().sshr(a_lane, safe_count)
                } else if is_sll {
                    fx.bcx.ins().ishl(a_lane, safe_count)
                } else {
                    fx.bcx.ins().ushr(a_lane, safe_count)
                };
                if is_psrav {
                    shifted
                } else {
                    let in_range = fx.bcx.ins().icmp_imm_u(
                        IntCC::UnsignedLessThan,
                        c_lane,
                        lane_bits,
                    );
                    let zero = fx.bcx.ins().iconst(lane_clif_ty, 0);
                    fx.bcx.ins().select(in_range, shifted, zero)
                }
            });
        }
        // VPSIGNB/VPSIGNW/VPSIGND (AVX2) and the SSSE3 128-bit forms: per
        // lane, the sign of `b` selects the result: positive -> a, negative
        // -> -a (wrapping), zero -> 0. Verified on hardware, including
        // i16::MIN/i32::MIN negation wrapping to themselves (Project Ferrum
        // B17).
        "llvm.x86.avx2.psign.b"
        | "llvm.x86.avx2.psign.w"
        | "llvm.x86.avx2.psign.d"
        | "llvm.x86.ssse3.psign.b.128"
        | "llvm.x86.ssse3.psign.w.128"
        | "llvm.x86.ssse3.psign.d.128" => {
            intrinsic_args!(fx, args => (a, b); intrinsic);

            let lane_clif_ty = fx
                .clif_type(a.layout().ty.simd_size_and_type(fx.tcx).1)
                .unwrap();

            // FIXME use vector instructions when possible
            simd_pair_for_each_lane(fx, a, b, ret, &|fx, _lane_ty, _res_lane_ty, a_lane, b_lane| {
                let neg_a = fx.bcx.ins().ineg(a_lane);
                let b_positive =
                    fx.bcx.ins().icmp_imm_s(IntCC::SignedGreaterThan, b_lane, 0);
                let b_negative =
                    fx.bcx.ins().icmp_imm_s(IntCC::SignedLessThan, b_lane, 0);
                let zero = fx.bcx.ins().iconst(lane_clif_ty, 0);
                let negated = fx.bcx.ins().select(b_negative, neg_a, zero);
                fx.bcx.ins().select(b_positive, a_lane, negated)
            });
        }
        "llvm.x86.sse2.psad.bw" | "llvm.x86.avx2.psad.bw" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_sad_epu8&ig_expand=5770
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm256_sad_epu8&ig_expand=5771
            intrinsic_args!(fx, args => (a, b); intrinsic);

            assert_eq!(a.layout(), b.layout());
            let layout = a.layout();

            let (lane_count, lane_ty) = layout.ty.simd_size_and_type(fx.tcx);
            let (ret_lane_count, ret_lane_ty) = ret.layout().ty.simd_size_and_type(fx.tcx);
            assert_eq!(lane_ty, fx.tcx.types.u8);
            assert_eq!(ret_lane_ty, fx.tcx.types.u64);
            assert_eq!(lane_count, ret_lane_count * 8);

            let ret_lane_layout = fx.layout_of(fx.tcx.types.u64);
            for out_lane_idx in 0..lane_count / 8 {
                let mut lane_diff_acc = fx.bcx.ins().iconst(types::I64, 0);

                for lane_idx in out_lane_idx * 8..out_lane_idx * 8 + 8 {
                    let a_lane = a.value_lane(fx, lane_idx).load_scalar(fx);
                    let a_lane = fx.bcx.ins().uextend(types::I16, a_lane);
                    let b_lane = b.value_lane(fx, lane_idx).load_scalar(fx);
                    let b_lane = fx.bcx.ins().uextend(types::I16, b_lane);

                    let lane_diff = fx.bcx.ins().isub(a_lane, b_lane);
                    let abs_lane_diff = fx.bcx.ins().iabs(lane_diff);
                    let abs_lane_diff = fx.bcx.ins().uextend(types::I64, abs_lane_diff);
                    lane_diff_acc = fx.bcx.ins().iadd(lane_diff_acc, abs_lane_diff);
                }

                let res_lane = CValue::by_val(lane_diff_acc, ret_lane_layout);

                ret.place_lane(fx, out_lane_idx).write_cvalue(fx, res_lane);
            }
        }
        "llvm.x86.ssse3.pmadd.ub.sw.128" | "llvm.x86.avx2.pmadd.ub.sw" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_maddubs_epi16&ig_expand=4267
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm256_maddubs_epi16&ig_expand=4270
            intrinsic_args!(fx, args => (a, b); intrinsic);

            let (lane_count, lane_ty) = a.layout().ty.simd_size_and_type(fx.tcx);
            let (ret_lane_count, ret_lane_ty) = ret.layout().ty.simd_size_and_type(fx.tcx);
            assert_eq!(lane_ty, fx.tcx.types.u8);
            assert_eq!(ret_lane_ty, fx.tcx.types.i16);
            assert_eq!(lane_count, ret_lane_count * 2);

            let ret_lane_layout = fx.layout_of(fx.tcx.types.i16);
            for out_lane_idx in 0..lane_count / 2 {
                let a_lane0 = a.value_lane(fx, out_lane_idx * 2).load_scalar(fx);
                let a_lane0 = fx.bcx.ins().uextend(types::I16, a_lane0);
                let b_lane0 = b.value_lane(fx, out_lane_idx * 2).load_scalar(fx);
                let b_lane0 = fx.bcx.ins().sextend(types::I16, b_lane0);

                let a_lane1 = a.value_lane(fx, out_lane_idx * 2 + 1).load_scalar(fx);
                let a_lane1 = fx.bcx.ins().uextend(types::I16, a_lane1);
                let b_lane1 = b.value_lane(fx, out_lane_idx * 2 + 1).load_scalar(fx);
                let b_lane1 = fx.bcx.ins().sextend(types::I16, b_lane1);

                let mul0: Value = fx.bcx.ins().imul(a_lane0, b_lane0);
                let mul1 = fx.bcx.ins().imul(a_lane1, b_lane1);

                let (val, has_overflow) = fx.bcx.ins().sadd_overflow(mul0, mul1);

                let rhs_ge_zero = fx.bcx.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, mul1, 0);

                let min = fx.bcx.ins().iconst(types::I16, i64::from(i16::MIN as u16));
                let max = fx.bcx.ins().iconst(types::I16, i64::from(i16::MAX as u16));

                let sat_val = fx.bcx.ins().select(rhs_ge_zero, max, min);
                let res_lane = fx.bcx.ins().select(has_overflow, sat_val, val);

                let res_lane = CValue::by_val(res_lane, ret_lane_layout);

                ret.place_lane(fx, out_lane_idx).write_cvalue(fx, res_lane);
            }
        }
        "llvm.x86.sse2.pmadd.wd" | "llvm.x86.avx2.pmadd.wd" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_madd_epi16&ig_expand=4231
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm256_madd_epi16&ig_expand=4234
            intrinsic_args!(fx, args => (a, b); intrinsic);

            assert_eq!(a.layout(), b.layout());
            let layout = a.layout();

            let (lane_count, lane_ty) = layout.ty.simd_size_and_type(fx.tcx);
            let (ret_lane_count, ret_lane_ty) = ret.layout().ty.simd_size_and_type(fx.tcx);
            assert_eq!(lane_ty, fx.tcx.types.i16);
            assert_eq!(ret_lane_ty, fx.tcx.types.i32);
            assert_eq!(lane_count, ret_lane_count * 2);

            let ret_lane_layout = fx.layout_of(fx.tcx.types.i32);
            for out_lane_idx in 0..lane_count / 2 {
                let a_lane0 = a.value_lane(fx, out_lane_idx * 2).load_scalar(fx);
                let a_lane0 = fx.bcx.ins().sextend(types::I32, a_lane0);
                let b_lane0 = b.value_lane(fx, out_lane_idx * 2).load_scalar(fx);
                let b_lane0 = fx.bcx.ins().sextend(types::I32, b_lane0);

                let a_lane1 = a.value_lane(fx, out_lane_idx * 2 + 1).load_scalar(fx);
                let a_lane1 = fx.bcx.ins().sextend(types::I32, a_lane1);
                let b_lane1 = b.value_lane(fx, out_lane_idx * 2 + 1).load_scalar(fx);
                let b_lane1 = fx.bcx.ins().sextend(types::I32, b_lane1);

                let mul0: Value = fx.bcx.ins().imul(a_lane0, b_lane0);
                let mul1 = fx.bcx.ins().imul(a_lane1, b_lane1);

                let res_lane = fx.bcx.ins().iadd(mul0, mul1);
                let res_lane = CValue::by_val(res_lane, ret_lane_layout);

                ret.place_lane(fx, out_lane_idx).write_cvalue(fx, res_lane);
            }
        }

        "llvm.x86.ssse3.pmul.hr.sw.128" | "llvm.x86.avx2.pmul.hr.sw" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_mulhrs_epi16&ig_expand=4782
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm256_mulhrs_epi16
            // Per-lane semantics, identical for the 128-bit (PMULHRSW) and
            // 256-bit (VPMULHRSW) forms:
            //   result = (((a as i32) * (b as i32) + 16384) >> 15) as i16
            // The arithmetic shift floors, and the result truncates to i16
            // WITHOUT saturation. Verified against hardware on AMD EPYC 9355P
            // (e.g. (-32768) * (-32768) yields -32768, not 32767).
            // The ((x >> 14) + 1) >> 1 below is an unsigned-shift formulation
            // of floor((x + 16384) / 32768) modulo 2^16, valid for the full
            // i32 range of `x`.
            intrinsic_args!(fx, args => (a, b); intrinsic);

            assert_eq!(a.layout(), b.layout());
            let layout = a.layout();

            let (lane_count, lane_ty) = layout.ty.simd_size_and_type(fx.tcx);
            let (ret_lane_count, ret_lane_ty) = ret.layout().ty.simd_size_and_type(fx.tcx);
            assert_eq!(lane_ty, fx.tcx.types.i16);
            assert_eq!(ret_lane_ty, fx.tcx.types.i16);
            assert_eq!(lane_count, ret_lane_count);

            let ret_lane_layout = fx.layout_of(fx.tcx.types.i16);
            for out_lane_idx in 0..lane_count {
                let a_lane = a.value_lane(fx, out_lane_idx).load_scalar(fx);
                let a_lane = fx.bcx.ins().sextend(types::I32, a_lane);
                let b_lane = b.value_lane(fx, out_lane_idx).load_scalar(fx);
                let b_lane = fx.bcx.ins().sextend(types::I32, b_lane);

                let mul: Value = fx.bcx.ins().imul(a_lane, b_lane);
                let shifted = fx.bcx.ins().ushr_imm_u(mul, 14);
                let incremented = fx.bcx.ins().iadd_imm_u(shifted, 1);
                let shifted_again = fx.bcx.ins().ushr_imm_u(incremented, 1);

                let res_lane = fx.bcx.ins().ireduce(types::I16, shifted_again);
                let res_lane = CValue::by_val(res_lane, ret_lane_layout);

                ret.place_lane(fx, out_lane_idx).write_cvalue(fx, res_lane);
            }
        }

        "llvm.x86.sse2.packuswb.128" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_packus_epi16&ig_expand=4903
            intrinsic_args!(fx, args => (a, b); intrinsic);

            pack_instruction(fx, a, b, ret, PackSize::U8, PackWidth::Sse);
        }

        "llvm.x86.sse2.packsswb.128" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_packs_epi16&ig_expand=4848
            intrinsic_args!(fx, args => (a, b); intrinsic);

            pack_instruction(fx, a, b, ret, PackSize::S8, PackWidth::Sse);
        }

        "llvm.x86.avx2.packuswb" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm256_packus_epi16&ig_expand=4906
            intrinsic_args!(fx, args => (a, b); intrinsic);

            pack_instruction(fx, a, b, ret, PackSize::U8, PackWidth::Avx);
        }

        "llvm.x86.avx2.packsswb" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm256_packs_epi16&ig_expand=4851
            intrinsic_args!(fx, args => (a, b); intrinsic);

            pack_instruction(fx, a, b, ret, PackSize::S8, PackWidth::Avx);
        }

        "llvm.x86.sse41.packusdw" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_packus_epi32&ig_expand=4912
            intrinsic_args!(fx, args => (a, b); intrinsic);

            pack_instruction(fx, a, b, ret, PackSize::U16, PackWidth::Sse);
        }

        "llvm.x86.sse2.packssdw.128" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_packs_epi32&ig_expand=4889
            intrinsic_args!(fx, args => (a, b); intrinsic);

            pack_instruction(fx, a, b, ret, PackSize::S16, PackWidth::Sse);
        }

        "llvm.x86.avx2.packusdw" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm256_packus_epi32&ig_expand=4883
            intrinsic_args!(fx, args => (a, b); intrinsic);

            pack_instruction(fx, a, b, ret, PackSize::U16, PackWidth::Avx);
        }

        "llvm.x86.avx2.packssdw" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm256_packs_epi32&ig_expand=4892
            intrinsic_args!(fx, args => (a, b); intrinsic);

            pack_instruction(fx, a, b, ret, PackSize::S16, PackWidth::Avx);
        }

        "llvm.x86.sse42.crc32.32.8"
        | "llvm.x86.sse42.crc32.32.16"
        | "llvm.x86.sse42.crc32.32.32"
        | "llvm.x86.sse42.crc32.64.64" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#ig_expand=1419&text=_mm_crc32_u32
            intrinsic_args!(fx, args => (crc, v); intrinsic);

            let crc = crc.load_scalar(fx);
            let v = v.load_scalar(fx);

            let asm = match intrinsic {
                "llvm.x86.sse42.crc32.32.8" => "crc32 eax, dl",
                "llvm.x86.sse42.crc32.32.16" => "crc32 eax, dx",
                "llvm.x86.sse42.crc32.32.32" => "crc32 eax, edx",
                "llvm.x86.sse42.crc32.64.64" => "crc32 rax, rdx",
                _ => unreachable!(),
            };

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String(asm.into())],
                &[
                    CInlineAsmOperand::InOut {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::ax)),
                        _late: true,
                        in_value: crc,
                        out_place: Some(ret),
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::dx)),
                        value: v,
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.sse42.pcmpestri128" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_cmpestri&ig_expand=939
            intrinsic_args!(fx, args => (a, la, b, lb, _imm8); intrinsic);

            let a = a.load_scalar(fx);
            let la = la.load_scalar(fx);
            let b = b.load_scalar(fx);
            let lb = lb.load_scalar(fx);

            let imm8 =
                if let Some(imm8) = crate::constant::mir_operand_get_const_val(fx, &args[4].node) {
                    imm8
                } else {
                    fx.tcx
                        .dcx()
                        .span_fatal(span, "Index argument for `_mm_cmpestri` is not a constant");
                };

            let imm8 = imm8.to_u8();

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String(format!("pcmpestri xmm0, xmm1, {imm8}").into())],
                &[
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                        value: a,
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm1)),
                        value: b,
                    },
                    // Implicit argument to the pcmpestri intrinsic
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::ax)),
                        value: la,
                    },
                    // Implicit argument to the pcmpestri intrinsic
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::dx)),
                        value: lb,
                    },
                    // Implicit result of the pcmpestri intrinsic
                    CInlineAsmOperand::Out {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::cx)),
                        late: true,
                        place: Some(ret),
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.sse42.pcmpestrm128" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_cmpestrm&ig_expand=940
            intrinsic_args!(fx, args => (a, la, b, lb, _imm8); intrinsic);

            let a = a.load_scalar(fx);
            let la = la.load_scalar(fx);
            let b = b.load_scalar(fx);
            let lb = lb.load_scalar(fx);

            let imm8 =
                if let Some(imm8) = crate::constant::mir_operand_get_const_val(fx, &args[4].node) {
                    imm8
                } else {
                    fx.tcx
                        .dcx()
                        .span_fatal(span, "Index argument for `_mm_cmpestrm` is not a constant");
                };

            let imm8 = imm8.to_u8();

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String(format!("pcmpestrm xmm0, xmm1, {imm8}").into())],
                &[
                    CInlineAsmOperand::InOut {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                        _late: true,
                        in_value: a,
                        out_place: Some(ret),
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm1)),
                        value: b,
                    },
                    // Implicit argument to the pcmpestri intrinsic
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::ax)),
                        value: la,
                    },
                    // Implicit argument to the pcmpestri intrinsic
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::dx)),
                        value: lb,
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        // B18: variantes de comparação de strings/texto SSE4.2. O LLVM
        // baixa cada uma para a instrução correspondente (pcmpestri/
        // pcmpistri/pcmpistrm) mais um `set<cc>` sobre os EFLAGS que ela
        // produz, estendido por zero para i32 (ver X86ISelLowering.cpp,
        // casos `x86_sse42_pcmpistr*`/`x86_sse42_pcmpestr*`):
        //   z -> COND_E (ZF=1), c -> COND_B (CF=1), s -> COND_S (SF=1),
        //   o -> COND_O (OF=1), a -> COND_A (CF=0 && ZF=0).
        // A família sem sinal (pcmpistr*) não consome EAX/EDX (a instrução
        // não lê operandos de comprimento); a família com sinal (pcmpestri)
        // consome EAX=la e EDX=lb, como no arm base acima. O `set<cc>` e o
        // `movzx` rodam no mesmo bloco de asm, logo os flags são lidos antes
        // de qualquer outra coisa tocá-los.
        "llvm.x86.sse42.pcmpistri128"
        | "llvm.x86.sse42.pcmpistriz128"
        | "llvm.x86.sse42.pcmpistris128"
        | "llvm.x86.sse42.pcmpistrio128"
        | "llvm.x86.sse42.pcmpistric128"
        | "llvm.x86.sse42.pcmpistria128"
        | "llvm.x86.sse42.pcmpistrm128"
        | "llvm.x86.sse42.pcmpestriz128"
        | "llvm.x86.sse42.pcmpestric128"
        | "llvm.x86.sse42.pcmpestris128"
        | "llvm.x86.sse42.pcmpestrio128"
        | "llvm.x86.sse42.pcmpestria128" => {
            // Sufixo -> condition code usada pelo setcc do LLVM.
            let setcc = match intrinsic {
                "llvm.x86.sse42.pcmpistriz128" | "llvm.x86.sse42.pcmpestriz128" => "sete",
                "llvm.x86.sse42.pcmpistric128" | "llvm.x86.sse42.pcmpestric128" => "setb",
                "llvm.x86.sse42.pcmpistris128" | "llvm.x86.sse42.pcmpestris128" => "sets",
                "llvm.x86.sse42.pcmpistrio128" | "llvm.x86.sse42.pcmpestrio128" => "seto",
                "llvm.x86.sse42.pcmpistria128" | "llvm.x86.sse42.pcmpestria128" => "seta",
                _ => "",
            };

            let unsigned = intrinsic.starts_with("llvm.x86.sse42.pcmpistr");
            let mask_result = intrinsic == "llvm.x86.sse42.pcmpistrm128";
            let instr = if mask_result {
                "pcmpistrm"
            } else if unsigned {
                "pcmpistri"
            } else {
                "pcmpestri"
            };

            if unsigned {
                intrinsic_args!(fx, args => (a, b, _imm8); intrinsic);

                let a = a.load_scalar(fx);
                let b = b.load_scalar(fx);

                let imm8 = if let Some(imm8) =
                    crate::constant::mir_operand_get_const_val(fx, &args[2].node)
                {
                    imm8
                } else {
                    fx.tcx.dcx().span_fatal(
                        span,
                        "Index argument for `_mm_cmpistr*` is not a constant",
                    );
                };

                let imm8 = imm8.to_u8();

                if mask_result {
                    // A forma de máscara retorna a máscara em XMM0.
                    codegen_inline_asm_inner(
                        fx,
                        &[InlineAsmTemplatePiece::String(
                            format!("{instr} xmm0, xmm1, {imm8}").into(),
                        )],
                        &[
                            CInlineAsmOperand::InOut {
                                reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                    X86InlineAsmReg::xmm0,
                                )),
                                _late: true,
                                in_value: a,
                                out_place: Some(ret),
                            },
                            CInlineAsmOperand::In {
                                reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                    X86InlineAsmReg::xmm1,
                                )),
                                value: b,
                            },
                        ],
                        InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
                    );
                } else {
                    // A forma de índice retorna ECX; as variantes de flags
                    // retornam o setcc estendido por zero dos EFLAGS
                    // produzidos pela instrução.
                    let template = if setcc.is_empty() {
                        format!("{instr} xmm0, xmm1, {imm8}")
                    } else {
                        format!("{instr} xmm0, xmm1, {imm8}; {setcc} cl; movzx ecx, cl")
                    };

                    codegen_inline_asm_inner(
                        fx,
                        &[InlineAsmTemplatePiece::String(template.into())],
                        &[
                            CInlineAsmOperand::In {
                                reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                    X86InlineAsmReg::xmm0,
                                )),
                                value: a,
                            },
                            CInlineAsmOperand::In {
                                reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                    X86InlineAsmReg::xmm1,
                                )),
                                value: b,
                            },
                            // Resultado implícito da instrução pcmpistri
                            CInlineAsmOperand::Out {
                                reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                    X86InlineAsmReg::cx,
                                )),
                                late: true,
                                place: Some(ret),
                            },
                        ],
                        InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
                    );
                }
            } else {
                // Família com sinal: comprimentos em EAX/EDX, como no arm
                // base acima (pcmpestri consome EAX=la e EDX=lb).
                intrinsic_args!(fx, args => (a, la, b, lb, _imm8); intrinsic);

                let a = a.load_scalar(fx);
                let la = la.load_scalar(fx);
                let b = b.load_scalar(fx);
                let lb = lb.load_scalar(fx);

                let imm8 = if let Some(imm8) =
                    crate::constant::mir_operand_get_const_val(fx, &args[4].node)
                {
                    imm8
                } else {
                    fx.tcx.dcx().span_fatal(
                        span,
                        "Index argument for `_mm_cmpestr*` is not a constant",
                    );
                };

                let imm8 = imm8.to_u8();

                let template = if setcc.is_empty() {
                    format!("{instr} xmm0, xmm1, {imm8}")
                } else {
                    format!("{instr} xmm0, xmm1, {imm8}; {setcc} cl; movzx ecx, cl")
                };

                codegen_inline_asm_inner(
                    fx,
                    &[InlineAsmTemplatePiece::String(template.into())],
                    &[
                        CInlineAsmOperand::In {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::xmm0,
                            )),
                            value: a,
                        },
                        CInlineAsmOperand::In {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::xmm1,
                            )),
                            value: b,
                        },
                        // Argumento implícito da instrução pcmpestri
                        CInlineAsmOperand::In {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::ax,
                            )),
                            value: la,
                        },
                        // Argumento implícito da instrução pcmpestri
                        CInlineAsmOperand::In {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::dx,
                            )),
                            value: lb,
                        },
                        // Resultado implícito da instrução pcmpestri
                        CInlineAsmOperand::Out {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::cx,
                            )),
                            late: true,
                            place: Some(ret),
                        },
                    ],
                    InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
                );
            }
        }

        "llvm.x86.pclmulqdq" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_clmulepi64_si128&ig_expand=772
            intrinsic_args!(fx, args => (a, b, _imm8); intrinsic);

            let a = a.load_scalar(fx);
            let b = b.load_scalar(fx);

            let imm8 =
                if let Some(imm8) = crate::constant::mir_operand_get_const_val(fx, &args[2].node) {
                    imm8
                } else {
                    fx.tcx.dcx().span_fatal(
                        span,
                        "Index argument for `_mm_clmulepi64_si128` is not a constant",
                    );
                };

            let imm8 = imm8.to_u8();

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String(format!("pclmulqdq xmm0, xmm1, {imm8}").into())],
                &[
                    CInlineAsmOperand::InOut {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                        _late: true,
                        in_value: a,
                        out_place: Some(ret),
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm1)),
                        value: b,
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.sse41.dpps" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_dp_ps
            intrinsic_args!(fx, args => (a, b, _imm8); intrinsic);

            let a = a.load_scalar(fx);
            let b = b.load_scalar(fx);

            let imm8 =
                if let Some(imm8) = crate::constant::mir_operand_get_const_val(fx, &args[2].node) {
                    imm8
                } else {
                    fx.tcx
                        .dcx()
                        .span_fatal(span, "Index argument for `_mm_dp_ps` is not a constant");
                };

            let imm8 = imm8.to_u8();

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String(format!("dpps xmm0, xmm1, {imm8}").into())],
                &[
                    CInlineAsmOperand::InOut {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                        _late: true,
                        in_value: a,
                        out_place: Some(ret),
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm1)),
                        value: b,
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.sse41.dppd" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_dp_pd
            intrinsic_args!(fx, args => (a, b, _imm8); intrinsic);

            let a = a.load_scalar(fx);
            let b = b.load_scalar(fx);

            let imm8 =
                if let Some(imm8) = crate::constant::mir_operand_get_const_val(fx, &args[2].node) {
                    imm8
                } else {
                    fx.tcx
                        .dcx()
                        .span_fatal(span, "Index argument for `_mm_dp_pd` is not a constant");
                };

            let imm8 = imm8.to_u8();

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String(format!("dppd xmm0, xmm1, {imm8}").into())],
                &[
                    CInlineAsmOperand::InOut {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                        _late: true,
                        in_value: a,
                        out_place: Some(ret),
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm1)),
                        value: b,
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.sse41.insertps" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_insert_ps
            intrinsic_args!(fx, args => (a, b, _imm8); intrinsic);

            let a = a.load_scalar(fx);
            let b = b.load_scalar(fx);

            let imm8 =
                if let Some(imm8) = crate::constant::mir_operand_get_const_val(fx, &args[2].node) {
                    imm8
                } else {
                    fx.tcx
                        .dcx()
                        .span_fatal(span, "Index argument for `_mm_insert_ps` is not a constant");
                };

            let imm8 = imm8.to_u8();

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String(format!("insertps xmm0, xmm1, {imm8}").into())],
                &[
                    CInlineAsmOperand::InOut {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                        _late: true,
                        in_value: a,
                        out_place: Some(ret),
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm1)),
                        value: b,
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.sse41.mpsadbw" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_mpsadbw_epu8
            intrinsic_args!(fx, args => (a, b, _imm8); intrinsic);

            let a = a.load_scalar(fx);
            let b = b.load_scalar(fx);

            let imm8 =
                if let Some(imm8) = crate::constant::mir_operand_get_const_val(fx, &args[2].node) {
                    imm8
                } else {
                    fx.tcx.dcx().span_fatal(
                        span,
                        "Index argument for `_mm_mpsadbw_epu8` is not a constant",
                    );
                };

            let imm8 = imm8.to_u8();

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String(format!("mpsadbw xmm0, xmm1, {imm8}").into())],
                &[
                    CInlineAsmOperand::InOut {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                        _late: true,
                        in_value: a,
                        out_place: Some(ret),
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm1)),
                        value: b,
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.sse41.phminposuw" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_minpos_epu16
            intrinsic_args!(fx, args => (a); intrinsic);

            let a = a.load_scalar(fx);

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String("phminposuw xmm0, xmm0".into())],
                &[CInlineAsmOperand::InOut {
                    reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                    _late: true,
                    in_value: a,
                    out_place: Some(ret),
                }],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.bmi.bzhi.32"
        | "llvm.x86.bmi.bextr.32"
        | "llvm.x86.bmi.pdep.32"
        | "llvm.x86.bmi.pext.32" => {
            // BMI bit-manipulation on general-purpose registers (32-bit).
            // All four share the shape OP dest, src, control: the value is
            // both destination and source (InOut), the control/index/mask is
            // the second GPR operand. Verified bit-exact against LLVM.
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/
            intrinsic_args!(fx, args => (a, b); intrinsic);

            let a = a.load_scalar(fx);
            let b = b.load_scalar(fx);

            let mnemonic = match intrinsic {
                "llvm.x86.bmi.bzhi.32" => "bzhi",
                "llvm.x86.bmi.bextr.32" => "bextr",
                "llvm.x86.bmi.pdep.32" => "pdep",
                "llvm.x86.bmi.pext.32" => "pext",
                _ => unreachable!(),
            };

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String(
                    format!("{mnemonic} eax, eax, ecx").into(),
                )],
                &[
                    CInlineAsmOperand::InOut {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::ax)),
                        _late: true,
                        in_value: a,
                        out_place: Some(ret),
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::cx)),
                        value: b,
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.sse4a.extrq" | "llvm.x86.sse4a.insertq" => {
            // AMD SSE4a extract/insert quadword. Two-operand instruction
            // (extrq/insertq xmm0, xmm1); the value and the control/index
            // operand map to InOut xmm0 (first arg) and In xmm1 (second
            // arg). The upper quadword of the result is architecturally
            // undefined, so verification compares the low quadword only.
            // https://docs.amd.com/v/u/en-US/24594_3.37
            let mnemonic = match intrinsic {
                "llvm.x86.sse4a.extrq" => "extrq",
                _ => "insertq",
            };
            intrinsic_args!(fx, args => (a, b); intrinsic);

            let a = a.load_scalar(fx);
            let b = b.load_scalar(fx);

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String(
                    format!("{mnemonic} xmm0, xmm1").into(),
                )],
                &[
                    CInlineAsmOperand::InOut {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                        _late: true,
                        in_value: a,
                        out_place: Some(ret),
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm1)),
                        value: b,
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.aesni.aesenc.256"
        | "llvm.x86.aesni.aesdec.256"
        | "llvm.x86.aesni.aesenclast.256"
        | "llvm.x86.aesni.aesdeclast.256" => {
            // VAESENC/VAESEDEC/VAESENCLAST/VAESDECLAST (256 bits): processam
            // dois lanes de 128 bits independentes. Divide cada operando de
            // 256 bits (estado e round key) em duas metades de 128, aplica a
            // instrução AES de 128 bits a cada par e escreve direto em ret.
            // Bit-exato porque os lanes são independentes (mesma estratégia
            // do split 256-bit do round, D-010).
            let mnemonic = match intrinsic {
                "llvm.x86.aesni.aesenc.256" => "aesenc",
                "llvm.x86.aesni.aesdec.256" => "aesdec",
                "llvm.x86.aesni.aesenclast.256" => "aesenclast",
                _ => "aesdeclast",
            };
            intrinsic_args!(fx, args => (_a, _round_key); intrinsic);

            fn emit_aes_128<'tcx>(
                fx: &mut FunctionCx<'_, '_, 'tcx>,
                a: Value,
                key: Value,
                mnemonic: &str,
                out: CPlace<'tcx>,
            ) {
                codegen_inline_asm_inner(
                    fx,
                    &[InlineAsmTemplatePiece::String(
                        format!("{mnemonic} xmm0, xmm1").into(),
                    )],
                    &[
                        CInlineAsmOperand::InOut {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::xmm0,
                            )),
                            _late: true,
                            in_value: a,
                            out_place: Some(out),
                        },
                        CInlineAsmOperand::In {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::xmm1,
                            )),
                            value: key,
                        },
                    ],
                    InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
                );
            }

            let (lane_count, lane_ty) = ret.layout().ty.simd_size_and_type(fx.tcx);
            let half_lanes = lane_count / 2;
            let half_clif_ty = fx
                .clif_type(lane_ty)
                .unwrap()
                .by(u32::try_from(half_lanes).unwrap())
                .unwrap();
            let half_layout = fx.layout_of(fx.tcx.types.i128);

            // Carrega as metades de 128 bits direto da memoria de cada
            // operando (evita materializar o vetor de 256 bits; D-010).
            let a_cvalue = codegen_operand(fx, &args[0].node);
            let (a_ptr, _) = a_cvalue
                .try_to_ptr()
                .expect("aesni 256-bit: o estado deve estar em memoria");
            let key_cvalue = codegen_operand(fx, &args[1].node);
            let (key_ptr, _) = key_cvalue
                .try_to_ptr()
                .expect("aesni 256-bit: a round key deve estar em memoria");

            let a_lo =
                a_ptr.offset_i64(fx, 0).load(fx, half_clif_ty, MemFlagsData::trusted());
            let a_hi =
                a_ptr.offset_i64(fx, 16).load(fx, half_clif_ty, MemFlagsData::trusted());
            let key_lo =
                key_ptr.offset_i64(fx, 0).load(fx, half_clif_ty, MemFlagsData::trusted());
            let key_hi =
                key_ptr.offset_i64(fx, 16).load(fx, half_clif_ty, MemFlagsData::trusted());

            let ret_ptr = ret.to_ptr();
            let hi_ptr = ret_ptr.offset_i64(fx, 16);

            emit_aes_128(
                fx,
                a_lo,
                key_lo,
                mnemonic,
                CPlace::for_ptr(ret_ptr, half_layout),
            );
            emit_aes_128(
                fx,
                a_hi,
                key_hi,
                mnemonic,
                CPlace::for_ptr(hi_ptr, half_layout),
            );
        }

        "llvm.x86.pclmulqdq.256" => {
            // VPCLMULQDQ (256 bits): processa dois lanes de 128 bits
            // independentes. Divide cada operando de 256 bits (a e round
            // key) em duas metades de 128, aplica o pclmulqdq de 128 bits
            // (com o imm8 compartilhado) a cada par e escreve direto em ret.
            // Bit-exato porque os lanes são independentes (split D-010, dois
            // operandos, mesma estratégia do aesni.256).
            intrinsic_args!(fx, args => (_a, _round_key, _imm8); intrinsic);

            let imm8 =
                if let Some(imm8) = crate::constant::mir_operand_get_const_val(fx, &args[2].node) {
                    imm8
                } else {
                    fx.tcx.dcx().span_fatal(
                        span,
                        "Index argument for `_mm256_clmulepi64_epi128` is not a constant",
                    );
                };
            let imm8 = imm8.to_u8();

            fn emit_pclmulqdq_128<'tcx>(
                fx: &mut FunctionCx<'_, '_, 'tcx>,
                a: Value,
                key: Value,
                imm8: u8,
                out: CPlace<'tcx>,
            ) {
                codegen_inline_asm_inner(
                    fx,
                    &[InlineAsmTemplatePiece::String(
                        format!("pclmulqdq xmm0, xmm1, {imm8}").into(),
                    )],
                    &[
                        CInlineAsmOperand::InOut {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::xmm0,
                            )),
                            _late: true,
                            in_value: a,
                            out_place: Some(out),
                        },
                        CInlineAsmOperand::In {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::xmm1,
                            )),
                            value: key,
                        },
                    ],
                    InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
                );
            }

            let (lane_count, lane_ty) = ret.layout().ty.simd_size_and_type(fx.tcx);
            let half_lanes = lane_count / 2;
            let half_clif_ty = fx
                .clif_type(lane_ty)
                .unwrap()
                .by(u32::try_from(half_lanes).unwrap())
                .unwrap();
            let half_layout = fx.layout_of(fx.tcx.types.i128);

            let a_cvalue = codegen_operand(fx, &args[0].node);
            let (a_ptr, _) = a_cvalue
                .try_to_ptr()
                .expect("pclmulqdq 256-bit: o operando a deve estar em memoria");
            let key_cvalue = codegen_operand(fx, &args[1].node);
            let (key_ptr, _) = key_cvalue
                .try_to_ptr()
                .expect("pclmulqdq 256-bit: a round key deve estar em memoria");

            let a_lo =
                a_ptr.offset_i64(fx, 0).load(fx, half_clif_ty, MemFlagsData::trusted());
            let a_hi =
                a_ptr.offset_i64(fx, 16).load(fx, half_clif_ty, MemFlagsData::trusted());
            let key_lo =
                key_ptr.offset_i64(fx, 0).load(fx, half_clif_ty, MemFlagsData::trusted());
            let key_hi =
                key_ptr.offset_i64(fx, 16).load(fx, half_clif_ty, MemFlagsData::trusted());

            let ret_ptr = ret.to_ptr();
            let hi_ptr = ret_ptr.offset_i64(fx, 16);

            emit_pclmulqdq_128(
                fx,
                a_lo,
                key_lo,
                imm8,
                CPlace::for_ptr(ret_ptr, half_layout),
            );
            emit_pclmulqdq_128(
                fx,
                a_hi,
                key_hi,
                imm8,
                CPlace::for_ptr(hi_ptr, half_layout),
            );
        }

        // GFNI (lote B18): multiplicação e transformação afim em GF(2^8).
        // Hardware: VGF2P8MULB/VGF2P8AFFINEQB/VGF2P8AFFINEINVQB (VEX).
        // As formas .256 são independentes por lane de 128 bits, logo são
        // divididas em duas metades de 128 (D-010, mesma estratégia do
        // pclmulqdq.256); o imm8 das formas afim (ordem de bits) é
        // compartilhado entre as metades. Operandos: dst/src1 = x
        // (coeficientes, InOut), src2 = a (dados); no mul, dst/src1 = a e
        // src2 = b. A forma .512 segue bloqueada (B-004: vetores >128
        // bits não são aceitos em operandos de inline asm).
        "llvm.x86.vgf2p8mulb.128"
        | "llvm.x86.vgf2p8mulb.256"
        | "llvm.x86.vgf2p8affineqb.128"
        | "llvm.x86.vgf2p8affineqb.256"
        | "llvm.x86.vgf2p8affineinvqb.128"
        | "llvm.x86.vgf2p8affineinvqb.256" => {
            let is_256 = intrinsic.ends_with(".256");
            let (mnemonic, has_imm) = match intrinsic {
                "llvm.x86.vgf2p8mulb.128" | "llvm.x86.vgf2p8mulb.256" => ("vgf2p8mulb", false),
                "llvm.x86.vgf2p8affineqb.128" | "llvm.x86.vgf2p8affineqb.256" => {
                    ("vgf2p8affineqb", true)
                }
                _ => ("vgf2p8affineinvqb", true),
            };

            fn emit_gfni_128<'tcx>(
                fx: &mut FunctionCx<'_, '_, 'tcx>,
                dst_src1: Value,
                src2: Value,
                mnemonic: &str,
                imm8: Option<u8>,
                out: CPlace<'tcx>,
            ) {
                let template = match imm8 {
                    Some(imm8) => format!("{mnemonic} xmm0, xmm0, xmm1, {imm8}"),
                    None => format!("{mnemonic} xmm0, xmm0, xmm1"),
                };
                codegen_inline_asm_inner(
                    fx,
                    &[InlineAsmTemplatePiece::String(template.into())],
                    &[
                        CInlineAsmOperand::InOut {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::xmm0,
                            )),
                            _late: true,
                            in_value: dst_src1,
                            out_place: Some(out),
                        },
                        CInlineAsmOperand::In {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::xmm1,
                            )),
                            value: src2,
                        },
                    ],
                    InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
                );
            }

            if has_imm {
                // affine/affineinv: (x, a, imm8) nas duas larguras.
                intrinsic_args!(fx, args => (x, a, _imm8); intrinsic);

                let imm8 = if let Some(imm8) =
                    crate::constant::mir_operand_get_const_val(fx, &args[2].node)
                {
                    imm8
                } else {
                    fx.tcx.dcx().span_fatal(
                        span,
                        "Index argument for `_mm_gf2p8affine*_epi64_epi8` is not a constant",
                    );
                };
                let imm8 = imm8.to_u8();

                if is_256 {
                    let (lane_count, lane_ty) = ret.layout().ty.simd_size_and_type(fx.tcx);
                    let half_lanes = lane_count / 2;
                    let half_clif_ty = fx
                        .clif_type(lane_ty)
                        .unwrap()
                        .by(u32::try_from(half_lanes).unwrap())
                        .unwrap();
                    let half_layout = fx.layout_of(fx.tcx.types.i128);

                    let (x_ptr, _) = x
                        .try_to_ptr()
                        .expect("gfni 256-bit: x deve estar em memoria");
                    let (a_ptr, _) = a
                        .try_to_ptr()
                        .expect("gfni 256-bit: a deve estar em memoria");

                    let x_lo =
                        x_ptr.offset_i64(fx, 0).load(fx, half_clif_ty, MemFlagsData::trusted());
                    let x_hi =
                        x_ptr.offset_i64(fx, 16).load(fx, half_clif_ty, MemFlagsData::trusted());
                    let a_lo =
                        a_ptr.offset_i64(fx, 0).load(fx, half_clif_ty, MemFlagsData::trusted());
                    let a_hi =
                        a_ptr.offset_i64(fx, 16).load(fx, half_clif_ty, MemFlagsData::trusted());

                    let ret_ptr = ret.to_ptr();
                    let hi_ptr = ret_ptr.offset_i64(fx, 16);

                    emit_gfni_128(
                        fx,
                        x_lo,
                        a_lo,
                        mnemonic,
                        Some(imm8),
                        CPlace::for_ptr(ret_ptr, half_layout),
                    );
                    emit_gfni_128(
                        fx,
                        x_hi,
                        a_hi,
                        mnemonic,
                        Some(imm8),
                        CPlace::for_ptr(hi_ptr, half_layout),
                    );
                } else {
                    let x = x.load_scalar(fx);
                    let a = a.load_scalar(fx);
                    emit_gfni_128(fx, x, a, mnemonic, Some(imm8), ret);
                }
            } else {
                // mul: (a, b) nas duas larguras.
                intrinsic_args!(fx, args => (a, b); intrinsic);

                if is_256 {
                    let (lane_count, lane_ty) = ret.layout().ty.simd_size_and_type(fx.tcx);
                    let half_lanes = lane_count / 2;
                    let half_clif_ty = fx
                        .clif_type(lane_ty)
                        .unwrap()
                        .by(u32::try_from(half_lanes).unwrap())
                        .unwrap();
                    let half_layout = fx.layout_of(fx.tcx.types.i128);

                    let (a_ptr, _) = a
                        .try_to_ptr()
                        .expect("gfni 256-bit: a deve estar em memoria");
                    let (b_ptr, _) = b
                        .try_to_ptr()
                        .expect("gfni 256-bit: b deve estar em memoria");

                    let a_lo =
                        a_ptr.offset_i64(fx, 0).load(fx, half_clif_ty, MemFlagsData::trusted());
                    let a_hi =
                        a_ptr.offset_i64(fx, 16).load(fx, half_clif_ty, MemFlagsData::trusted());
                    let b_lo =
                        b_ptr.offset_i64(fx, 0).load(fx, half_clif_ty, MemFlagsData::trusted());
                    let b_hi =
                        b_ptr.offset_i64(fx, 16).load(fx, half_clif_ty, MemFlagsData::trusted());

                    let ret_ptr = ret.to_ptr();
                    let hi_ptr = ret_ptr.offset_i64(fx, 16);

                    emit_gfni_128(
                        fx,
                        a_lo,
                        b_lo,
                        mnemonic,
                        None,
                        CPlace::for_ptr(ret_ptr, half_layout),
                    );
                    emit_gfni_128(
                        fx,
                        a_hi,
                        b_hi,
                        mnemonic,
                        None,
                        CPlace::for_ptr(hi_ptr, half_layout),
                    );
                } else {
                    let a = a.load_scalar(fx);
                    let b = b.load_scalar(fx);
                    emit_gfni_128(fx, a, b, mnemonic, None, ret);
                }
            }
        }

        // Intel AVX-VNNI (lote B18): multiply-add de produtos de punto
        // (VPDPBUSD/VPDPBUSDS/VPDPWSSD/VPDPWSSDS), codificação VEX. Os
        // nomes dos intrinsics usam o prefixo `avx512.` (stdarch/LLVM),
        // mas as formas .128/.256 são a extensão AVX-VNNI (hardware
        // `avx_vnni`); a forma .512 segue bloqueada (B-004). As formas
        // 256-bit são independentes por lane de 128 bits, logo são
        // divididas em duas metades de 128 (D-010). Operandos: dst/src1 =
        // src (acumulador, InOut), src2 = a, src3 = b.
        // Nota: os 24 nomes `llvm.x86.avx2.vpdp*` são da extensão AMD
        // AVX-VNNI-INT8 (`avxvnniint8`), não exposta pelo hardware desta
        // máquina (BLOCKERS.md B-005).
        "llvm.x86.avx512.vpdpbusd.128"
        | "llvm.x86.avx512.vpdpbusd.256"
        | "llvm.x86.avx512.vpdpbusds.128"
        | "llvm.x86.avx512.vpdpbusds.256"
        | "llvm.x86.avx512.vpdpwssd.128"
        | "llvm.x86.avx512.vpdpwssd.256"
        | "llvm.x86.avx512.vpdpwssds.128"
        | "llvm.x86.avx512.vpdpwssds.256" => {
            let is_256 = intrinsic.ends_with(".256");
            let mnemonic = match intrinsic {
                "llvm.x86.avx512.vpdpbusd.128" | "llvm.x86.avx512.vpdpbusd.256" => "vpdpbusd",
                "llvm.x86.avx512.vpdpbusds.128" | "llvm.x86.avx512.vpdpbusds.256" => "vpdpbusds",
                "llvm.x86.avx512.vpdpwssd.128" | "llvm.x86.avx512.vpdpwssd.256" => "vpdpwssd",
                _ => "vpdpwssds",
            };

            fn emit_vnni_128<'tcx>(
                fx: &mut FunctionCx<'_, '_, 'tcx>,
                src: Value,
                a: Value,
                b: Value,
                mnemonic: &str,
                out: CPlace<'tcx>,
            ) {
                codegen_inline_asm_inner(
                    fx,
                    &[InlineAsmTemplatePiece::String(
                        format!("{mnemonic} xmm0, xmm1, xmm2").into(),
                    )],
                    &[
                        CInlineAsmOperand::InOut {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::xmm0,
                            )),
                            _late: true,
                            in_value: src,
                            out_place: Some(out),
                        },
                        CInlineAsmOperand::In {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::xmm1,
                            )),
                            value: a,
                        },
                        CInlineAsmOperand::In {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::xmm2,
                            )),
                            value: b,
                        },
                    ],
                    InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
                );
            }

            intrinsic_args!(fx, args => (src, a, b); intrinsic);

            if is_256 {
                let (lane_count, lane_ty) = ret.layout().ty.simd_size_and_type(fx.tcx);
                let half_lanes = lane_count / 2;
                let half_clif_ty = fx
                    .clif_type(lane_ty)
                    .unwrap()
                    .by(u32::try_from(half_lanes).unwrap())
                    .unwrap();
                let half_layout = fx.layout_of(fx.tcx.types.i128);

                let (src_ptr, _) = src
                    .try_to_ptr()
                    .expect("vnni 256-bit: src deve estar em memoria");
                let (a_ptr, _) = a
                    .try_to_ptr()
                    .expect("vnni 256-bit: a deve estar em memoria");
                let (b_ptr, _) = b
                    .try_to_ptr()
                    .expect("vnni 256-bit: b deve estar em memoria");

                let src_lo =
                    src_ptr.offset_i64(fx, 0).load(fx, half_clif_ty, MemFlagsData::trusted());
                let src_hi =
                    src_ptr.offset_i64(fx, 16).load(fx, half_clif_ty, MemFlagsData::trusted());
                let a_lo =
                    a_ptr.offset_i64(fx, 0).load(fx, half_clif_ty, MemFlagsData::trusted());
                let a_hi =
                    a_ptr.offset_i64(fx, 16).load(fx, half_clif_ty, MemFlagsData::trusted());
                let b_lo =
                    b_ptr.offset_i64(fx, 0).load(fx, half_clif_ty, MemFlagsData::trusted());
                let b_hi =
                    b_ptr.offset_i64(fx, 16).load(fx, half_clif_ty, MemFlagsData::trusted());

                let ret_ptr = ret.to_ptr();
                let hi_ptr = ret_ptr.offset_i64(fx, 16);

                emit_vnni_128(
                    fx,
                    src_lo,
                    a_lo,
                    b_lo,
                    mnemonic,
                    CPlace::for_ptr(ret_ptr, half_layout),
                );
                emit_vnni_128(
                    fx,
                    src_hi,
                    a_hi,
                    b_hi,
                    mnemonic,
                    CPlace::for_ptr(hi_ptr, half_layout),
                );
            } else {
                let src = src.load_scalar(fx);
                let a = a.load_scalar(fx);
                let b = b.load_scalar(fx);
                emit_vnni_128(fx, src, a, b, mnemonic, ret);
            }
        }

        // Semântica de flags PTEST/VTEST (Project Ferrum, lote avx). O
        // LLVM baixa cada intrinsic para a instrução ptest/vtestps/vtestpd
        // mais um set<cc> (X86ISelLowering.cpp, casos
        // `x86_avx_vtest*`/`x86_sse41_ptest*`: COND_E/COND_B/COND_A para
        // z/c/nzc). As regras dos flags diferem por família (docs stdarch
        // de _mm256_testnzc_si256/_mm256_testz_pd etc.): a família inteira
        // (PTEST) testa todos os bits — ZF = ((a & b) == 0),
        // CF = ((~a & b) == 0); a família float (VTEST) testa o bit de
        // sinal de cada elemento — ZF = 1 se o bit de sinal de cada
        // elemento de (a & b) é zero, CF semelhantemente para (~a & b).
        // z devolve ZF, c devolve CF, nzc devolve ZF=0 && CF=0. Emulado
        // com operações escalares do Cranelift (padrão do arm
        // `llvm.x86.avx.ptestz.256`), evitando inline asm: o GAS deste
        // ambiente rejeita `vtestps` com imm8 e as formas .256 agregam
        // flags entre lanes (não decomponível em split por metade).
        // Semântica verificada via diferencial LLVM x Cranelift (uma regra
        // única para as duas famílias divergia). Documentação:
        // documentation/avx-lote-semantica.md.
        "llvm.x86.sse41.ptestnzc"
        | "llvm.x86.avx.ptestnzc.256"
        | "llvm.x86.avx.vtestz.pd.256"
        | "llvm.x86.avx.vtestz.ps.256"
        | "llvm.x86.avx.vtestc.pd.256"
        | "llvm.x86.avx.vtestc.ps.256"
        | "llvm.x86.avx.vtestnzc.pd"
        | "llvm.x86.avx.vtestnzc.ps"
        | "llvm.x86.avx.vtestnzc.pd.256"
        | "llvm.x86.avx.vtestnzc.ps.256" => {
            intrinsic_args!(fx, args => (a, b); intrinsic);

            // 0 = Z (vtestz), 1 = C (vtestc), 2 = NZC (ptestnzc/vtestnzc).
            let kind = if intrinsic.contains("vtestz") {
                0
            } else if intrinsic.contains("vtestc") {
                1
            } else {
                2
            };

            let (lane_count, lane_ty) = a.layout().ty.simd_size_and_type(fx.tcx);
            let lane_clif = fx.clif_type(lane_ty).unwrap();
            // Vista inteira das lanes (a semântica é bitwise).
            let int_lane = match lane_clif {
                types::F32 => types::I32,
                types::F64 => types::I64,
                other => other,
            };
            // A família float testa o bit de sinal de cada elemento; a
            // inteira testa todos os bits.
            let is_float = matches!(lane_clif, types::F32 | types::F64);
            let sign_shift: i64 = if int_lane == types::I32 { 31 } else { 63 };

            let mut prod_acc = None; // acumulação de (a & b)
            let mut not_acc = None; // acumulação de (~a & b)
            for i in 0..lane_count {
                let ai = a.value_lane(fx, i).load_scalar(fx);
                let bi = b.value_lane(fx, i).load_scalar(fx);
                let ai = if lane_clif != int_lane {
                    fx.bcx.ins().bitcast(int_lane, MemFlagsData::new(), ai)
                } else {
                    ai
                };
                let bi = if lane_clif != int_lane {
                    fx.bcx.ins().bitcast(int_lane, MemFlagsData::new(), bi)
                } else {
                    bi
                };

                let and_ab = fx.bcx.ins().band(ai, bi);
                let not_a = fx.bcx.ins().bnot(ai);
                let and_nab = fx.bcx.ins().band(not_a, bi);

                let (p, n) = if is_float {
                    // Bit de sinal de cada elemento: o shift aritmético
                    // propaga o sinal a todos os bits; != 0 = "sinal set".
                    let s1 = fx.bcx.ins().sshr_imm_u(and_ab, sign_shift);
                    let p = fx.bcx.ins().icmp_imm_u(IntCC::NotEqual, s1, 0);
                    let s2 = fx.bcx.ins().sshr_imm_u(and_nab, sign_shift);
                    let n = fx.bcx.ins().icmp_imm_u(IntCC::NotEqual, s2, 0);
                    (p, n)
                } else {
                    (and_ab, and_nab)
                };

                prod_acc = Some(match prod_acc {
                    None => p,
                    Some(acc) => fx.bcx.ins().bor(acc, p),
                });
                not_acc = Some(match not_acc {
                    None => n,
                    Some(acc) => fx.bcx.ins().bor(acc, n),
                });
            }

            let prod_acc = prod_acc.unwrap();
            let not_acc = not_acc.unwrap();

            let res = match kind {
                // z devolve ZF = (acumulador de a&b == 0).
                0 => fx
                    .bcx
                    .ins()
                    .icmp_imm_u(IntCC::Equal, prod_acc, 0),
                // c devolve CF = (acumulador de ~a&b == 0).
                1 => fx
                    .bcx
                    .ins()
                    .icmp_imm_u(IntCC::Equal, not_acc, 0),
                // nzc devolve ZF=0 && CF=0.
                _ => {
                    let p = fx
                        .bcx
                        .ins()
                        .icmp_imm_u(IntCC::NotEqual, prod_acc, 0);
                    let nb = fx
                        .bcx
                        .ins()
                        .icmp_imm_u(IntCC::NotEqual, not_acc, 0);
                    fx.bcx.ins().band(p, nb)
                }
            };
            let res = CValue::by_val(
                fx.bcx.ins().uextend(types::I32, res),
                fx.layout_of(fx.tcx.types.i32),
            );
            ret.write_cvalue(fx, res);
        }

        // VPERMILVAR (Project Ferrum, lote avx): permuta variável por
        // lane. O LLVM baixa para vpermilps/vpermilpd (dst, src1=dados,
        // src2=índice); as formas .256 são independentes por lane (split
        // D-010). Operandos: a = dados (dst/src1, InOut), b = vetor de
        // índice. A sobreposição dst == src1 é legal (leitura completa da
        // lane antes da escrita).
        "llvm.x86.avx.vpermilvar.ps"
        | "llvm.x86.avx.vpermilvar.pd"
        | "llvm.x86.avx.vpermilvar.ps.256"
        | "llvm.x86.avx.vpermilvar.pd.256" => {
            let mnemonic = if intrinsic.contains(".ps") {
                "vpermilps"
            } else {
                "vpermilpd"
            };
            let is_256 = intrinsic.ends_with(".256");

            fn emit_permil_128<'tcx>(
                fx: &mut FunctionCx<'_, '_, 'tcx>,
                data: Value,
                index: Value,
                mnemonic: &str,
                out: CPlace<'tcx>,
            ) {
                codegen_inline_asm_inner(
                    fx,
                    &[InlineAsmTemplatePiece::String(
                        format!("{mnemonic} xmm0, xmm0, xmm1").into(),
                    )],
                    &[
                        CInlineAsmOperand::InOut {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::xmm0,
                            )),
                            _late: true,
                            in_value: data,
                            out_place: Some(out),
                        },
                        CInlineAsmOperand::In {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::xmm1,
                            )),
                            value: index,
                        },
                    ],
                    InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
                );
            }

            intrinsic_args!(fx, args => (a, b); intrinsic);

            if is_256 {
                let (lane_count, lane_ty) = ret.layout().ty.simd_size_and_type(fx.tcx);
                let half_lanes = lane_count / 2;
                let half_clif_ty = fx
                    .clif_type(lane_ty)
                    .unwrap()
                    .by(u32::try_from(half_lanes).unwrap())
                    .unwrap();
                let half_layout = fx.layout_of(fx.tcx.types.i128);

                let (a_ptr, _) = a
                    .try_to_ptr()
                    .expect("vpermilvar 256-bit: a deve estar em memoria");
                let (b_ptr, _) = b
                    .try_to_ptr()
                    .expect("vpermilvar 256-bit: b deve estar em memoria");

                let a_lo =
                    a_ptr.offset_i64(fx, 0).load(fx, half_clif_ty, MemFlagsData::trusted());
                let a_hi =
                    a_ptr.offset_i64(fx, 16).load(fx, half_clif_ty, MemFlagsData::trusted());
                let b_lo =
                    b_ptr.offset_i64(fx, 0).load(fx, half_clif_ty, MemFlagsData::trusted());
                let b_hi =
                    b_ptr.offset_i64(fx, 16).load(fx, half_clif_ty, MemFlagsData::trusted());

                let ret_ptr = ret.to_ptr();
                let hi_ptr = ret_ptr.offset_i64(fx, 16);

                emit_permil_128(
                    fx,
                    a_lo,
                    b_lo,
                    mnemonic,
                    CPlace::for_ptr(ret_ptr, half_layout),
                );
                emit_permil_128(
                    fx,
                    a_hi,
                    b_hi,
                    mnemonic,
                    CPlace::for_ptr(hi_ptr, half_layout),
                );
            } else {
                let a = a.load_scalar(fx);
                let b = b.load_scalar(fx);
                emit_permil_128(fx, a, b, mnemonic, ret);
            }
        }

        // VDPPS 256-bit (Project Ferrum, lote avx): produto de punto por
        // lane selecionado pelo imm8 (compartilhado entre as metades);
        // lanes independentes (split D-010, espelhando o arm sse41 dpps:
        // dst/src1 = a, src2 = b).
        "llvm.x86.avx.dp.ps.256" => {
            intrinsic_args!(fx, args => (a, b, _imm8); intrinsic);

            let imm8 =
                if let Some(imm8) = crate::constant::mir_operand_get_const_val(fx, &args[2].node) {
                    imm8
                } else {
                    fx.tcx.dcx().span_fatal(
                        span,
                        "Index argument for `_mm256_dp_ps` is not a constant",
                    );
                };
            let imm8 = imm8.to_u8();

            fn emit_vdpps_128<'tcx>(
                fx: &mut FunctionCx<'_, '_, 'tcx>,
                a: Value,
                b: Value,
                imm8: u8,
                out: CPlace<'tcx>,
            ) {
                codegen_inline_asm_inner(
                    fx,
                    &[InlineAsmTemplatePiece::String(
                        format!("vdpPS xmm0, xmm0, xmm1, {imm8}").into(),
                    )],
                    &[
                        CInlineAsmOperand::InOut {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::xmm0,
                            )),
                            _late: true,
                            in_value: a,
                            out_place: Some(out),
                        },
                        CInlineAsmOperand::In {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::xmm1,
                            )),
                            value: b,
                        },
                    ],
                    InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
                );
            }

            let (lane_count, lane_ty) = ret.layout().ty.simd_size_and_type(fx.tcx);
            let half_lanes = lane_count / 2;
            let half_clif_ty = fx
                .clif_type(lane_ty)
                .unwrap()
                .by(u32::try_from(half_lanes).unwrap())
                .unwrap();
            let half_layout = fx.layout_of(fx.tcx.types.i128);

            let (a_ptr, _) = a
                .try_to_ptr()
                .expect("vdpps 256-bit: a deve estar em memoria");
            let (b_ptr, _) = b
                .try_to_ptr()
                .expect("vdpps 256-bit: b deve estar em memoria");

            let a_lo = a_ptr.offset_i64(fx, 0).load(fx, half_clif_ty, MemFlagsData::trusted());
            let a_hi = a_ptr.offset_i64(fx, 16).load(fx, half_clif_ty, MemFlagsData::trusted());
            let b_lo = b_ptr.offset_i64(fx, 0).load(fx, half_clif_ty, MemFlagsData::trusted());
            let b_hi = b_ptr.offset_i64(fx, 16).load(fx, half_clif_ty, MemFlagsData::trusted());

            let ret_ptr = ret.to_ptr();
            let hi_ptr = ret_ptr.offset_i64(fx, 16);

            emit_vdpps_128(
                fx,
                a_lo,
                b_lo,
                imm8,
                CPlace::for_ptr(ret_ptr, half_layout),
            );
            emit_vdpps_128(
                fx,
                a_hi,
                b_hi,
                imm8,
                CPlace::for_ptr(hi_ptr, half_layout),
            );
        }

        // VRCP14PS/VRSQRTPS 256-bit (Project Ferrum, lote avx): aproximação
        // por lane (split D-010, espelhando o arm sse.rcp.ps; mnemônicos
        // VEX coerentes com os nomes `avx.*`).
        "llvm.x86.avx.rcp.ps.256" | "llvm.x86.avx.rsqrt.ps.256" => {
            let mnemonic = if intrinsic.contains("rcp") { "vrcpps" } else { "vrsqrtps" };

            fn emit_recip_128<'tcx>(
                fx: &mut FunctionCx<'_, '_, 'tcx>,
                a: Value,
                mnemonic: &str,
                out: CPlace<'tcx>,
            ) {
                codegen_inline_asm_inner(
                    fx,
                    &[InlineAsmTemplatePiece::String(
                        format!("{mnemonic} xmm0, xmm0").into(),
                    )],
                    &[
                        CInlineAsmOperand::InOut {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::xmm0,
                            )),
                            _late: true,
                            in_value: a,
                            out_place: Some(out),
                        },
                    ],
                    InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
                );
            }

            intrinsic_args!(fx, args => (a); intrinsic);

            let (lane_count, lane_ty) = ret.layout().ty.simd_size_and_type(fx.tcx);
            let half_lanes = lane_count / 2;
            let half_clif_ty = fx
                .clif_type(lane_ty)
                .unwrap()
                .by(u32::try_from(half_lanes).unwrap())
                .unwrap();
            let half_layout = fx.layout_of(fx.tcx.types.i128);

            let (a_ptr, _) = a
                .try_to_ptr()
                .expect("rcp/rsqrt 256-bit: o operando deve estar em memoria");
            let a_lo = a_ptr.offset_i64(fx, 0).load(fx, half_clif_ty, MemFlagsData::trusted());
            let a_hi = a_ptr.offset_i64(fx, 16).load(fx, half_clif_ty, MemFlagsData::trusted());

            let ret_ptr = ret.to_ptr();
            let hi_ptr = ret_ptr.offset_i64(fx, 16);

            emit_recip_128(fx, a_lo, mnemonic, CPlace::for_ptr(ret_ptr, half_layout));
            emit_recip_128(fx, a_hi, mnemonic, CPlace::for_ptr(hi_ptr, half_layout));
        }

        // VCVTPS2DQ/VCVTTTPS2DQ 256-bit (Project Ferrum, lote avx): 8
        // floats → 8 dwords, por lane de 128 bits (cada lane ocupa 16B
        // cheios — split D-010 simples, espelhando o arm sse2 cvtps2dq).
        // VCVTPD2DQ/VCVTTTPD2DQ 256-bit: 4 doubles → 4 dwords; aqui o
        // destino é 128 bits mesmo com origem de 256 (o intrinsic retorna
        // i32x4): cada metade da origem converte 2 doubles em 2 dwords
        // (8B inferiores de um resultado de 16B, superiores zerados).
        // A metade 0 vai direto para ret (16B: d0,d1 + zeros); a metade 1
        // vai para um slot de pilha e seus 8B inferiores (d2,d3) são
        // copiados para ret+8.
        "llvm.x86.avx.cvt.ps2dq.256"
        | "llvm.x86.avx.cvtt.ps2dq.256"
        | "llvm.x86.avx.cvt.pd2dq.256"
        | "llvm.x86.avx.cvtt.pd2dq.256" => {
            let is_ps = intrinsic.contains("ps2dq");
            let truncate = intrinsic.contains("cvtt");
            let mnemonic = match (is_ps, truncate) {
                (true, false) => "vcvtps2dq",
                (true, true) => "vcvttps2dq",
                (false, false) => "vcvtpd2dq",
                (false, true) => "vcvttpd2dq",
            };

            fn emit_cvt_128<'tcx>(
                fx: &mut FunctionCx<'_, '_, 'tcx>,
                a: Value,
                mnemonic: &str,
                out: CPlace<'tcx>,
            ) {
                codegen_inline_asm_inner(
                    fx,
                    &[InlineAsmTemplatePiece::String(
                        format!("{mnemonic} xmm0, xmm0").into(),
                    )],
                    &[
                        CInlineAsmOperand::InOut {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::xmm0,
                            )),
                            _late: true,
                            in_value: a,
                            out_place: Some(out),
                        },
                    ],
                    InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
                );
            }

            intrinsic_args!(fx, args => (a); intrinsic);

            let (a_ptr, _) = a
                .try_to_ptr()
                .expect("cvt 256-bit: o operando deve estar em memoria");
            let ret_ptr = ret.to_ptr();

            if is_ps {
                // f32x8 → i32x8: duas metades de 16B, cada uma convertida
                // em lane independente e escrita em ret/ret+16.
                let (lane_count, lane_ty) = ret.layout().ty.simd_size_and_type(fx.tcx);
                let half_lanes = lane_count / 2;
                let half_clif_ty = fx
                    .clif_type(lane_ty)
                    .unwrap()
                    .by(u32::try_from(half_lanes).unwrap())
                    .unwrap();
                let half_layout = fx.layout_of(fx.tcx.types.i128);

                let a_lo =
                    a_ptr.offset_i64(fx, 0).load(fx, half_clif_ty, MemFlagsData::trusted());
                let a_hi =
                    a_ptr.offset_i64(fx, 16).load(fx, half_clif_ty, MemFlagsData::trusted());
                let hi_ptr = ret_ptr.offset_i64(fx, 16);

                emit_cvt_128(fx, a_lo, mnemonic, CPlace::for_ptr(ret_ptr, half_layout));
                emit_cvt_128(fx, a_hi, mnemonic, CPlace::for_ptr(hi_ptr, half_layout));
            } else {
                // f64x4 (32B) → i32x4 (16B): metades da origem de 16B
                // (f64x2); metade 0 → ret (16B); metade 1 → slot, depois
                // copiamos os 8B inferiores (d2,d3) para ret+8.
                let half_src_clif = fx.clif_type(fx.tcx.types.f64).unwrap().by(2).unwrap();
                let half_layout = fx.layout_of(fx.tcx.types.i128);
                let i64_clif = fx.clif_type(fx.tcx.types.i64).unwrap();

                let a_lo = a_ptr.offset_i64(fx, 0).load(fx, half_src_clif, MemFlagsData::trusted());
                let a_hi =
                    a_ptr.offset_i64(fx, 16).load(fx, half_src_clif, MemFlagsData::trusted());

                let slot = fx.create_stack_slot(16, 16);

                emit_cvt_128(fx, a_lo, mnemonic, CPlace::for_ptr(ret_ptr, half_layout));
                emit_cvt_128(fx, a_hi, mnemonic, CPlace::for_ptr(slot, half_layout));

                let d23 = slot.load(fx, i64_clif, MemFlagsData::trusted());
                ret_ptr.offset_i64(fx, 8).store(fx, d23, MemFlagsData::trusted());
            }
        }

        // VMPSADBW 256-bit (Project Ferrum, lote avx2): soma de
        // diferenças absolutas por lane. Semântica VEX.256 (verificada
        // por diferencial com dados aleatórios, agrupando por offset):
        // cada lane usa bits distintos do imm8 — lane inferior: offset =
        // imm8[2:0]; lane superior: offset = imm8[5:3] (bits [7:6]
        // ignorados). O GAS deste ambiente rejeita `vmpsadbw` (até na
        // forma ymm), logo cada metade usa o `mpsadbw` legado (mesma
        // semântica por lane, offset de 3 bits) com o imm8 respectivo.
        // Operandos espelham o arm sse41 mpsadbw: InOut xmm0=a,
        // In xmm1=b. Split D-010.
        "llvm.x86.avx2.mpsadbw" => {
            intrinsic_args!(fx, args => (a, b, _imm8); intrinsic);

            let imm8 =
                if let Some(imm8) = crate::constant::mir_operand_get_const_val(fx, &args[2].node) {
                    imm8
                } else {
                    fx.tcx
                        .dcx()
                        .span_fatal(span, "Index argument for `_mm256_mpsadbw_epu8` is not a constant");
                };
            let imm8 = imm8.to_u8();

            fn emit_mpsadbw_128<'tcx>(
                fx: &mut FunctionCx<'_, '_, 'tcx>,
                a: Value,
                b: Value,
                imm8: u8,
                out: CPlace<'tcx>,
            ) {
                codegen_inline_asm_inner(
                    fx,
                    &[InlineAsmTemplatePiece::String(
                        format!("mpsadbw xmm0, xmm1, {imm8}").into(),
                    )],
                    &[
                        CInlineAsmOperand::InOut {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::xmm0,
                            )),
                            _late: true,
                            in_value: a,
                            out_place: Some(out),
                        },
                        CInlineAsmOperand::In {
                            reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                                X86InlineAsmReg::xmm1,
                            )),
                            value: b,
                        },
                    ],
                    InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
                );
            }

            let (lane_count, lane_ty) = ret.layout().ty.simd_size_and_type(fx.tcx);
            let half_lanes = lane_count / 2;
            let half_clif_ty = fx
                .clif_type(lane_ty)
                .unwrap()
                .by(u32::try_from(half_lanes).unwrap())
                .unwrap();
            let half_layout = fx.layout_of(fx.tcx.types.i128);

            let (a_ptr, _) = a
                .try_to_ptr()
                .expect("mpsadbw 256-bit: a deve estar em memoria");
            let (b_ptr, _) = b
                .try_to_ptr()
                .expect("mpsadbw 256-bit: b deve estar em memoria");

            let a_lo = a_ptr.offset_i64(fx, 0).load(fx, half_clif_ty, MemFlagsData::trusted());
            let a_hi = a_ptr.offset_i64(fx, 16).load(fx, half_clif_ty, MemFlagsData::trusted());
            let b_lo = b_ptr.offset_i64(fx, 0).load(fx, half_clif_ty, MemFlagsData::trusted());
            let b_hi = b_ptr.offset_i64(fx, 16).load(fx, half_clif_ty, MemFlagsData::trusted());

            let ret_ptr = ret.to_ptr();
            let hi_ptr = ret_ptr.offset_i64(fx, 16);

            emit_mpsadbw_128(
                fx,
                a_lo,
                b_lo,
                imm8 & 7,
                CPlace::for_ptr(ret_ptr, half_layout),
            );
            emit_mpsadbw_128(
                fx,
                a_hi,
                b_hi,
                (imm8 >> 3) & 7,
                CPlace::for_ptr(hi_ptr, half_layout),
            );
        }

        // VPERMPS 256-bit (Project Ferrum, lote avx2): permuta
        // INTER-lanes de 8 dwords. O diferencial determinístico (idx
        // = [7,6,5,4,3,2,1,0] -> reversão completa; idx com bits altos
        // mascarados por 3 bits) confirma dst[i] = src[idx[i] & 7] — a
        // doc stdarch ("across lanes") estava correta e a hipótese
        // per-lane (vpermilps por metade) foi refutada pelo oráculo.
        // A instrução VPERMPS é ymm-only e operandos de inline asm não
        // aceitam vetores > 128 bits (D-010), logo a permuta é emulada
        // com operações escalares — movimento puro de dwords,
        // independente do tipo (bits de float e inteiro idênticos).
        // Offset da origem via Pointer::offset_value (runtime).
        "llvm.x86.avx2.permps" => {
            intrinsic_args!(fx, args => (a, b); intrinsic);

            let (a_ptr, _) = a
                .try_to_ptr()
                .expect("permps: a deve estar em memoria");
            let (b_ptr, _) = b
                .try_to_ptr()
                .expect("permps: b (indices) deve estar em memoria");
            let ret_ptr = ret.to_ptr();

            let i32_clif = fx.clif_type(fx.tcx.types.i32).unwrap();
            let mask7 = fx.bcx.ins().iconst(types::I32, 7);
            let four = fx.bcx.ins().iconst(types::I32, 4);

            for i in 0..8i64 {
                // idx_i = idx[i] (i32 no offset 4*i).
                let idx_i = b_ptr
                    .offset_i64(fx, 4 * i)
                    .load(fx, i32_clif, MemFlagsData::trusted());
                // Mascara de 3 bits (bits baixos do índice).
                let masked = fx.bcx.ins().band(idx_i, mask7);
                // Offset em bytes: masked * 4 (imul; ishl por 4 seria ×16).
                let off = fx.bcx.ins().imul(masked, four);
                let off64 = fx.bcx.ins().uextend(types::I64, off);
                let src_i = a_ptr
                    .offset_value(fx, off64)
                    .load(fx, i32_clif, MemFlagsData::trusted());
                ret_ptr
                    .offset_i64(fx, 4 * i)
                    .store(fx, src_i, MemFlagsData::trusted());
            }
        }

        // Nichos universais (Project Ferrum, lote nichos): ldmxcsr/
        // stmxcsr/clflush/clflushopt recebem operando de memória
        // (ponteiro). O GAS 2.40 aceita a forma `[reg]` em
        // `.intel_syntax noprefix` (D-017: verificado com
        // `printf ... | as --64`). ldmxcsr lê a memória para o MXCSR e
        // stmxcsr escreve o MXCSR na memória: nem PURE nem NOMEM
        // (efeitos secundários + acesso a memória). clflush/clflushopt
        // despejam linhas de cache (efeitos secundários; hardware:
        // clflush ✓ e clflushopt ✓ no cpuinfo). Opções: apenas
        // NOSTACK (o corpo do asm não toca a pilha; o wrapper usa
        // stack slots para os operandos).
        "llvm.x86.sse.ldmxcsr"
        | "llvm.x86.sse.stmxcsr"
        | "llvm.x86.sse2.clflush"
        | "llvm.x86.clflushopt" => {
            let mnemonic = match intrinsic {
                "llvm.x86.sse.ldmxcsr" => "ldmxcsr",
                "llvm.x86.sse.stmxcsr" => "stmxcsr",
                "llvm.x86.sse2.clflush" => "clflush",
                _ => "clflushopt",
            };
            intrinsic_args!(fx, args => (p); intrinsic);
            let p = p.load_scalar(fx);
            // Template em pieces: `$0` só é substituído por um piece
            // Placeholder (o GAS veria o `$` literal — capturado pelo
            // mini-teste, D-018 camada 1).
            let template = [
                InlineAsmTemplatePiece::String(format!("{mnemonic} [").into()),
                InlineAsmTemplatePiece::Placeholder {
                    operand_idx: 0,
                    modifier: None,
                    span,
                },
                InlineAsmTemplatePiece::String("]".into()),
            ];
            codegen_inline_asm_inner(
                fx,
                &template,
                &[CInlineAsmOperand::In {
                    reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::ax)),
                    value: p,
                }],
                InlineAsmOptions::NOSTACK,
            );
        }

        // MASKMOVDQU (Project Ferrum, lote nichos): store seletivo byte a
        // byte (non-temporal): para cada byte, se o bit alto (0x80) do
        // byte correspondente da máscara estiver setado, o byte de dados
        // é gravado no endereço em RDI — operando IMPLÍCITO (o
        // X86InstrSSE.td da LLVM usa `Uses = [RDI]` em 64 bits;
        // confirmado por desmontagem: `maskmovdqu %xmm0,%xmm1` com a
        // máscara em xmm0 e os dados em xmm1). Formato Intel:
        // `maskmovdqu dados, mascara`. Operadores: dados em xmm1,
        // máscara em xmm0, ponteiro em di (o template não referencia
        // $2, mas o wrapper carrega todos os operandos In nos
        // registradores declarados).
        "llvm.x86.sse2.maskmov.dqu" => {
            intrinsic_args!(fx, args => (a, mask, p); intrinsic);
            let a = a.load_scalar(fx);
            let mask = mask.load_scalar(fx);
            let p = p.load_scalar(fx);
            // Template em pieces (Placeholder para $0/$1 — ver comentário
            // do arm acima).
            let template = [
                InlineAsmTemplatePiece::String("maskmovdqu ".into()),
                InlineAsmTemplatePiece::Placeholder {
                    operand_idx: 0,
                    modifier: None,
                    span,
                },
                InlineAsmTemplatePiece::String(", ".into()),
                InlineAsmTemplatePiece::Placeholder {
                    operand_idx: 1,
                    modifier: None,
                    span,
                },
            ];
            codegen_inline_asm_inner(
                fx,
                &template,
                &[
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                            X86InlineAsmReg::xmm1,
                        )),
                        value: a,
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                            X86InlineAsmReg::xmm0,
                        )),
                        value: mask,
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                            X86InlineAsmReg::di,
                        )),
                        value: p,
                    },
                ],
                InlineAsmOptions::NOSTACK,
            );
        }

        // Família XSAVE (Project Ferrum, lote xsave): xsave/xrstor/
        // xsaveopt/xsavec compartilham a forma (mem_addr: ptr, hi: u32,
        // lo: u32) — a máscara vai em EDX:EAX (implícito) e o operando
        // de memória é a área de save (align 64 bytes, contrato do
        // chamador). O GAS aceita `xsave [rdi]` etc. em Intel noprefix
        // (D-017). xsetbv/xsaves/xrstors ficam DIFERIDOS: ring0 (#GP →
        // SIGSEGV em processo usuário, verificado com sondas em
        // processos separados — BLOCKERS.md B-005).
        "llvm.x86.xsave"
        | "llvm.x86.xrstor"
        | "llvm.x86.xsaveopt"
        | "llvm.x86.xsavec" => {
            let mnemonic = match intrinsic {
                "llvm.x86.xsave" => "xsave",
                "llvm.x86.xrstor" => "xrstor",
                "llvm.x86.xsaveopt" => "xsaveopt",
                _ => "xsavec",
            };
            intrinsic_args!(fx, args => (p, hi, lo); intrinsic);
            let p = p.load_scalar(fx);
            let hi = hi.load_scalar(fx);
            let lo = lo.load_scalar(fx);
            let template = [
                InlineAsmTemplatePiece::String(format!("{mnemonic} [").into()),
                InlineAsmTemplatePiece::Placeholder {
                    operand_idx: 2,
                    modifier: None,
                    span,
                },
                InlineAsmTemplatePiece::String("]".into()),
            ];
            codegen_inline_asm_inner(
                fx,
                &template,
                &[
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                            X86InlineAsmReg::dx,
                        )),
                        value: hi,
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                            X86InlineAsmReg::ax,
                        )),
                        value: lo,
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(
                            X86InlineAsmReg::di,
                        )),
                        value: p,
                    },
                ],
                InlineAsmOptions::NOSTACK,
            );
        }

        // FXSAVE/FXRSTOR (Project Ferrum, lote fxsr): save/restore
        // legado (x87 + SSE + MMX) em área de 512 bytes com align 16
        // (desalinhamento -> #GP/#AC — contrato do chamador). Operando
        // único (ponteiro); o GAS aceita `fxsave [rax]` (D-017);
        // hardware: flag `fxsr` ✓. Wrappers stdarch estáveis (1.27):
        // `_fxsave`/`_fxrstor`.
        "llvm.x86.fxsave" | "llvm.x86.fxrstor" => {
            let mnemonic = if intrinsic == "llvm.x86.fxsave" {
                "fxsave"
            } else {
                "fxrstor"
            };
            intrinsic_args!(fx, args => (p); intrinsic);
            let p = p.load_scalar(fx);
            let template = [
                InlineAsmTemplatePiece::String(format!("{mnemonic} [").into()),
                InlineAsmTemplatePiece::Placeholder {
                    operand_idx: 0,
                    modifier: None,
                    span,
                },
                InlineAsmTemplatePiece::String("]".into()),
            ];
            codegen_inline_asm_inner(
                fx,
                &template,
                &[CInlineAsmOperand::In {
                    reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::ax)),
                    value: p,
                }],
                InlineAsmOptions::NOSTACK,
            );
        }

        "llvm.x86.aesni.aeskeygenassist" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_aeskeygenassist_si128&ig_expand=261
            intrinsic_args!(fx, args => (a, _imm8); intrinsic);

            let a = a.load_scalar(fx);

            let imm8 =
                if let Some(imm8) = crate::constant::mir_operand_get_const_val(fx, &args[1].node) {
                    imm8
                } else {
                    fx.tcx.dcx().span_fatal(
                        span,
                        "Index argument for `_mm_aeskeygenassist_si128` is not a constant",
                    );
                };

            let imm8 = imm8.to_u8();

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String(
                    format!("aeskeygenassist xmm0, xmm0, {imm8}").into(),
                )],
                &[CInlineAsmOperand::InOut {
                    reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                    _late: true,
                    in_value: a,
                    out_place: Some(ret),
                }],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.aesni.aesimc" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_aesimc_si128&ig_expand=260
            intrinsic_args!(fx, args => (a); intrinsic);

            let a = a.load_scalar(fx);

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String("aesimc xmm0, xmm0".into())],
                &[CInlineAsmOperand::InOut {
                    reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                    _late: true,
                    in_value: a,
                    out_place: Some(ret),
                }],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.aesni.aesenc" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_aesenc_si128&ig_expand=252
            intrinsic_args!(fx, args => (a, round_key); intrinsic);

            let a = a.load_scalar(fx);
            let round_key = round_key.load_scalar(fx);

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String("aesenc xmm0, xmm1".into())],
                &[
                    CInlineAsmOperand::InOut {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                        _late: true,
                        in_value: a,
                        out_place: Some(ret),
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm1)),
                        value: round_key,
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.aesni.aesenclast" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_aesenclast_si128&ig_expand=257
            intrinsic_args!(fx, args => (a, round_key); intrinsic);

            let a = a.load_scalar(fx);
            let round_key = round_key.load_scalar(fx);

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String("aesenclast xmm0, xmm1".into())],
                &[
                    CInlineAsmOperand::InOut {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                        _late: true,
                        in_value: a,
                        out_place: Some(ret),
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm1)),
                        value: round_key,
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.aesni.aesdec" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_aesdec_si128&ig_expand=242
            intrinsic_args!(fx, args => (a, round_key); intrinsic);

            let a = a.load_scalar(fx);
            let round_key = round_key.load_scalar(fx);

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String("aesdec xmm0, xmm1".into())],
                &[
                    CInlineAsmOperand::InOut {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                        _late: true,
                        in_value: a,
                        out_place: Some(ret),
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm1)),
                        value: round_key,
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.aesni.aesdeclast" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_aesdeclast_si128&ig_expand=247
            intrinsic_args!(fx, args => (a, round_key); intrinsic);

            let a = a.load_scalar(fx);
            let round_key = round_key.load_scalar(fx);

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String("aesdeclast xmm0, xmm1".into())],
                &[
                    CInlineAsmOperand::InOut {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                        _late: true,
                        in_value: a,
                        out_place: Some(ret),
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm1)),
                        value: round_key,
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.sha1rnds4" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_sha1rnds4_epu32&ig_expand=5877
            intrinsic_args!(fx, args => (a, b, _func); intrinsic);

            let a = a.load_scalar(fx);
            let b = b.load_scalar(fx);

            let func = if let Some(func) =
                crate::constant::mir_operand_get_const_val(fx, &args[2].node)
            {
                func
            } else {
                fx.tcx
                    .dcx()
                    .span_fatal(span, "Func argument for `_mm_sha1rnds4_epu32` is not a constant");
            };

            let func = func.to_u8();

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String(format!("sha1rnds4 xmm1, xmm2, {func}").into())],
                &[
                    CInlineAsmOperand::InOut {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm1)),
                        _late: true,
                        in_value: a,
                        out_place: Some(ret),
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm2)),
                        value: b,
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.sha1msg1" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_sha1msg1_epu32&ig_expand=5874
            intrinsic_args!(fx, args => (a, b); intrinsic);

            let a = a.load_scalar(fx);
            let b = b.load_scalar(fx);

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String("sha1msg1 xmm1, xmm2".into())],
                &[
                    CInlineAsmOperand::InOut {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm1)),
                        _late: true,
                        in_value: a,
                        out_place: Some(ret),
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm2)),
                        value: b,
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.sha1msg2" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_sha1msg2_epu32&ig_expand=5875
            intrinsic_args!(fx, args => (a, b); intrinsic);

            let a = a.load_scalar(fx);
            let b = b.load_scalar(fx);

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String("sha1msg2 xmm1, xmm2".into())],
                &[
                    CInlineAsmOperand::InOut {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm1)),
                        _late: true,
                        in_value: a,
                        out_place: Some(ret),
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm2)),
                        value: b,
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.sha1nexte" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_sha1nexte_epu32&ig_expand=5876
            intrinsic_args!(fx, args => (a, b); intrinsic);

            let a = a.load_scalar(fx);
            let b = b.load_scalar(fx);

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String("sha1nexte xmm1, xmm2".into())],
                &[
                    CInlineAsmOperand::InOut {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm1)),
                        _late: true,
                        in_value: a,
                        out_place: Some(ret),
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm2)),
                        value: b,
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.sha256rnds2" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_sha256rnds2_epu32&ig_expand=5977
            intrinsic_args!(fx, args => (a, b, k); intrinsic);

            let a = a.load_scalar(fx);
            let b = b.load_scalar(fx);
            let k = k.load_scalar(fx);

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String("sha256rnds2 xmm1, xmm2".into())],
                &[
                    CInlineAsmOperand::InOut {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm1)),
                        _late: true,
                        in_value: a,
                        out_place: Some(ret),
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm2)),
                        value: b,
                    },
                    // Implicit argument to the sha256rnds2 instruction
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                        value: k,
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.sha256msg1" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_sha256msg1_epu32&ig_expand=5975
            intrinsic_args!(fx, args => (a, b); intrinsic);

            let a = a.load_scalar(fx);
            let b = b.load_scalar(fx);

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String("sha256msg1 xmm1, xmm2".into())],
                &[
                    CInlineAsmOperand::InOut {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm1)),
                        _late: true,
                        in_value: a,
                        out_place: Some(ret),
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm2)),
                        value: b,
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.sha256msg2" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_sha256msg2_epu32&ig_expand=5976
            intrinsic_args!(fx, args => (a, b); intrinsic);

            let a = a.load_scalar(fx);
            let b = b.load_scalar(fx);

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String("sha256msg2 xmm1, xmm2".into())],
                &[
                    CInlineAsmOperand::InOut {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm1)),
                        _late: true,
                        in_value: a,
                        out_place: Some(ret),
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm2)),
                        value: b,
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        "llvm.x86.avx.ptestz.256" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm256_testz_si256&ig_expand=6945
            intrinsic_args!(fx, args => (a, b); intrinsic);

            assert_eq!(a.layout(), b.layout());
            let layout = a.layout();

            let (lane_count, lane_ty) = layout.ty.simd_size_and_type(fx.tcx);
            assert_eq!(lane_ty, fx.tcx.types.i64);
            assert_eq!(ret.layout().ty, fx.tcx.types.i32);
            assert_eq!(lane_count, 4);

            let a_lane0 = a.value_lane(fx, 0).load_scalar(fx);
            let a_lane1 = a.value_lane(fx, 1).load_scalar(fx);
            let a_lane2 = a.value_lane(fx, 2).load_scalar(fx);
            let a_lane3 = a.value_lane(fx, 3).load_scalar(fx);
            let b_lane0 = b.value_lane(fx, 0).load_scalar(fx);
            let b_lane1 = b.value_lane(fx, 1).load_scalar(fx);
            let b_lane2 = b.value_lane(fx, 2).load_scalar(fx);
            let b_lane3 = b.value_lane(fx, 3).load_scalar(fx);

            let zero0 = fx.bcx.ins().band(a_lane0, b_lane0);
            let zero1 = fx.bcx.ins().band(a_lane1, b_lane1);
            let zero2 = fx.bcx.ins().band(a_lane2, b_lane2);
            let zero3 = fx.bcx.ins().band(a_lane3, b_lane3);

            let all_zero0 = fx.bcx.ins().bor(zero0, zero1);
            let all_zero1 = fx.bcx.ins().bor(zero2, zero3);
            let all_zero = fx.bcx.ins().bor(all_zero0, all_zero1);

            let res = fx.bcx.ins().icmp_imm_u(IntCC::Equal, all_zero, 0);
            let res = CValue::by_val(
                fx.bcx.ins().uextend(types::I32, res),
                fx.layout_of(fx.tcx.types.i32),
            );
            ret.write_cvalue(fx, res);
        }

        "llvm.x86.rdtsc" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_rdtsc&ig_expand=5273

            let res_place = CPlace::new_stack_slot(
                fx,
                fx.layout_of(Ty::new_tup(fx.tcx, &[fx.tcx.types.u32, fx.tcx.types.u32])),
            );
            let eax_place = res_place.place_field(fx, FieldIdx::new(0));
            let edx_place = res_place.place_field(fx, FieldIdx::new(1));
            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String("rdtsc".into())],
                &[
                    CInlineAsmOperand::Out {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::ax)),
                        late: true,
                        place: Some(eax_place),
                    },
                    CInlineAsmOperand::Out {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::dx)),
                        late: true,
                        place: Some(edx_place),
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::NOMEM,
            );
            let res = res_place.to_cvalue(fx);
            ret.write_cvalue_transmute(fx, res);
        }

        // RDRAND/RDSEED: hardware random number generation (Project Ferrum,
        // backlog B16). The instruction writes the value to a register and
        // sets CF (1 = valid data available). stdarch declares the result as
        // a (value, success) tuple: u16/u32 + i32. Implemented with inline
        // asm: `setc` + `movzx` materialize CF as 0/1 in edx. eax/edx are
        // caller-clobbered under the SysV ABI, so the inline-asm wrapper does
        // not need to save them.
        "llvm.x86.rdrand.16" | "llvm.x86.rdrand.32"
        | "llvm.x86.rdseed.16" | "llvm.x86.rdseed.32" => {
            let mnemonic = if intrinsic.starts_with("llvm.x86.rdrand") {
                "rdrand"
            } else {
                "rdseed"
            };
            let width16 = intrinsic.ends_with(".16");
            let operand = if width16 { "ax" } else { "eax" };
            let value_ty = if width16 {
                fx.tcx.types.u16
            } else {
                fx.tcx.types.u32
            };

            let res_place = CPlace::new_stack_slot(
                fx,
                fx.layout_of(Ty::new_tup(fx.tcx, &[value_ty, fx.tcx.types.i32])),
            );
            let value_place = res_place.place_field(fx, FieldIdx::new(0));
            let flag_place = res_place.place_field(fx, FieldIdx::new(1));

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String(
                    format!("{mnemonic} {operand}\n\tsetc dl\n\tmovzx edx, dl").into(),
                )],
                &[
                    CInlineAsmOperand::Out {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::ax)),
                        late: true,
                        place: Some(value_place),
                    },
                    CInlineAsmOperand::Out {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::dx)),
                        late: true,
                        place: Some(flag_place),
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::NOMEM,
            );
            let res = res_place.to_cvalue(fx);
            ret.write_cvalue(fx, res);
        }

        // RDTSCP (Project Ferrum, backlog B16): TSC in edx:eax plus
        // IA32_TSC_AUX in ecx (upper 32 bits of eax/edx/ecx cleared on
        // Intel 64). stdarch declares (u64, u32).
        "llvm.x86.rdtscp" => {
            let tsc_pair = CPlace::new_stack_slot(
                fx,
                fx.layout_of(Ty::new_tup(fx.tcx, &[fx.tcx.types.u32, fx.tcx.types.u32])),
            );
            let aux_slot = CPlace::new_stack_slot(fx, fx.layout_of(fx.tcx.types.u32));
            let eax_place = tsc_pair.place_field(fx, FieldIdx::new(0));
            let edx_place = tsc_pair.place_field(fx, FieldIdx::new(1));
            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String("rdtscp".into())],
                &[
                    CInlineAsmOperand::Out {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::ax)),
                        late: true,
                        place: Some(eax_place),
                    },
                    CInlineAsmOperand::Out {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::dx)),
                        late: true,
                        place: Some(edx_place),
                    },
                    CInlineAsmOperand::Out {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::cx)),
                        late: true,
                        place: Some(aux_slot),
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::NOMEM,
            );
            let res_place = CPlace::new_stack_slot(
                fx,
                fx.layout_of(Ty::new_tup(fx.tcx, &[fx.tcx.types.u64, fx.tcx.types.u32])),
            );
            let tsc_value = tsc_pair.to_cvalue(fx);
            res_place
                .place_field(fx, FieldIdx::new(0))
                .write_cvalue_transmute(fx, tsc_value);
            let aux_value = aux_slot.to_cvalue(fx);
            res_place
                .place_field(fx, FieldIdx::new(1))
                .write_cvalue(fx, aux_value);
            let res = res_place.to_cvalue(fx);
            ret.write_cvalue(fx, res);
        }

        // Memory fences (Project Ferrum, backlog B17 lote e): single
        // instructions with no operands and no result. Lowered with inline
        // asm; the intrinsic returns unit, so `ret` is untouched.
        "llvm.x86.sse.sfence" | "llvm.x86.sse2.lfence" | "llvm.x86.sse2.mfence" => {
            let mnemonic = match intrinsic {
                "llvm.x86.sse.sfence" => "sfence",
                "llvm.x86.sse2.lfence" => "lfence",
                _ => "mfence",
            };
            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String(mnemonic.into())],
                &[],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::NOMEM,
            );
        }

        // RCPPS/RCPSS/RSQRTPS/RSQRTSS (Project Ferrum, backlog B17 lote e):
        // approximate reciprocal / reciprocal square root. Each intrinsic
        // takes a single __m128 and returns __m128; the packed forms round
        // every lane, the scalar forms round lane 0 and keep the upper lanes
        // (rcpss/rsqrtss xmm0, xmm0). Lowered with inline asm so the exact
        // hardware approximation is used; verified bit-identical against the
        // LLVM backend (same instruction).
        "llvm.x86.sse.rcp.ps"
        | "llvm.x86.sse.rcp.ss"
        | "llvm.x86.sse.rsqrt.ps"
        | "llvm.x86.sse.rsqrt.ss" => {
            let scalar = intrinsic.ends_with(".ss");
            let is_rcp = intrinsic.contains("rcp");
            let mnemonic = match (is_rcp, scalar) {
                (true, false) => "rcpps",
                (true, true) => "rcpss",
                (false, false) => "rsqrtps",
                (false, true) => "rsqrtss",
            };
            let a = codegen_operand(fx, &args[0].node).load_scalar(fx);
            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String(
                    format!("{mnemonic} xmm0, xmm0").into(),
                )],
                &[CInlineAsmOperand::InOut {
                    reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                    _late: true,
                    in_value: a,
                    out_place: Some(ret),
                }],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::NOMEM,
            );
        }
        // Scalar float-to-int conversions (Project Ferrum, backlog B17
        // lote e). cvtss2si/cvttss2si read the low float of a __m128;
        // cvtsd2si/cvttsd2si read the low double of a __m128d. All return
        // i32 in eax. The `t` forms truncate toward zero; the others round
        // per the MXCSR rounding mode. Out-of-range results yield the
        // integer indefinite value (0x80000000), produced by the hardware
        // instruction itself. Lowered with inline asm so the exact
        // instruction (with its rounding/overflow behaviour) is used.
        "llvm.x86.sse.cvtss2si"
        | "llvm.x86.sse.cvttss2si"
        | "llvm.x86.sse2.cvtsd2si"
        | "llvm.x86.sse2.cvttsd2si" => {
            let mnemonic = match intrinsic {
                "llvm.x86.sse.cvtss2si" => "cvtss2si",
                "llvm.x86.sse.cvttss2si" => "cvttss2si",
                "llvm.x86.sse2.cvtsd2si" => "cvtsd2si",
                _ => "cvttsd2si",
            };
            let a = codegen_operand(fx, &args[0].node).load_scalar(fx);
            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String(format!("{mnemonic} eax, xmm0").into())],
                &[
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                        value: a,
                    },
                    CInlineAsmOperand::Out {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::ax)),
                        late: true,
                        place: Some(ret),
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::NOMEM,
            );
        }
        // CVTSD2SS (Project Ferrum, backlog B17 lote e): convert the low
        // double of the source (__m128d) to a single and place it in the
        // low lane of the destination (__m128), preserving the upper
        // lanes. `cvtsd2ss xmm0, xmm1`: xmm0 is dest (InOut), xmm1 is the
        // source double (In).
        "llvm.x86.sse2.cvtsd2ss" => {
            let a = codegen_operand(fx, &args[0].node).load_scalar(fx);
            let b = codegen_operand(fx, &args[1].node).load_scalar(fx);
            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String("cvtsd2ss xmm0, xmm1".into())],
                &[
                    CInlineAsmOperand::InOut {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                        _late: true,
                        in_value: a,
                        out_place: Some(ret),
                    },
                    CInlineAsmOperand::In {
                        reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm1)),
                        value: b,
                    },
                ],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::NOMEM,
            );
        }
        "llvm.x86.vcvtps2ph.128" => {
            // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_cvtps_ph
            intrinsic_args!(fx, args => (a, _imm8); intrinsic);
            let a = a.load_scalar(fx);

            let imm8 =
                if let Some(imm8) = crate::constant::mir_operand_get_const_val(fx, &args[1].node) {
                    imm8
                } else {
                    fx.tcx
                        .dcx()
                        .span_fatal(span, "Index argument for `_mm_cvtps_ph` is not a constant");
                };

            let imm8 = imm8.to_u32();

            codegen_inline_asm_inner(
                fx,
                &[InlineAsmTemplatePiece::String(format!("vcvtps2ph xmm0, xmm0, {imm8}").into())],
                &[CInlineAsmOperand::InOut {
                    reg: InlineAsmRegOrRegClass::Reg(InlineAsmReg::X86(X86InlineAsmReg::xmm0)),
                    _late: true,
                    in_value: a,
                    out_place: Some(ret),
                }],
                InlineAsmOptions::NOSTACK | InlineAsmOptions::PURE | InlineAsmOptions::NOMEM,
            );
        }

        _ => {
            fx.tcx
                .dcx()
                .warn(format!("unsupported x86 llvm intrinsic {}; replacing with trap", intrinsic));
            let msg = format!(
                "{intrinsic} is not yet supported.\n\
                 See https://github.com/rust-lang/rustc_codegen_cranelift/issues/171\n\
                 Please open an issue at https://github.com/rust-lang/rustc_codegen_cranelift/issues"
            );
            crate::base::codegen_panic_nounwind(fx, &msg, span);
            return;
        }
    }

    let dest = target.expect("all llvm intrinsics used by stdlib should return");
    let ret_block = fx.get_block(dest);
    fx.bcx.ins().jump(ret_block, &[]);
}

// llvm.x86.avx2.vperm2i128
// llvm.x86.ssse3.pshuf.b.128
// llvm.x86.avx2.pshuf.b

fn llvm_add_sub<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    bin_op: BinOp,
    cb_in: Value,
    a: CValue<'tcx>,
    b: CValue<'tcx>,
) -> (Value, Value) {
    assert_eq!(a.layout().ty, b.layout().ty);

    // c + carry -> c + first intermediate carry or borrow respectively
    let int0 = crate::num::codegen_checked_int_binop(fx, bin_op, a, b);
    let c = int0.value_field(fx, FieldIdx::ZERO);
    let cb0 = int0.value_field(fx, FieldIdx::new(1)).load_scalar(fx);

    // c + carry -> c + second intermediate carry or borrow respectively
    let clif_ty = fx.clif_type(a.layout().ty).unwrap();
    let cb_in_as_int = fx.bcx.ins().uextend(clif_ty, cb_in);
    let cb_in_as_int = CValue::by_val(cb_in_as_int, fx.layout_of(a.layout().ty));
    let int1 = crate::num::codegen_checked_int_binop(fx, bin_op, c, cb_in_as_int);
    let (c, cb1) = int1.load_scalar_pair(fx);

    // carry0 | carry1 -> carry or borrow respectively
    let cb_out = fx.bcx.ins().bor(cb0, cb1);

    (cb_out, c)
}

enum PackSize {
    U8,
    U16,
    S8,
    S16,
}

impl PackSize {
    fn ret_clif_type(&self) -> Type {
        match self {
            Self::U8 | Self::S8 => types::I8,
            Self::U16 | Self::S16 => types::I16,
        }
    }
    fn src_clif_type(&self) -> Type {
        match self {
            Self::U8 | Self::S8 => types::I16,
            Self::U16 | Self::S16 => types::I32,
        }
    }
    fn src_ty<'tcx>(&self, tcx: TyCtxt<'tcx>) -> Ty<'tcx> {
        match self {
            Self::U8 | Self::S8 => tcx.types.i16,
            Self::U16 | Self::S16 => tcx.types.i32,
        }
    }
    fn ret_ty<'tcx>(&self, tcx: TyCtxt<'tcx>) -> Ty<'tcx> {
        match self {
            Self::U8 => tcx.types.u8,
            Self::S8 => tcx.types.i8,
            Self::U16 => tcx.types.u16,
            Self::S16 => tcx.types.i16,
        }
    }
    fn max(&self) -> i64 {
        match self {
            Self::U8 => u8::MAX as u64 as i64,
            Self::S8 => i8::MAX as u8 as u64 as i64,
            Self::U16 => u16::MAX as u64 as i64,
            Self::S16 => i16::MAX as u64 as u64 as i64,
        }
    }
    fn min(&self) -> i64 {
        match self {
            Self::U8 | Self::U16 => 0,
            Self::S8 => i16::from(i8::MIN) as u16 as i64,
            Self::S16 => i32::from(i16::MIN) as u32 as i64,
        }
    }
}

enum PackWidth {
    Sse = 1,
    Avx = 2,
}
impl PackWidth {
    fn divisor(&self) -> u64 {
        match self {
            Self::Sse => 1,
            Self::Avx => 2,
        }
    }
}

/// Implement an x86 pack instruction with the intrinsic `_mm{,256}pack{us,s}_epi{16,32}`.
/// Validated for correctness against LLVM, see commit `c8f5d35508e062bd2d95e6c03429bfec831db6d3`.
fn pack_instruction<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    a: CValue<'tcx>,
    b: CValue<'tcx>,
    ret: CPlace<'tcx>,
    ret_size: PackSize,
    width: PackWidth,
) {
    assert_eq!(a.layout(), b.layout());
    let layout = a.layout();

    let (src_lane_count, src_lane_ty) = layout.ty.simd_size_and_type(fx.tcx);
    let (ret_lane_count, ret_lane_ty) = ret.layout().ty.simd_size_and_type(fx.tcx);
    assert_eq!(src_lane_ty, ret_size.src_ty(fx.tcx));
    assert_eq!(ret_lane_ty, ret_size.ret_ty(fx.tcx));
    assert_eq!(src_lane_count * 2, ret_lane_count);

    let min = fx.bcx.ins().iconst(ret_size.src_clif_type(), ret_size.min());
    let max = fx.bcx.ins().iconst(ret_size.src_clif_type(), ret_size.max());
    let ret_lane_layout = fx.layout_of(ret_size.ret_ty(fx.tcx));

    let mut round = |source: CValue<'tcx>, source_offset: u64, dest_offset: u64| {
        let step_amount = src_lane_count / width.divisor();
        let dest_offset = step_amount * dest_offset;
        for idx in 0..step_amount {
            let lane = source.value_lane(fx, step_amount * source_offset + idx).load_scalar(fx);
            let sat = fx.bcx.ins().smax(lane, min);
            let sat = match ret_size {
                PackSize::U8 | PackSize::U16 => fx.bcx.ins().umin(sat, max),
                PackSize::S8 | PackSize::S16 => fx.bcx.ins().smin(sat, max),
            };
            let res = fx.bcx.ins().ireduce(ret_size.ret_clif_type(), sat);
            let res_lane = CValue::by_val(res, ret_lane_layout);
            ret.place_lane(fx, dest_offset + idx).write_cvalue(fx, res_lane);
        }
    };

    round(a, 0, 0);
    round(b, 0, 1);

    if let PackWidth::Avx = width {
        round(a, 1, 2);
        round(b, 1, 3);
    }
}
