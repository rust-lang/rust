#![warn(clippy::arithmetic_side_effects)]

mod aarch64;
mod loongarch;
mod math;
mod simd;
mod x86;

#[rustfmt::skip] // prevent `use` reordering
use rand::RngExt;
use rustc_abi::{Endian, Size};
use rustc_middle::ty::Intrinsic;
use rustc_middle::{mir, ty};
use rustc_span::sym;
use rustc_target::spec::Arch;

use self::math::EvalContextExt as _;
use self::simd::EvalContextExt as _;
use crate::*;

/// Check that the number of args is what we expect.
fn check_intrinsic_arg_count<'a, 'tcx, const N: usize>(
    args: &'a [OpTy<'tcx>],
) -> InterpResult<'tcx, &'a [OpTy<'tcx>; N]>
where
    &'a [OpTy<'tcx>; N]: TryFrom<&'a [OpTy<'tcx>]>,
{
    if let Ok(ops) = args.try_into() {
        return interp_ok(ops);
    }
    throw_ub_format!(
        "incorrect number of arguments for intrinsic: got {}, expected {}",
        args.len(),
        N
    )
}

impl<'tcx> EvalContextExt<'tcx> for crate::MiriInterpCx<'tcx> {}
pub trait EvalContextExt<'tcx>: crate::MiriInterpCxExt<'tcx> {
    fn call_intrinsic(
        &mut self,
        instance: ty::Instance<'tcx>,
        args: &[OpTy<'tcx>],
        dest: &PlaceTy<'tcx>,
        ret: Option<mir::BasicBlock>,
        unwind: mir::UnwindAction,
    ) -> InterpResult<'tcx, Option<ty::Instance<'tcx>>> {
        let ecx = self.eval_context_mut();

        // See if the core engine can handle this intrinsic.
        if ecx.eval_intrinsic(instance, args, dest, ret)? {
            return interp_ok(None);
        }

        let def_id = instance.def_id();
        let intrinsic = ecx.tcx.intrinsic(def_id).unwrap();
        let res = match intrinsic.name {
            Intrinsic::Rustc(name) =>
                ecx.emulate_intrinsic_by_name(name.as_str(), instance.args, args, dest, ret)?,
            Intrinsic::Backend { .. } => EmulateItemResult::NotSupported,
        };
        res.jump_to_next_block(ecx, dest, ret, Some(unwind), |ecx| {
            // We haven't handled the intrinsic, let's see if we can use a fallback body.
            if intrinsic.must_be_overridden {
                let path = ecx.tcx.def_path_str(def_id);
                throw_unsup_format!("unimplemented intrinsic: `{path}`");
            }
            let intrinsic_fallback_is_spec = ecx
                .tcx
                .tool_attrs(
                    instance.def_id(),
                    &[sym::miri, sym::intrinsic_fallback_is_spec],
                )
                .next()
                .is_some();
            if !intrinsic_fallback_is_spec {
                let path = ecx.tcx.def_path_str(def_id);
                throw_unsup_format!(
                    "Miri can only use intrinsic fallback bodies that exactly reflect the specification: \
                    they fully check for UB and are as non-deterministic as possible. \
                    After verifying that `{path}` does so, add the `#[miri::intrinsic_fallback_is_spec]` \
                    attribute to it; also ping @rust-lang/miri when you do that",
                );
            }
            interp_ok(Some(ty::Instance {
                def: ty::InstanceKind::Item(instance.def_id()),
                args: instance.args,
            }))
        })
    }

    /// Emulates a Miri-supported intrinsic (not supported by the core engine).
    /// Returns `Ok(true)` if the intrinsic was handled.
    fn emulate_intrinsic_by_name(
        &mut self,
        intrinsic_name: &str,
        generic_args: ty::GenericArgs<'tcx>,
        args: &[OpTy<'tcx>],
        dest: &PlaceTy<'tcx>,
        ret: Option<mir::BasicBlock>,
    ) -> InterpResult<'tcx, EmulateItemResult> {
        let ecx = self.eval_context_mut();

        if let Some(name) = intrinsic_name.strip_prefix("simd_") {
            return ecx.emulate_simd_intrinsic(name, args, dest);
        }

        match intrinsic_name {
            // Basic control flow
            "abort_immediate" => {
                // Note that `abort_immediate` is also hooked separately in CTFE.
                throw_machine_stop!(TerminationInfo::Abort(
                    "the program aborted execution".to_owned()
                ));
            }
            "catch_unwind" => {
                let [try_fn, data, catch_fn] = check_intrinsic_arg_count(args)?;
                ecx.handle_catch_unwind(try_fn, data, catch_fn, dest, ret)?;
                // This pushed a stack frame, don't jump to `ret`.
                return interp_ok(EmulateItemResult::AlreadyJumped);
            }

            // Memory model / provenance manipulation
            "ptr_mask" => {
                let [ptr, mask] = check_intrinsic_arg_count(args)?;

                let ptr = ecx.read_pointer(ptr)?;
                let mask = ecx.read_target_usize(mask)?;

                let masked_addr = Size::from_bytes(ptr.addr().bytes() & mask);

                ecx.write_pointer(Pointer::new(ptr.provenance, masked_addr), dest)?;
            }

            // We want to return either `true` or `false` at random, or else something like
            // ```
            // if !is_val_statically_known(0) { unreachable_unchecked(); }
            // ```
            // Would not be considered UB, or the other way around (`is_val_statically_known(0)`).
            "is_val_statically_known" => {
                let [_arg] = check_intrinsic_arg_count(args)?;
                // FIXME: should we check for validity here? It's tricky because we do not have a
                // place. Codegen does not seem to set any attributes like `noundef` for intrinsic
                // calls, so we don't *have* to do anything.
                let branch: bool = ecx.machine.rng.get_mut().random();
                ecx.write_scalar(Scalar::from_bool(branch), dest)?;
            }

            // Abstract allocator intrinsics
            "abstract_allocator_child_alloc" => {
                let [ptr, _size, _align, _zeroed] = check_intrinsic_arg_count(args)?;
                // FIXME: currently does not check for UB.
                let ptr = ecx.read_pointer(ptr)?;
                
                ecx.write_pointer(ptr, dest)?;
            }
            "abstract_allocator_child_dealloc" => {
                let [ptr, _size, _align] = check_intrinsic_arg_count(args)?;
                // FIXME: currently does not check for UB.
                let ptr = ecx.read_pointer(ptr)?;

                ecx.write_pointer(ptr, dest)?;
            }

            // Other
            "breakpoint" => {
                let [] = check_intrinsic_arg_count(args)?;
                // normally this would raise a SIGTRAP, which aborts if no debugger is connected
                throw_machine_stop!(TerminationInfo::Abort(format!("trace/breakpoint trap")))
            }

            "assert_inhabited" | "assert_zero_valid" | "assert_mem_uninitialized_valid" => {
                // Make these a NOP, so we get the better Miri-native error messages.
            }

            _ => return ecx.emulate_math_intrinsic(intrinsic_name, generic_args, args, dest),
        }

        interp_ok(EmulateItemResult::NeedsReturn)
    }

    fn call_llvm_intrinsic(
        &mut self,
        instance: ty::Instance<'tcx>,
        args: &[OpTy<'tcx>],
        dest: &PlaceTy<'tcx>,
        ret: Option<mir::BasicBlock>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        let link_name = ecx.tcx.codegen_fn_attrs(instance.def_id()).symbol_name.unwrap();

        // These are anyway mostly vector intrinsics and vectors live in memory.
        let dest = ecx.force_allocation(dest)?;

        let res = 'handled: {
            match link_name.as_str() {
                // LLVM intrinsics
                "llvm.prefetch.p0" => {
                    let [p, rw, loc, ty] = ecx.check_shim_sig_llvm_intrinsic(link_name, args)?;

                    let _ = ecx.read_pointer(p)?;
                    let rw = ecx.read_scalar(rw)?.to_i32()?;
                    let loc = ecx.read_scalar(loc)?.to_i32()?;
                    let ty = ecx.read_scalar(ty)?.to_i32()?;

                    if ty == 1 {
                        // Data cache prefetch.
                        // Notably, we do not have to check the pointer, this operation is never UB!

                        if !matches!(rw, 0 | 1) {
                            throw_unsup_format!(
                                "invalid `rw` value passed to `llvm.prefetch`: {rw}"
                            );
                        }
                        if !matches!(loc, 0..=3) {
                            throw_unsup_format!(
                                "invalid `loc` value passed to `llvm.prefetch`: {loc}"
                            );
                        }
                    } else {
                        throw_unsup_format!("unsupported `llvm.prefetch` type argument: {ty}");
                    }
                }
                // Used to implement the x86 `_mm{,256,512}_popcnt_epi{8,16,32,64}` and wasm
                // `{i,u}8x16_popcnt` functions.
                name if name.starts_with("llvm.ctpop.v")
                    && ecx.tcx.sess.target.endian == Endian::Little =>
                {
                    let [op] = ecx.check_shim_sig_llvm_intrinsic(link_name, args)?;

                    let (op, op_len) = ecx.project_to_simd(op)?;
                    let (dest, dest_len) = ecx.project_to_simd(&dest)?;

                    assert_eq!(dest_len, op_len);

                    for i in 0..dest_len {
                        // Use `read_int` to get a zero-extended `u128`. Those
                        // extra zeros will not affect `count_ones`.
                        let op = ecx.read_int::<u128>(&ecx.project_index(&op, i)?)?;
                        let res = op.count_ones();

                        ecx.write_int(res, &ecx.project_index(&dest, i)?)?;
                    }
                }

                // Target-specific shims
                name if name.starts_with("llvm.x86.")
                    && matches!(ecx.tcx.sess.target.arch, Arch::X86 | Arch::X86_64)
                    && ecx.tcx.sess.target.endian == Endian::Little =>
                    break 'handled x86::EvalContextExt::emulate_x86_intrinsic(
                        ecx, link_name, args, &dest,
                    )?,
                name if name.starts_with("llvm.aarch64.")
                    && ecx.tcx.sess.target.arch == Arch::AArch64
                    && ecx.tcx.sess.target.endian == Endian::Little =>
                    break 'handled aarch64::EvalContextExt::emulate_aarch64_intrinsic(
                        ecx, link_name, args, &dest,
                    )?,
                name if name.starts_with("llvm.loongarch.")
                    && matches!(
                        ecx.tcx.sess.target.arch,
                        Arch::LoongArch32 | Arch::LoongArch64
                    )
                    && ecx.tcx.sess.target.endian == Endian::Little =>
                    break 'handled loongarch::EvalContextExt::emulate_loongarch_intrinsic(
                        ecx, link_name, args, &dest,
                    )?,
                _ => break 'handled EmulateItemResult::NotSupported,
            }
            EmulateItemResult::NeedsReturn
        };

        // The rest either implements the logic, or falls back to `lookup_exported_symbol`.
        res.jump_to_next_block(ecx, &dest.clone().into(), ret, None, |ecx| {
            throw_machine_stop!(TerminationInfo::UnsupportedForeignItem(format!(
                "can't call LLVM intrinsic `{link_name}` on architecture `{arch}`",
                arch = ecx.tcx.sess.target.arch,
            )));
        })
    }
}
