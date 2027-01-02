//! Unwinding runtime for Miri.
//!
//! The core pieces of the runtime are:
//! - An implementation of `catch_unwind` that pushes the invoked stack frame with
//!   some extra metadata derived from the panic-catching arguments of `catch_unwind`.
//! - A hack in `libpanic_unwind` that calls the `miri_start_unwind` intrinsic instead of the
//!   target-native panic runtime. (This lives in the rustc repo.)
//! - An implementation of `miri_start_unwind` that stores its argument (the panic payload), and
//!   then immediately returns, but on the *unwind* edge (not the normal return edge), thus
//!   initiating unwinding.
//! - A hook executed each time a frame is popped, such that if the frame pushed by `catch_unwind`
//!   gets popped *during unwinding*, we take the panic payload and store it according to the extra
//!   metadata we remembered when pushing said frame.

use rustc_abi::ExternAbi;
use rustc_middle::mir;
use rustc_target::spec::PanicStrategy;

use crate::*;

/// Holds all of the relevant data for when unwinding hits a `try` frame.
#[derive(Debug)]
pub struct CatchUnwindData<'tcx> {
    /// The `catch_fn` callback to call in case of a panic.
    catch_fn: Pointer,
    /// The `data` argument for that callback.
    data: ImmTy<'tcx>,
    /// The return place from the original call to `try`.
    dest: MPlaceTy<'tcx>,
    /// The return block from the original call to `try`.
    ret: Option<mir::BasicBlock>,
}

impl VisitProvenance for CatchUnwindData<'_> {
    fn visit_provenance(&self, visit: &mut VisitWith<'_>) {
        let CatchUnwindData { catch_fn, data, dest, ret: _ } = self;
        catch_fn.visit_provenance(visit);
        data.visit_provenance(visit);
        dest.visit_provenance(visit);
    }
}

impl<'tcx> EvalContextExt<'tcx> for crate::MiriInterpCx<'tcx> {}
pub trait EvalContextExt<'tcx>: crate::MiriInterpCxExt<'tcx> {
    declare_shim! {
        name: miri_start_unwind,
        sig: extern "Rust" fn(*()) -> !,
    }
    declare_shim! {
        name: _Unwind_RaiseException,
        // Look up the return type via `panic_unwind::`, not via `unwind::`, as
        // the latter it not always unique.
        sig: extern "C" fn(*_) -> panic_unwind::imp::uw::_Unwind_Reason_Code,
        // This is not formally part of POSIX, but it is very wide-spread on POSIX systems.
        // It was originally specified as part of the Itanium C++ ABI:
        // https://itanium-cxx-abi.github.io/cxx-abi/abi-eh.html#base-throw.
        // On Linux it is
        // documented as part of the LSB:
        // https://refspecs.linuxfoundation.org/LSB_5.0.0/LSB-Core-generic/LSB-Core-generic/baselib--unwind-raiseexception.html
        // Basically every other UNIX uses the exact same api though. Arm also references
        // back to the Itanium C++ ABI for the definition of `_Unwind_RaiseException` for
        // arm64:
        // https://github.com/ARM-software/abi-aa/blob/main/cppabi64/cppabi64.rst#toc-entry-35
        // For arm32 they did something custom, but similar enough that the same
        // `_Unwind_RaiseException` impl in miri should work:
        // https://github.com/ARM-software/abi-aa/blob/main/ehabi32/ehabi32.rst
        // MinGW implements _Unwind_RaiseException on top of SEH exceptions.
        available_on: |tcx| {
            matches!(tcx.sess.target.os, Os::Linux | Os::FreeBsd | Os::Illumos | Os::Solaris | Os::Android | Os::MacOs) ||
            (tcx.sess.target.os == Os::Windows && tcx.sess.target.env == Env::Gnu)
        },
        // This function looks and behaves exactly like miri_start_unwind.
        call: |ecx, args, dest| ecx.miri_start_unwind(args, dest)
    }
    /// Handles the special `miri_start_unwind` intrinsic, which is called
    /// by libpanic_unwind to delegate the actual unwinding process to Miri.
    fn miri_start_unwind(
        &mut self,
        [payload]: [&OpTy<'tcx>; 1],
        _dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx, EmulateItemResult> {
        let ecx = self.eval_context_mut();

        trace!("miri_start_unwind: {:?}", ecx.frame().instance());

        let payload = ecx.read_immediate(payload)?;
        let thread = ecx.active_thread_mut();
        thread.unwind_payloads.push(payload);

        interp_ok(EmulateItemResult::NeedsUnwind)
    }

    /// Handles the `catch_unwind` intrinsic.
    fn handle_catch_unwind(
        &mut self,
        try_fn: &OpTy<'tcx>,
        data: &OpTy<'tcx>,
        catch_fn: &OpTy<'tcx>,
        dest: &PlaceTy<'tcx>,
        ret: Option<mir::BasicBlock>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        // Signature:
        //   fn catch_unwind(try_fn: unsafe fn(*mut Data), data: *mut Data, catch_fn: unsafe fn(*mut Data, *mut u8)) -> bool
        // Calls `try_fn` with `data` as argument. If that executes normally, returns 0.
        // If that unwinds, calls `catch_fn` with the first argument being `data` and
        // then second argument being a target-dependent `payload` (i.e. it is up to us to define
        // what that is), and returns 1.
        // The `payload` is passed (by libstd) to `__rust_panic_cleanup`, which is then expected to
        // return a `Box<dyn Any + Send + 'static>`.
        // In Miri, `miri_start_unwind` is passed exactly that type, so we make the `payload` simply
        // a pointer to `Box<dyn Any + Send + 'static>`.

        // Get all the arguments.
        let try_fn = ecx.read_pointer(try_fn)?;
        let data = ecx.read_immediate(data)?;
        let catch_fn = ecx.read_pointer(catch_fn)?;
        let dest = ecx.force_allocation(dest)?; // needs to be valid across fn calls

        // Now we make a function call, and pass `data` as first and only argument.
        let f_instance = ecx.get_ptr_fn(try_fn)?.as_instance()?;
        trace!("try_fn: {:?}", f_instance);
        #[allow(clippy::cloned_ref_to_slice_refs)] // the code is clearer as-is
        ecx.call_function(
            f_instance,
            ExternAbi::Rust,
            &[data.clone()],
            None,
            // Directly return to caller.
            ReturnContinuation::Goto { ret, unwind: mir::UnwindAction::Continue },
        )?;

        // We ourselves will return `0`, eventually (will be overwritten if we catch a panic).
        ecx.write_int(0, &dest)?;

        // In unwind mode, we tag this frame with the extra data needed to catch unwinding.
        // This lets `handle_stack_pop` (below) know that we should stop unwinding
        // when we pop this frame.
        if ecx.tcx.sess.panic_strategy() == PanicStrategy::Unwind {
            ecx.frame_mut().extra.catch_unwind =
                Some(CatchUnwindData { catch_fn, data, dest, ret });
        }

        interp_ok(())
    }

    fn handle_stack_pop_unwind(
        &mut self,
        mut extra: FrameExtra<'tcx>,
        unwinding: bool,
    ) -> InterpResult<'tcx, ReturnAction> {
        let ecx = self.eval_context_mut();
        trace!("handle_stack_pop_unwind(extra = {:?}, unwinding = {})", extra, unwinding);

        // We only care about `catch_panic` if we're unwinding - if we're doing a normal
        // return, then we don't need to do anything special.
        if let (true, Some(catch_unwind)) = (unwinding, extra.catch_unwind.take()) {
            // We've just popped a frame that was pushed by `catch_unwind`,
            // and we are unwinding, so we should catch that.
            trace!(
                "unwinding: found catch_panic frame during unwinding: {:?}",
                ecx.frame().instance()
            );

            // We set the return value of `catch_unwind` to 1, since there was a panic.
            ecx.write_scalar(Scalar::from_bool(true), &catch_unwind.dest)?;

            // The Thread's `panic_payload` holds what was passed to `miri_start_unwind`.
            // This is exactly the second argument we need to pass to `catch_fn`.
            let payload = ecx.active_thread_mut().unwind_payloads.pop().unwrap();

            // Push the `catch_fn` stackframe.
            let f_instance = ecx.get_ptr_fn(catch_unwind.catch_fn)?.as_instance()?;
            trace!("catch_fn: {:?}", f_instance);
            ecx.call_function(
                f_instance,
                ExternAbi::Rust,
                &[catch_unwind.data, payload],
                None,
                // Directly return to caller of `catch_unwind`.
                ReturnContinuation::Goto {
                    ret: catch_unwind.ret,
                    // `catch_fn` must not unwind.
                    unwind: mir::UnwindAction::Unreachable,
                },
            )?;

            // We pushed a new stack frame, the engine should not do any jumping now!
            interp_ok(ReturnAction::NoJump)
        } else {
            interp_ok(ReturnAction::Normal)
        }
    }
}
