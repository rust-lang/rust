use rustc_abi::Size;
use rustc_span::Symbol;

use crate::shims::ShimmedSymbol;
use crate::shims::sig::Varargs;
use crate::shims::unix::thread::{EvalContextExt as _, ThreadNameResult};
use crate::*;

const TASK_COMM_LEN: u64 = 16;

impl<'tcx> EvalContextExt<'tcx> for crate::MiriInterpCx<'tcx> {}
pub trait EvalContextExt<'tcx>: crate::MiriInterpCxExt<'tcx> {
    declare_shim! {
        name: prctl,
        sig: extern "C" fn(i32, ...) -> i32,
    }
    fn prctl(
        &mut self,
        [op]: [&OpTy<'tcx>; 1],
        varargs: Varargs<'tcx, '_>,
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();
        let pr_set_name = ecx.eval_libc_i32("PR_SET_NAME");
        let pr_get_name = ecx.eval_libc_i32("PR_GET_NAME");

        let res = match ecx.read_scalar(op)?.to_i32()? {
            op if op == pr_set_name => {
                let ([name], _) = ecx.check_varargs(
                    shim_varargs![*libc::c_char, ...],
                    varargs,
                    "prctl(PR_SET_NAME, ...)",
                )?;

                // The Linux kernel silently truncates long names.
                // https://www.man7.org/linux/man-pages/man2/PR_SET_NAME.2const.html
                let res = ecx.pthread_setname_np_shared(
                    None,
                    &name,
                    TASK_COMM_LEN,
                    /* truncate */ true,
                )?;
                assert_eq!(res, ThreadNameResult::Ok);
                Scalar::from_u32(0)
            }
            op if op == pr_get_name => {
                let ([name], _) = ecx.check_varargs(
                    shim_varargs![*libc::c_char, ...],
                    varargs,
                    "prctl(PR_GET_NAME, ...)",
                )?;

                let name = ecx.read_pointer(&name)?;
                let len = Scalar::from_target_usize(TASK_COMM_LEN, ecx);
                ecx.check_ptr_access(
                    name,
                    Size::from_bytes(TASK_COMM_LEN),
                    CheckInAllocMsg::MemoryAccess,
                )?;
                let res =
                    ecx.pthread_getname_np_shared(None, name, len, /* truncate*/ false)?;
                assert_eq!(res, ThreadNameResult::Ok);
                Scalar::from_u32(0)
            }
            op => throw_unsup_format!("Miri does not support `prctl` syscall with op={}", op),
        };
        ecx.write_scalar(res, dest)?;
        interp_ok(())
    }

    declare_shim! {
        name: gettid,
        sig: extern "C" fn() -> libc::pid_t,
    }
    fn gettid(&mut self, []: [&OpTy<'tcx>; 0], dest: &MPlaceTy<'tcx>) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        // For most platforms the return type is an `i32`, but some are unsigned. The TID
        // will always be positive so we don't need to differentiate.
        let tid = ecx.get_tid(ecx.active_thread());
        ecx.write_int(tid, dest)
    }

    declare_shim! {
        name: __cxa_thread_atexit_impl,
        sig: extern "C" fn(*_, *_, *_) -> i32,
        available_on: |tcx| tcx.sess.target.env == Env::Gnu,
    }
    fn __cxa_thread_atexit_impl(
        &mut self,
        [dtor, arg, dso]: [&OpTy<'tcx>; 3],
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        let dtor = ecx.read_pointer(dtor)?;
        let arg = ecx.read_scalar(arg)?;
        let dso = ecx.read_pointer(dso)?;

        // Determine the address of the __dso_handle symbol, which
        // we registered as an extern static shim.
        let dso_handle = Symbol::intern("__dso_handle");
        let ShimmedSymbol::StaticData(dso_ptr) = ecx.machine.shims.get(dso_handle).unwrap() else {
            unreachable!()
        };
        if dso.addr() != Pointer::from(dso_ptr).addr() {
            throw_unsup_format!(
                "__cxa_thread_atexit_impl: a DSO value other than the address of `__dso_handle` is not supported"
            );
        }

        let dtor = ecx.get_ptr_fn(dtor)?.as_instance()?;
        ecx.machine.tls.add_thread_atexit(
            ecx.active_thread(),
            dtor,
            arg,
            ecx.machine.current_user_relevant_span(),
        )?;

        ecx.write_int(0, dest)
    }
}
