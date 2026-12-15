use crate::shims::unix::ThreadNameResult;
use crate::shims::unix::thread::EvalContextExt as _;
use crate::*;

impl<'tcx> EvalContextExt<'tcx> for crate::MiriInterpCx<'tcx> {}
pub trait EvalContextExt<'tcx>: crate::MiriInterpCxExt<'tcx> {
    declare_shim! {
        name: pthread_setname_np,
        sig: extern "C" fn(libc::pthread_t, *_) -> i32,
    }
    fn pthread_setname_np(
        &mut self,
        [thread, name]: [&OpTy<'tcx>; 2],
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        // THREAD_NAME_MAX allows a thread name of 31+1 length
        // https://github.com/illumos/illumos-gate/blob/7671517e13b8123748eda4ef1ee165c6d9dba7fe/usr/src/uts/common/sys/thread.h#L613
        let max_len = 32;
        // See https://illumos.org/man/3C/pthread_setname_np for the error codes.
        let res = match ecx.pthread_setname_np_shared(
            Some(thread),
            name,
            max_len,
            /* truncate */ false,
        )? {
            ThreadNameResult::Ok => Scalar::from_u32(0),
            ThreadNameResult::NameTooLong => ecx.eval_libc("ERANGE"),
        };
        ecx.write_scalar(res, dest)
    }

    declare_shim! {
        name: pthread_getname_np,
        sig: extern "C" fn(libc::pthread_t, *_, usize) -> i32
    }
    fn pthread_getname_np(
        &mut self,
        [thread, name, len]: [&OpTy<'tcx>; 3],
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        // See https://illumos.org/man/3C/pthread_getname_np for the error codes.
        let res = match ecx.pthread_getname_np_shared(
            Some(thread),
            ecx.read_pointer(name)?,
            ecx.read_scalar(len)?,
            /* truncate */ false,
        )? {
            ThreadNameResult::Ok => Scalar::from_u32(0),
            ThreadNameResult::NameTooLong => ecx.eval_libc("ERANGE"),
        };
        ecx.write_scalar(res, dest)
    }
}
