use crate::*;

impl<'tcx> EvalContextExt<'tcx> for crate::MiriInterpCx<'tcx> {}
pub trait EvalContextExt<'tcx>: crate::MiriInterpCxExt<'tcx> {
    declare_shim! {
        name: pthread_getthreadid_np,
        sig: extern "C" fn() -> i32,
    }
    fn pthread_getthreadid_np(
        &mut self,
        []: [&OpTy<'tcx>; 0],
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        // For most platforms the return type is an `i32`, but some are unsigned. The TID
        // will always be positive so we don't need to differentiate.
        let tid = ecx.get_tid(ecx.active_thread());
        ecx.write_int(tid, dest)
    }
}
