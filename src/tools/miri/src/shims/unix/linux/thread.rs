use crate::*;

impl<'tcx> EvalContextExt<'tcx> for crate::MiriInterpCx<'tcx> {}
pub trait EvalContextExt<'tcx>: crate::MiriInterpCxExt<'tcx> {
    declare_shim! {
        name: __pthread_get_minstack,
        sig: extern "C" fn(*libc::pthread_attr_t) -> usize,
        only_in_std: true,
    }
    fn __pthread_get_minstack(
        &mut self,
        [_attr]: [&OpTy<'tcx>; 1],
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        let val = ecx.eval_libc("PTHREAD_STACK_MIN");
        ecx.write_scalar(val, dest)
    }
}
