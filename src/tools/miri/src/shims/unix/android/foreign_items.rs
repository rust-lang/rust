use rustc_middle::ty::Ty;
use rustc_span::Symbol;
use rustc_target::callconv::FnAbi;

use crate::shims::unix::linux_like::syscall::syscall;
use crate::*;

impl<'tcx> EvalContextExt<'tcx> for crate::MiriInterpCx<'tcx> {}
pub trait EvalContextExt<'tcx>: crate::MiriInterpCxExt<'tcx> {
    fn emulate_foreign_item_inner(
        &mut self,
        link_name: Symbol,
        abi: &FnAbi<'tcx, Ty<'tcx>>,
        args: &[OpTy<'tcx>],
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx, EmulateItemResult> {
        let ecx = self.eval_context_mut();
        match link_name.as_str() {
            // Miscellaneous
            "__errno" => {
                let [] =
                    &ecx.check_shim_sig(shim_sig!(extern "C" fn() -> *_), (link_name, abi, args))?;
                let errno_place = ecx.last_error_place()?;
                ecx.write_scalar(errno_place.to_ref(ecx).to_scalar(), dest)?;
            }

            // Dynamically invoked syscalls
            "syscall" => syscall(ecx, link_name, abi, args, dest)?,

            // std-only stubs
            "sendfile" if ecx.frame_in_std() => {
                let [_out_fd, _in_fd, _offset, _count] = &ecx.check_shim_sig(
                    shim_sig!(extern "C" fn(i32, i32, *libc::off_t, usize) -> isize),
                    (link_name, abi, args),
                )?;
                // Force std to use a fallback path.
                ecx.set_errno_and_return_neg1(LibcError("ENOSYS"), dest)?;
            }

            _ => return interp_ok(EmulateItemResult::NotSupported),
        }
        interp_ok(EmulateItemResult::NeedsReturn)
    }
}
