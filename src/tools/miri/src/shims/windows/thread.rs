use rustc_abi::ExternAbi;

use self::shims::windows::handle::{EvalContextExt as _, Handle, PseudoHandle};
use crate::shims::os_str::bytes_to_os_str;
use crate::*;

impl<'tcx> EvalContextExt<'tcx> for crate::MiriInterpCx<'tcx> {}

#[allow(non_snake_case)]
pub trait EvalContextExt<'tcx>: crate::MiriInterpCxExt<'tcx> {
    fn CreateThread(
        &mut self,
        security_op: &OpTy<'tcx>,
        stacksize_op: &OpTy<'tcx>,
        start_op: &OpTy<'tcx>,
        arg_op: &OpTy<'tcx>,
        flags_op: &OpTy<'tcx>,
        thread_id_op: &OpTy<'tcx>,
    ) -> InterpResult<'tcx, ThreadId> {
        let ecx = self.eval_context_mut();

        let security = ecx.read_pointer(security_op)?;
        // stacksize is ignored, but still needs to be a valid usize
        ecx.read_target_usize(stacksize_op)?;
        let start_routine = ecx.read_pointer(start_op)?;
        let func_arg = ecx.read_immediate(arg_op)?;
        let flags = ecx.read_scalar(flags_op)?.to_u32()?;
        let thread_id_place = ecx.deref_pointer(thread_id_op)?;

        let stack_size_param_is_a_reservation =
            ecx.eval_windows_u32("c", "STACK_SIZE_PARAM_IS_A_RESERVATION");

        // We ignore the stack size, so we also ignore the
        // `STACK_SIZE_PARAM_IS_A_RESERVATION` flag.
        if flags != 0 && flags != stack_size_param_is_a_reservation {
            throw_unsup_format!("unsupported `dwCreationFlags` {} in `CreateThread`", flags)
        }

        if !ecx.ptr_is_null(security)? {
            throw_unsup_format!("non-null `lpThreadAttributes` in `CreateThread`")
        }

        let thread_id = ecx.start_regular_thread(
            start_routine,
            ExternAbi::System { unwind: false },
            func_arg,
            ecx.layout_of(ecx.tcx.types.u32)?,
        )?;
        if !ecx.ptr_is_null(thread_id_place.ptr())? {
            ecx.write_int(thread_id.to_u32(), &thread_id_place)?;
        }
        interp_ok(thread_id)
    }

    fn WaitForSingleObject(
        &mut self,
        handle_op: &OpTy<'tcx>,
        timeout_op: &OpTy<'tcx>,
        return_dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        let handle = ecx.read_handle(handle_op, "WaitForSingleObject")?;
        let timeout = ecx.read_scalar(timeout_op)?.to_u32()?;

        let joined_thread_id = match handle {
            Handle::Thread(thread) => thread,
            // Unlike on posix, the outcome of joining the current thread is not documented.
            // On current Windows, it just deadlocks.
            Handle::Pseudo(PseudoHandle::CurrentThread) => ecx.active_thread(),
            _ => ecx.invalid_handle("WaitForSingleObject")?,
        };

        if timeout != ecx.eval_windows_u32("c", "INFINITE") {
            throw_unsup_format!("`WaitForSingleObject` with non-infinite timeout");
        }

        ecx.join_thread(
            joined_thread_id,
            /* success_retval */ ecx.eval_windows("c", "WAIT_OBJECT_0"),
            return_dest,
        )?;

        interp_ok(())
    }

    declare_shim! {
        name: SetThreadDescription,
        sig: extern "system" fn(winapi::HANDLE, *_) -> i32,
    }
    fn SetThreadDescription(
        &mut self,
        [handle, name]: [&OpTy<'tcx>; 2],
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        let handle = ecx.read_handle(handle, "SetThreadDescription")?;
        let name = ecx.read_wide_str(ecx.read_pointer(name)?)?;

        let thread = match handle {
            Handle::Thread(thread) => thread,
            Handle::Pseudo(PseudoHandle::CurrentThread) => ecx.active_thread(),
            _ => ecx.invalid_handle("SetThreadDescription")?,
        };
        // FIXME: use non-lossy conversion
        ecx.set_thread_name(thread, String::from_utf16_lossy(&name).into_bytes());
        ecx.write_int(0, dest)
    }

    declare_shim! {
        name: GetThreadDescription,
        sig: extern "system" fn(winapi::HANDLE, **u16) -> i32,
    }
    fn GetThreadDescription(
        &mut self,
        [handle, name_ptr]: [&OpTy<'tcx>; 2],
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        let handle = ecx.read_handle(handle, "GetThreadDescription")?;
        let name_ptr = ecx.deref_pointer(name_ptr)?; // the pointer where we should store the ptr to the name

        let thread = match handle {
            Handle::Thread(thread) => thread,
            Handle::Pseudo(PseudoHandle::CurrentThread) => ecx.active_thread(),
            _ => ecx.invalid_handle("GetThreadDescription")?,
        };
        // Looks like the default thread name is empty.
        let name = ecx.get_thread_name(thread).unwrap_or(b"").to_owned();
        let name =
            ecx.alloc_os_str_as_wide_str(bytes_to_os_str(&name)?, MiriMemoryKind::WinLocal.into())?;
        let name = Scalar::from_maybe_pointer(name, ecx);

        ecx.write_scalar(name, &name_ptr)?;
        ecx.write_int(0, dest)
    }
}
