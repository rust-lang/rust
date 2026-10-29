use std::io::ErrorKind;

use rustc_middle::ty::Ty;
use rustc_span::Symbol;
use rustc_target::callconv::FnAbi;

use super::sync::EvalContextExt as _;
use crate::shims::unix::*;
use crate::*;

pub fn is_dyn_sym(_name: &str) -> bool {
    false
}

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
            // Threading
            "pthread_setname_np" => {
                let [thread, name] = &ecx.check_shim_sig(
                    shim_sig!(extern "C" fn(libc::pthread_t, *_) -> i32),
                    (link_name, abi, args),
                )?;
                let max_len = u64::MAX; // FreeBSD does not seem to have a limit.
                let res = match ecx.pthread_setname_np(
                    Some(thread),
                    ecx.read_pointer(name)?,
                    max_len,
                    /* truncate */ false,
                )? {
                    ThreadNameResult::Ok => Scalar::from_u32(0),
                    ThreadNameResult::NameTooLong => unreachable!(),
                };
                ecx.write_scalar(res, dest)?;
            }
            "pthread_getname_np" => {
                let [thread, name, len] = &ecx.check_shim_sig(
                    shim_sig!(extern "C" fn(libc::pthread_t, *_, usize) -> i32),
                    (link_name, abi, args),
                )?;
                // FreeBSD's pthread_getname_np uses strlcpy, which truncates the resulting value,
                // but always adds a null terminator (except for zero-sized buffers).
                // https://github.com/freebsd/freebsd-src/blob/c2d93a803acef634bd0eede6673aeea59e90c277/lib/libthr/thread/thr_info.c#L119-L144
                let res = match ecx.pthread_getname_np(
                    Some(thread),
                    ecx.read_pointer(name)?,
                    ecx.read_scalar(len)?,
                    /* truncate */ true,
                )? {
                    ThreadNameResult::Ok => Scalar::from_u32(0),
                    // `NameTooLong` is possible when the buffer is zero sized,
                    ThreadNameResult::NameTooLong => Scalar::from_u32(0),
                };
                ecx.write_scalar(res, dest)?;
            }
            "pthread_getthreadid_np" => {
                let [] =
                    &ecx.check_shim_sig(shim_sig!(extern "C" fn() -> i32), (link_name, abi, args))?;
                let result = ecx.unix_gettid(link_name.as_str())?;
                ecx.write_scalar(result, dest)?;
            }

            "cpuset_getaffinity" => {
                // The "same" kind of api as `sched_getaffinity` but more fine grained control for FreeBSD specifically.
                let [level, which, id, set_size, mask] = &ecx.check_shim_sig(
                    shim_sig!(extern "C" fn(i32, i32, i64, usize, *_) -> i32),
                    (link_name, abi, args),
                )?;

                let level = ecx.read_scalar(level)?.to_i32()?;
                let which = ecx.read_scalar(which)?.to_i32()?;
                let id = ecx.read_scalar(id)?.to_i64()?;
                let set_size = ecx.read_target_usize(set_size)?; // measured in bytes
                let mask = ecx.read_pointer(mask)?;

                if ecx.machine.thread_cpu_affinity.is_none() {
                    throw_unsup_format!(
                        "`cpuset_getaffinity` is not supported on #![no_core] programs"
                    )
                }

                let _level_root = ecx.eval_libc_i32("CPU_LEVEL_ROOT");
                let _level_cpuset = ecx.eval_libc_i32("CPU_LEVEL_CPUSET");
                let level_which = ecx.eval_libc_i32("CPU_LEVEL_WHICH");

                let _which_tid = ecx.eval_libc_i32("CPU_WHICH_TID");
                let which_pid = ecx.eval_libc_i32("CPU_WHICH_PID");
                let _which_jail = ecx.eval_libc_i32("CPU_WHICH_JAIL");
                let _which_cpuset = ecx.eval_libc_i32("CPU_WHICH_CPUSET");
                let _which_irq = ecx.eval_libc_i32("CPU_WHICH_IRQ");

                // For sched_getaffinity, the current process is identified by -1.
                // TODO: Use gettid? I'm (LorrensP-2158466) not that familiar with this api .
                let id = match id {
                    -1 => ecx.active_thread(),
                    _ =>
                        throw_unsup_format!(
                            "`cpuset_getaffinity` is only supported with a pid of -1 (indicating the current thread)"
                        ),
                };

                // We only support CPU_LEVEL_WHICH and CPU_WHICH_PID for now.
                // This is the bare minimum to make the tests pass.
                if level != level_which || which != which_pid {
                    throw_unsup_format!(
                        "`cpuset_getaffinity` is only supported with `level` set to CPU_LEVEL_WHICH and `which` set to CPU_WHICH_PID."
                    );
                } else if let Some(cpuset) =
                    ecx.machine.thread_cpu_affinity.as_ref().unwrap().get(&id)
                {
                    // `cpusetsize` must be large enough to contain the entire CPU mask.
                    // FreeBSD only uses `cpusetsize` to verify that it's sufficient for the kernel's CPU mask.
                    // If it's too small, the syscall returns ERANGE.
                    // If it's large enough, copying the kernel mask to user space is safe, regardless of the actual size.
                    // See https://github.com/freebsd/freebsd-src/blob/909aa6781340f8c0b4ae01c6366bf1556ee2d1be/sys/kern/kern_cpuset.c#L1985
                    if set_size < u64::from(ecx.machine.num_cpus).div_ceil(8) {
                        ecx.set_errno_and_return_neg1(LibcError("ERANGE"), dest)?;
                    } else {
                        let cpuset = cpuset.clone();
                        let byte_count =
                            Ord::min(cpuset.as_slice().len(), set_size.try_into().unwrap());
                        ecx.write_bytes_ptr(mask, cpuset.as_slice()[..byte_count].iter().copied())?;
                        ecx.write_int(0, dest)?;
                    }
                } else {
                    // `id` is always that of the active thread, so this is currently unreachable.
                    unreachable!();
                }
            }

            // Synchronization primitives
            "_umtx_op" => {
                let [obj, op, val, uaddr, uaddr2] = &ecx.check_shim_sig(
                    shim_sig!(extern "C" fn(*_, i32, usize, *_, *_) -> i32),
                    (link_name, abi, args),
                )?;
                ecx._umtx_op(obj, op, val, uaddr, uaddr2, dest)?;
            }

            // Miscellaneous
            "__error" => {
                let [] =
                    &ecx.check_shim_sig(shim_sig!(extern "C" fn() -> *_), (link_name, abi, args))?;
                let errno_place = ecx.last_error_place()?;
                ecx.write_scalar(errno_place.to_ref(ecx).to_scalar(), dest)?;
            }
            "__xuname" => {
                // FreeBSD uses __xuname under the hood to implement uname, see:
                // https://github.com/freebsd/freebsd-src/blob/3542d60fb8042474f66fbf2d779ed8c5a80d0f78/sys/sys/utsname.h#L64
                // https://github.com/freebsd/freebsd-src/blob/3542d60fb8042474f66fbf2d779ed8c5a80d0f78/lib/libc/gen/uname.c#L44
                let [size, uname] = &ecx.check_shim_sig(
                    shim_sig!(extern "C" fn(i32, *libc::utsname) -> i32),
                    (link_name, abi, args),
                )?;
                let result = ecx.uname(uname, Some(size))?;
                ecx.write_scalar(result, dest)?;
            }

            // We only implement `sysctl` to support `std::env::current_exe` for now.
            "sysctl" => {
                // FIXME: This does not have a direct test (#3179).
                let [names, name_len, old_p, old_len_p, new_p, new_p_len] = ecx.check_shim_sig(
                    shim_sig!(extern "C" fn(*i32, u32, *_, *u32, *_, usize) -> i32),
                    (link_name, abi, args),
                )?;
                ecx.sysctl(names, name_len, old_p, old_len_p, new_p, new_p_len, dest)?;
            }

            // Incomplete shims that we "stub out" just to get std to work.
            // These shims are enabled only when the caller is in the standard library.
            "pthread_attr_get_np" if ecx.frame_in_std() => {
                let [_thread, attr] = &ecx.check_shim_sig(
                    shim_sig!(extern "C" fn(libc::pthread_t, *libc::pthread_attr_t) -> i32),
                    (link_name, abi, args),
                )?;
                // The caller will `pthread_attr_destroy` this, so it needs to be initialized.
                ecx.pthread_attr_init(attr, dest)?;
            }

            _ => return interp_ok(EmulateItemResult::NotSupported),
        }
        interp_ok(EmulateItemResult::NeedsReturn)
    }

    /// The  `sysctl()`  function  retrieves  system information and allows processes
    /// with appropriate privileges to get/set system  information
    /// The state is described using a ``Management Information Base'' (MIB)  style
    /// name, listed in `name`, which is a `name_len`length array of integers.
    ///
    /// Currently this shim only supports the name used by `std::env::current_exe`.
    fn sysctl(
        &mut self,
        names: OpTy<'tcx>, // C array (i.e., pointer) with `i32` elements
        name_len: OpTy<'tcx>,
        old_p: OpTy<'tcx>,
        old_len_p: OpTy<'tcx>,
        new_p: OpTy<'tcx>,
        new_p_len: OpTy<'tcx>,
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        let names = ecx.deref_pointer(&names)?;
        let name_len = ecx.read_scalar(&name_len)?.to_u32()?;

        let old_p = ecx.read_pointer(&old_p)?;
        let old_len_place = ecx.deref_pointer(&old_len_p)?;
        let old_len_p = old_len_place.ptr();

        let ctl_maxname = u32::try_from(ecx.eval_libc_i32("CTL_MAXNAME"))
            .expect("CTL_MAXNAME is always positive");
        let ctl_kern = ecx.eval_libc_i32("CTL_KERN");
        let kern_proc = ecx.eval_libc_i32("KERN_PROC");
        let kern_proc_path = ecx.eval_libc_i32("KERN_PROC_PATHNAME");

        // Reject if isolation is enabled.
        if let IsolatedOp::Reject(reject_with) = ecx.machine.isolated_op {
            ecx.reject_in_isolation("`sysctl`", reject_with)?;
            ecx.set_errno_and_return_neg1(ErrorKind::PermissionDenied, dest)?;
            return interp_ok(());
        }

        // Man page: If a new value is not to be set, newp should be set to NULL and
        // newlen set to 0
        // So we make sure the user never wants to update a name.
        if !ecx.ptr_is_null(ecx.read_pointer(&new_p)?)?
            || ecx.read_scalar(&new_p_len)?.to_target_isize(ecx)? != 0
        {
            throw_unsup_format!("`sysctl` does not support setting new values");
        }

        // Man page: If	the old value is not desired, oldp and oldlenp should be set to NULL.
        //
        // If either `old_p` or `old_len_p` are null, it depends (see below in this function):
        //    - old_p is null: `old_len_p` would be overwritten with the length of the current name
        //    - old_p_len is null: the buffer in `old_p` is considered empty and nothing is written
        //
        // Nothing to do for us here.
        if ecx.ptr_is_null(old_p)? && ecx.ptr_is_null(old_len_p)? {
            return interp_ok(());
        }

        // Man page [EINVAL]: The name array is less than two or greater than CTL_MAX-NAME.
        if name_len < 2 || name_len > ctl_maxname {
            ecx.set_errno_and_return_neg1(LibcError("EINVAL"), dest)?;
            return interp_ok(());
        }

        // Now we check that the name input is `CTL_KERN.KERN_PROC.KERN_PROC_PATHNAME.-1` to
        // support `current_exe`.

        let first_name = ecx.read_scalar(&ecx.project_c_array_field(&names, 0)?)?.to_i32()?;
        let second_name = ecx.read_scalar(&ecx.project_c_array_field(&names, 1)?)?.to_i32()?;

        if first_name != ctl_kern {
            throw_unsup_format!(
                "`sysctl` only accepts `CTL_KERN` as top-level name to support `std::env::current_exe`"
            )
        }
        if second_name != kern_proc {
            throw_unsup_format!(
                "`sysctl` only accepts `KERN_PROC` as a second-level name to support `std::env::current_exe`"
            );
        }
        // Man page: `CTL_KERN.KERN_PROC` does not support name lengths less than 4, return ENOTDIR.
        // [ENOTDIR]: The name array specifies an intermediate rather than a terminal name.
        if name_len < 4 {
            ecx.set_errno_and_return_neg1(LibcError("ENOTDIR"), dest)?;
            return interp_ok(());
        };

        let third_name = ecx.read_scalar(&ecx.project_c_array_field(&names, 2)?)?.to_i32()?;
        let last_name = ecx.read_scalar(&ecx.project_c_array_field(&names, 3)?)?.to_i32()?;

        if third_name != kern_proc_path {
            throw_unsup_format!(
                "`sysctl` only accepts `KERN_PROC_PATHNAME` as a third-level name to support `std::env::current_exe`"
            );
        }
        // We only support the current process due to `std::env::current_exe`.
        if last_name != -1 {
            throw_unsup_format!("`sysctl` only supports returning the current process' path");
        }

        let old_len = ecx.read_scalar(&old_len_place)?.to_u32()?;
        let old_len_u64 = u64::from(old_len); // we need both u32 and u64...
        match std::env::current_exe() {
            Ok(path) => {
                let path = path.as_path();
                let path_bytes = path.as_os_str().as_encoded_bytes();
                let path_name_len = u64::try_from(path_bytes.len().strict_add(1)).unwrap();

                if ecx.ptr_is_null(old_p)? {
                    // Man page: The size of the available data can be determined by calling
                    // sysctl() with the NULL argument for oldp.
                    ecx.write_int(path_name_len, &old_len_place)?;
                    ecx.write_int(0, dest)?
                } else {
                    if path_name_len <= old_len_u64 {
                        // The null-terminated path fits in the supplied buffer, write it completely.
                        let (path_written, _size_needed) =
                            ecx.write_path_to_c_str(path, old_p, old_len_u64)?;
                        assert!(
                            path_written,
                            "Only reason path can't be written if it is too large, which we explicitly checked."
                        );
                        ecx.write_int(0, dest)?
                    } else {
                        // Man page: If the amount of data available is greater than the
                        // size of the buffer supplied, the call supplies as much data as
                        // fits in the buffer provided and returns with the error
                        // code ENOMEM
                        ecx.write_bytes_ptr(old_p, path_bytes.iter().copied())?;
                        ecx.set_errno_and_return_neg1(LibcError("ENOMEM"), dest)?
                    }
                }
            }
            Err(err) => ecx.set_errno_and_return_neg1(err, dest)?,
        };
        interp_ok(())
    }
}
