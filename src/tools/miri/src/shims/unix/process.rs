use std::borrow::Cow;
use std::ffi::OsString;
use std::process::Command;
use std::vec::Vec;

use crate::shims::os_str::{PathConversion, bytes_to_os_str};
use crate::*;

impl<'tcx> EvalContextExtPrivate<'tcx> for crate::MiriInterpCx<'tcx> {}
trait EvalContextExtPrivate<'tcx>: crate::MiriInterpCxExt<'tcx> {
    /// Read a null-terminated array of pointers to C strings.
    fn read_c_str_array(&self, array: Pointer) -> InterpResult<'tcx, Vec<OsString>> {
        let ecx = self.eval_context_ref();
        let mut strings = Vec::new();

        if ecx.ptr_is_null(array)? {
            return interp_ok(strings);
        }

        let el_layout = ecx.machine.layouts.unit_ptr_const;
        let el_first = ecx.ptr_to_mplace(array, el_layout);

        for idx in 0u64.. {
            let el_place = ecx.project_c_array_field(&el_first, idx)?;
            let str_ptr = ecx.read_pointer(&el_place)?;

            if ecx.ptr_is_null(str_ptr)? {
                break;
            }

            let str = ecx.read_os_str_from_c_str(str_ptr)?;
            strings.push(str.to_owned());
        }

        interp_ok(strings)
    }

    /// Read a null-terminated array of pointers to C strings.
    /// The strings should consist of key and value pairs, separated by a '='.
    /// The strings are read and split into key and value pairs.
    fn read_envp(&self, envp: Pointer) -> InterpResult<'tcx, Vec<(OsString, OsString)>> {
        let ecx = self.eval_context_ref();
        let mut envps = Vec::new();

        let envp_strings = ecx.read_c_str_array(envp)?;

        for osstr in envp_strings {
            let bytes = osstr.as_encoded_bytes();
            let Some(eq) = bytes.iter().position(|&b| b == b'=') else {
                throw_unsup_format!(
                    "posix_spawn: only environment variables of the form `key=value` are supported"
                );
            };
            let (k, v) = (&bytes[..eq], &bytes[eq.strict_add(1)..]);
            let k = bytes_to_os_str(k)?;
            let v = bytes_to_os_str(v)?;
            envps.push((k.to_owned(), v.to_owned()));
        }

        interp_ok(envps)
    }
}

impl<'tcx> EvalContextExt<'tcx> for crate::MiriInterpCx<'tcx> {}
pub trait EvalContextExt<'tcx>: crate::MiriInterpCxExt<'tcx> {
    fn posix_spawnp(
        &mut self,
        pid: &OpTy<'tcx>,
        path: &OpTy<'tcx>,
        file_actions: &OpTy<'tcx>,
        attrp: &OpTy<'tcx>,
        argv: &OpTy<'tcx>,
        envp: &OpTy<'tcx>,
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        // Read Arguments
        let pid_place = ecx.deref_pointer(pid)?;
        let path = ecx.read_pointer(path)?;
        let file_actions = ecx.read_pointer(file_actions)?;
        let attrp = ecx.read_pointer(attrp)?;
        let argv = ecx.read_pointer(argv)?;
        let envp = ecx.read_pointer(envp)?;

        // validate arguments
        if !ecx.ptr_is_null(file_actions)? || !ecx.ptr_is_null(attrp)? {
            throw_unsup_format!(
                "posix_spawn is only supported with file_actions and attrp set to NULL"
            );
        }

        // Read Strings: path, argv, envp
        let path = ecx.read_os_str_from_c_str(path)?;
        let argv = ecx.read_c_str_array(argv)?;
        let envp = ecx.read_envp(envp)?;

        // Reject: if isolation enabled
        if let IsolatedOp::Reject(reject_with) = ecx.machine.isolated_op {
            ecx.reject_in_isolation("posix_spawn", reject_with)?;
            return ecx.write_scalar(ecx.eval_libc("EPERM"), dest);
        }

        // Windows host spawns process without using `posix_spawn`,
        // which returns a different error (EINVAL) than `posix_spawn` whever path is empty.
        if path.is_empty() {
            return ecx.write_scalar(ecx.eval_libc("ENOENT"), dest);
        }

        let path_host = ecx.convert_path(Cow::Borrowed(path), PathConversion::TargetToHost);
        // Create Command
        // `spawnp` is supposed to look up the binary in the PATH environment variable if
        // `path` does not contain a directory separator. That matches what `Command` does,
        // so we can just forward `path`.
        let mut command = Command::new(&*path_host);
        // FIXME: file descriptor modifications done in Miri's environment are not seen by the spawned process
        let Some((arg0, args)) = argv.split_first() else {
            // POSIX does not say what happens here... and it's not worth the effort to find out.
            throw_unsup_format!("posix_spawn: empty argv is not supported")
        };
        cfg_select! {
            unix => {
                use std::os::unix::process::CommandExt;
                command.arg0(arg0);
            }
            _ => {
                // if arg0 is unconventional, then warn that arg0 is ignored
                if *arg0 != *path {
                    use std::sync::atomic;
                    static DEDUP: atomic::AtomicBool = atomic::AtomicBool::new(false);
                    if !DEDUP.swap(true, atomic::Ordering::Relaxed) {
                        ecx.emit_diagnostic(NonHaltingDiagnostic::ProcessArg0Ignored);
                    }
                }
            }
        }
        command.args(args);
        command.envs(envp.iter().map(|(k, v)| (k, v)));

        // Spawn
        let child = match command.spawn() {
            Ok(child) => child,
            Err(err) => {
                return ecx.write_scalar(ecx.io_error_to_errnum(err)?, dest);
            }
        };

        // Write pid
        if !ecx.ptr_is_null(pid_place.ptr())? {
            ecx.write_int(child.id().cast_signed(), &pid_place)?;
        }

        ecx.write_int(0, dest)
    }
}
