use std::borrow::Cow;
use std::ffi::OsString;
use std::process::Command;
use std::sync::atomic;
use std::vec::Vec;

use crate::shims::files;
use crate::shims::os_str::{PathConversion, bytes_to_os_str};
use crate::*;

// FIXME: add support for file_actions
/// Represents the `posix_spawn_file_actions_t file_actions` argument passed to `posix_spawn`.
struct PosixSpawnFileActions {}

impl MetaObj for PosixSpawnFileActions {}

/// Returns the file actions data stored at the address that `file_actions_ptr` points to.
fn file_actions_get_data<'tcx, 'a>(
    ecx: &'a mut MiriInterpCx<'tcx>,
    file_actions_ptr: &OpTy<'tcx>,
) -> InterpResult<'tcx, &'a mut PosixSpawnFileActions>
where
    'tcx: 'a,
{
    let file_actions = ecx.deref_pointer(file_actions_ptr)?;
    ecx.get_or_insert_meta(&file_actions, |_ecx| {
        throw_ub_format!(
            "`posix_spawn_file_actions_t` has not been initialized or has been tampered with"
        )
    })
}

/// Represents the `posix_spawnattr_t attrp` argument passed to `posix_spawn`.
struct PosixSpawnAttr {
    flags: i16,
}

impl MetaObj for PosixSpawnAttr {}

/// Returns the spawn attribute data stored at the address that `attr_ptr` points to.
fn spawnattr_get_data<'tcx, 'a>(
    ecx: &'a mut MiriInterpCx<'tcx>,
    attr_ptr: &OpTy<'tcx>,
) -> InterpResult<'tcx, &'a mut PosixSpawnAttr>
where
    'tcx: 'a,
{
    let attr = ecx.deref_pointer(attr_ptr)?;
    ecx.get_or_insert_meta(&attr, |_ecx| {
        throw_ub_format!("`posix_spawnattr_t` has not been initialized or has been tampered with")
    })
}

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
    fn posix_spawn_file_actions_init(
        &mut self,
        file_actions_op: &OpTy<'tcx>,
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();
        let file_actions = ecx.deref_pointer(file_actions_op)?;
        if ecx.try_get_meta::<PosixSpawnFileActions>(file_actions.ptr()).is_ok() {
            throw_ub_format!("`posix_spawn_file_actions_t` has already been initialized");
        }
        ecx.insert_meta(&file_actions, Box::new(PosixSpawnFileActions {}))?;
        ecx.write_int(0, dest)
    }

    fn posix_spawn_file_actions_destroy(
        &mut self,
        file_actions_op: &OpTy<'tcx>,
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();
        let file_actions = ecx.deref_pointer(file_actions_op)?;
        ecx.remove_meta::<PosixSpawnFileActions>(&file_actions)?.ok_or_else(|| {
            err_ub_format!(
                "`posix_spawn_file_actions_t` has not been initialized or has been tampered with"
            )
        })?;
        ecx.write_int(0, dest)
    }

    fn posix_spawnattr_init(
        &mut self,
        attr_op: &OpTy<'tcx>,
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();
        let attr = ecx.deref_pointer(attr_op)?;
        if ecx.try_get_meta::<PosixSpawnAttr>(attr.ptr()).is_ok() {
            throw_ub_format!("`posix_spawnattr_t` has already been initialized");
        }
        ecx.insert_meta(&attr, Box::new(PosixSpawnAttr { flags: 0 }))?;
        ecx.write_int(0, dest)
    }

    fn posix_spawnattr_destroy(
        &mut self,
        attr_op: &OpTy<'tcx>,
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();
        let attr = ecx.deref_pointer(attr_op)?;
        ecx.remove_meta::<PosixSpawnAttr>(&attr)?.ok_or_else(|| {
            err_ub_format!("`posix_spawnattr_t` has not been initialized or has been tampered with")
        })?;
        ecx.write_int(0, dest)
    }

    fn posix_spawnattr_setflags(
        &mut self,
        attr_op: &OpTy<'tcx>,
        flags_op: &OpTy<'tcx>,
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();
        let flags = ecx.read_scalar(flags_op)?.to_i16()?;

        // We only support the flags that a simple `std::process::Command::spawn` sets.
        let supported_flags = ecx.eval_libc_int::<i32>("POSIX_SPAWN_SETSIGDEF");
        if i32::from(flags) & !supported_flags != 0 {
            throw_unsup_format!(
                "posix_spawnattr_setflags: only `POSIX_SPAWN_SETSIGDEF` flag is supported"
            );
        }

        let attr = spawnattr_get_data(ecx, attr_op)?;
        attr.flags = flags;
        ecx.write_int(0, dest)
    }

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
        let argv = ecx.read_pointer(argv)?;
        let envp = ecx.read_pointer(envp)?;

        // FIXME: add support for file_actions.
        if !ecx.ptr_is_null(ecx.read_pointer(file_actions)?)? {
            let PosixSpawnFileActions {} = file_actions_get_data(ecx, file_actions)?;
        }
        if !ecx.ptr_is_null(ecx.read_pointer(attrp)?)? {
            let &mut PosixSpawnAttr { flags } = spawnattr_get_data(ecx, attrp)?;

            // Only flag `POSIX_SPAWN_SETSIGDEF` is required by a simple `std::process::Command::spawn`.
            // In Miri, signal actions are always at their default, so we can ignore that flag.
            // The flag has already been validated in posix_spawnattr_setflags so
            // we can just ignore it here.
            let _unused = flags;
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

        // The child will not inherit any FDs -- many FDs are entirely virtual, and all the "real"
        // ones are marked CLOEXEC by the Rust standard library that we use on the host side.
        // The child will also always get the native stdin/stdout/stderr.
        // Determine whether that is correct, and emit a warning if not.
        if ecx.machine.fds.get(0).is_none_or(|fd| fd.downcast::<files::Stdin>().is_none())
            || ecx.machine.fds.get(1).is_none_or(|fd| fd.downcast::<files::Stdout>().is_none())
            || ecx.machine.fds.get(2).is_none_or(|fd| fd.downcast::<files::Stderr>().is_none())
        {
            static DEDUP: atomic::AtomicBool = atomic::AtomicBool::new(false);
            if !DEDUP.swap(true, atomic::Ordering::Relaxed) {
                ecx.emit_diagnostic(NonHaltingDiagnostic::ChangedStdFdIgnored);
            }
        }
        for (&fd_num, (fd_ref, fd_flags)) in ecx.machine.fds.iter() {
            if fd_num > 2 && !fd_flags.is_cloexec {
                static DEDUP: atomic::AtomicBool = atomic::AtomicBool::new(false);
                if !DEDUP.swap(true, atomic::Ordering::Relaxed) {
                    ecx.emit_diagnostic(NonHaltingDiagnostic::NonCloexecIgnored {
                        fd_num,
                        fd_kind: fd_ref.name(),
                    });
                }
            }
        }

        let path_host = ecx.convert_path(Cow::Borrowed(path), PathConversion::TargetToHost);
        // Create Command
        // `spawnp` is supposed to look up the binary in the PATH environment variable if
        // `path` does not contain a directory separator. That matches what `Command` does,
        // so we can just forward `path`.
        let mut command = Command::new(&*path_host);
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
