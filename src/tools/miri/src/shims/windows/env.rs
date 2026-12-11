use std::env;
use std::ffi::{OsStr, OsString};
use std::io::ErrorKind;

use rustc_data_structures::fx::FxHashMap;
use rustc_target::spec::Os;

use self::helpers::windows_check_buffer_size;
use crate::*;

#[derive(Default)]
pub struct WindowsEnvVars {
    /// Stores the environment variables.
    map: FxHashMap<OsString, OsString>,
}

impl VisitProvenance for WindowsEnvVars {
    fn visit_provenance(&self, _visit: &mut VisitWith<'_>) {
        let WindowsEnvVars { map: _ } = self;
    }
}

impl WindowsEnvVars {
    pub(crate) fn new<'tcx>(
        _ecx: &mut InterpCx<'tcx, MiriMachine<'tcx>>,
        env_vars: FxHashMap<OsString, OsString>,
    ) -> InterpResult<'tcx, Self> {
        interp_ok(Self { map: env_vars })
    }

    /// Implementation detail for [`InterpCx::get_env_var`].
    pub(crate) fn get<'tcx>(&self, name: &OsStr) -> InterpResult<'tcx, Option<OsString>> {
        interp_ok(self.map.get(name).cloned())
    }
}

impl<'tcx> EvalContextExt<'tcx> for crate::MiriInterpCx<'tcx> {}
pub trait EvalContextExt<'tcx>: crate::MiriInterpCxExt<'tcx> {
    #[allow(non_snake_case)]
    fn GetEnvironmentVariableW(
        &mut self,
        name_op: &OpTy<'tcx>, // LPCWSTR
        buf_op: &OpTy<'tcx>,  // LPWSTR
        size_op: &OpTy<'tcx>, // DWORD
    ) -> InterpResult<'tcx, Scalar> {
        // ^ Returns DWORD (u32 on Windows)

        let ecx = self.eval_context_mut();
        ecx.assert_target_os(Os::Windows, "GetEnvironmentVariableW");

        let name_ptr = ecx.read_pointer(name_op)?;
        let buf_ptr = ecx.read_pointer(buf_op)?;
        let buf_size = ecx.read_scalar(size_op)?.to_u32()?; // in characters

        let name = ecx.read_os_str_from_wide_str(name_ptr)?;
        interp_ok(match ecx.machine.env_vars.windows().map.get(&name).cloned() {
            Some(val) => {
                // Windows docs say that the buffer contents are undefined if the data does not fit.
                // We just leave them unchanged. Native Windows apparently puts a 0 at index 0.
                Scalar::from_u32(windows_check_buffer_size(ecx.write_os_str_to_wide_str(
                    &val,
                    buf_ptr,
                    buf_size.into(),
                )?))
                // This can in fact return 0. It is up to the caller to set last_error to 0
                // beforehand and check it afterwards to exclude that case.
            }
            None => {
                let envvar_not_found = ecx.eval_windows("c", "ERROR_ENVVAR_NOT_FOUND");
                ecx.set_last_error(envvar_not_found)?;
                Scalar::from_u32(0) // return zero upon failure
            }
        })
    }

    #[allow(non_snake_case)]
    fn GetEnvironmentStringsW(&mut self) -> InterpResult<'tcx, Pointer> {
        let ecx = self.eval_context_mut();
        ecx.assert_target_os(Os::Windows, "GetEnvironmentStringsW");

        // Info on layout of environment blocks in Windows:
        // https://docs.microsoft.com/en-us/windows/win32/procthread/environment-variables
        let mut env_vars = std::ffi::OsString::new();
        for (name, value) in ecx.machine.env_vars.windows().map.iter() {
            env_vars.push(name);
            env_vars.push("=");
            env_vars.push(value);
            env_vars.push("\0");
        }
        // Allocate environment block & Store environment variables to environment block.
        // Final null terminator(block terminator) is added by `alloc_os_str_to_wide_str`.
        let envblock_ptr =
            ecx.alloc_os_str_as_wide_str(&env_vars, MiriMemoryKind::Runtime.into())?;
        // If the function succeeds, the return value is a pointer to the environment block of the current process.
        interp_ok(envblock_ptr)
    }

    #[allow(non_snake_case)]
    fn FreeEnvironmentStringsW(&mut self, env_block_op: &OpTy<'tcx>) -> InterpResult<'tcx, Scalar> {
        let ecx = self.eval_context_mut();
        ecx.assert_target_os(Os::Windows, "FreeEnvironmentStringsW");

        let env_block_ptr = ecx.read_pointer(env_block_op)?;
        ecx.deallocate_ptr(env_block_ptr, None, MiriMemoryKind::Runtime.into())?;
        // If the function succeeds, the return value is nonzero.
        interp_ok(Scalar::from_i32(1))
    }

    #[allow(non_snake_case)]
    fn SetEnvironmentVariableW(
        &mut self,
        name_op: &OpTy<'tcx>,  // LPCWSTR
        value_op: &OpTy<'tcx>, // LPCWSTR
    ) -> InterpResult<'tcx, Scalar> {
        let ecx = self.eval_context_mut();
        ecx.assert_target_os(Os::Windows, "SetEnvironmentVariableW");

        let name_ptr = ecx.read_pointer(name_op)?;
        let value_ptr = ecx.read_pointer(value_op)?;

        if ecx.ptr_is_null(name_ptr)? {
            // ERROR CODE is not clearly explained in docs.. For now, throw UB instead.
            throw_ub_format!("pointer to environment variable name is NULL");
        }

        let name = ecx.read_os_str_from_wide_str(name_ptr)?;
        if name.is_empty() {
            throw_unsup_format!("environment variable name is an empty string");
        } else if name.to_string_lossy().contains('=') {
            throw_unsup_format!("environment variable name contains '='");
        } else if ecx.ptr_is_null(value_ptr)? {
            // Delete environment variable `{name}` if it exists.
            ecx.machine.env_vars.windows_mut().map.remove(&name);
            interp_ok(ecx.eval_windows("c", "TRUE"))
        } else {
            let value = ecx.read_os_str_from_wide_str(value_ptr)?;
            ecx.machine.env_vars.windows_mut().map.insert(name, value);
            interp_ok(ecx.eval_windows("c", "TRUE"))
        }
    }

    #[allow(non_snake_case)]
    fn GetCurrentDirectoryW(
        &mut self,
        size_op: &OpTy<'tcx>, // DWORD
        buf_op: &OpTy<'tcx>,  // LPTSTR
    ) -> InterpResult<'tcx, Scalar> {
        let ecx = self.eval_context_mut();
        ecx.assert_target_os(Os::Windows, "GetCurrentDirectoryW");

        let size = u64::from(ecx.read_scalar(size_op)?.to_u32()?);
        let buf = ecx.read_pointer(buf_op)?;

        if let IsolatedOp::Reject(reject_with) = ecx.machine.isolated_op {
            ecx.reject_in_isolation("`GetCurrentDirectoryW`", reject_with)?;
            ecx.set_last_error(ErrorKind::PermissionDenied)?;
            return interp_ok(Scalar::from_u32(0));
        }

        // If we cannot get the current directory, we return 0
        match env::current_dir() {
            Ok(cwd) => {
                // This can in fact return 0. It is up to the caller to set last_error to 0
                // beforehand and check it afterwards to exclude that case.
                return interp_ok(Scalar::from_u32(windows_check_buffer_size(
                    ecx.write_path_to_wide_str(&cwd, buf, size)?,
                )));
            }
            Err(e) => ecx.set_last_error(e)?,
        }
        interp_ok(Scalar::from_u32(0))
    }

    #[allow(non_snake_case)]
    fn SetCurrentDirectoryW(
        &mut self,
        path_op: &OpTy<'tcx>, // LPCTSTR
    ) -> InterpResult<'tcx, Scalar> {
        // ^ Returns BOOL (i32 on Windows)

        let ecx = self.eval_context_mut();
        ecx.assert_target_os(Os::Windows, "SetCurrentDirectoryW");

        let path = ecx.read_path_from_wide_str(ecx.read_pointer(path_op)?)?;

        if let IsolatedOp::Reject(reject_with) = ecx.machine.isolated_op {
            ecx.reject_in_isolation("`SetCurrentDirectoryW`", reject_with)?;
            ecx.set_last_error(ErrorKind::PermissionDenied)?;

            return interp_ok(ecx.eval_windows("c", "FALSE"));
        }

        match env::set_current_dir(path) {
            Ok(()) => interp_ok(ecx.eval_windows("c", "TRUE")),
            Err(e) => {
                ecx.set_last_error(e)?;
                interp_ok(ecx.eval_windows("c", "FALSE"))
            }
        }
    }

    #[allow(non_snake_case)]
    fn GetCurrentProcessId(&self) -> InterpResult<'tcx, Scalar> {
        let ecx = self.eval_context_ref();
        ecx.assert_target_os(Os::Windows, "GetCurrentProcessId");

        interp_ok(Scalar::from_u32(ecx.get_pid()))
    }

    #[allow(non_snake_case)]
    fn GetUserProfileDirectoryW(
        &mut self,
        token: &OpTy<'tcx>, // HANDLE
        buf: &OpTy<'tcx>,   // LPWSTR
        size: &OpTy<'tcx>,  // LPDWORD
    ) -> InterpResult<'tcx, Scalar> // returns BOOL
    {
        let ecx = self.eval_context_mut();
        ecx.assert_target_os(Os::Windows, "GetUserProfileDirectoryW");
        ecx.check_no_isolation("`GetUserProfileDirectoryW`")?;

        let token = ecx.read_target_isize(token)?;
        let buf = ecx.read_pointer(buf)?;
        let size = ecx.deref_pointer(size)?;

        if token != -4 {
            throw_unsup_format!(
                "GetUserProfileDirectoryW: only CURRENT_PROCESS_TOKEN is supported"
            );
        }

        // See <https://learn.microsoft.com/en-us/windows/win32/api/userenv/nf-userenv-getuserprofiledirectoryw> for docs.
        interp_ok(match directories::UserDirs::new() {
            Some(dirs) => {
                let home = dirs.home_dir();
                let size_avail = if ecx.ptr_is_null(buf)? {
                    0 // if the buf pointer is null, we can't write to it; `size` will be updated to the required length
                } else {
                    ecx.read_scalar(&size)?.to_u32()?
                };
                // Of course we cannot use `windows_check_buffer_size` here since this uses
                // a different method for dealing with a too-small buffer than the other functions...
                let (success, len) = ecx.write_path_to_wide_str(home, buf, size_avail.into())?;
                // As per <https://github.com/MicrosoftDocs/sdk-api/pull/1810>, the size is always
                // written, not just on failure.
                ecx.write_scalar(Scalar::from_u32(len.try_into().unwrap()), &size)?;
                if success {
                    Scalar::from_i32(1) // return TRUE
                } else {
                    ecx.set_last_error(ecx.eval_windows("c", "ERROR_INSUFFICIENT_BUFFER"))?;
                    Scalar::from_i32(0) // return FALSE
                }
            }
            None => {
                // We have to pick some error code.
                ecx.set_last_error(ecx.eval_windows("c", "ERROR_BAD_USER_PROFILE"))?;
                Scalar::from_i32(0) // return FALSE
            }
        })
    }

    #[allow(non_snake_case)]
    fn GetTempPathW(
        &mut self,
        buflen: &OpTy<'tcx>, // DWORD
        buf: &OpTy<'tcx>,    // LPWSTR
    ) -> InterpResult<'tcx, Scalar> // returns DWORD
    {
        let ecx = self.eval_context_mut();
        ecx.assert_target_os(Os::Windows, "GetTempPathW");
        ecx.check_no_isolation("`GetTempPathW`")?;

        let buflen = ecx.read_scalar(buflen)?.to_u32()?;
        let buf = ecx.read_pointer(buf)?;

        let temp_dir = env::temp_dir();

        return interp_ok(Scalar::from_u32(windows_check_buffer_size(
            ecx.write_path_to_wide_str(&temp_dir, buf, buflen.into())?,
        )));
    }
}
