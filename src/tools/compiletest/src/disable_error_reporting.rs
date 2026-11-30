/// Disables the Windows error-reporting UI, both for compiletest itself, and
/// (more importantly) for all subprocesses.
///
/// This is a process-wide setting, so it should be configured early.
pub(crate) fn disable_error_reporting() {
    #[cfg(windows)]
    {
        use windows::Win32::System::Diagnostics::Debug::{
            GetErrorMode, SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX, SetErrorMode,
            THREAD_ERROR_MODE,
        };

        // Tell Windows to not show any UI on errors (such as terminating abnormally). This is important
        // for running tests, since some of them use abnormal termination by design. This mode is
        // inherited by all child processes.
        //
        // Note that `run-make` tests require `SEM_FAILCRITICALERRORS` in addition to suppress Windows
        // Error Reporting (WER) error dialogues that come from "critical failures" such as missing
        // DLLs.
        //
        // See <https://github.com/rust-lang/rust/issues/132092> and
        // <https://learn.microsoft.com/en-us/windows/win32/api/errhandlingapi/nf-errhandlingapi-seterrormode>
        unsafe {
            // read inherited flags
            let old_mode = THREAD_ERROR_MODE(GetErrorMode());
            SetErrorMode(old_mode | SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
        }
    }
}
