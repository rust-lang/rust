pub mod foreign_items;

mod env;
mod fs;
mod handle;
mod sync;
mod thread;

use rustc_middle::ty::TyCtxt;

// All the Windows-specific extension traits
pub use self::env::{EvalContextExt as _, WindowsEnvVars};
pub use self::fs::EvalContextExt as _;
pub use self::handle::EvalContextExt as _;
pub use self::sync::EvalContextExt as _;
pub use self::thread::EvalContextExt as _;
use crate::shims::ShimTable;
use crate::*;

pub fn register_shims<'tcx>(tcx: TyCtxt<'tcx>, shims: &mut ShimTable<'tcx>) {
    // env.rs
    MiriInterpCx::register_GetEnvironmentVariableW(tcx, shims);
    MiriInterpCx::register_SetEnvironmentVariableW(tcx, shims);
    MiriInterpCx::register_GetEnvironmentStringsW(tcx, shims);
    MiriInterpCx::register_FreeEnvironmentStringsW(tcx, shims);
    MiriInterpCx::register_GetCurrentDirectoryW(tcx, shims);
    MiriInterpCx::register_SetCurrentDirectoryW(tcx, shims);
    MiriInterpCx::register_GetCurrentProcessId(tcx, shims);
    MiriInterpCx::register_GetUserProfileDirectoryW(tcx, shims);
    MiriInterpCx::register_GetTempPathW(tcx, shims);

    // fs.rs
    MiriInterpCx::register_CreateFileW(tcx, shims);
    MiriInterpCx::register_GetFileInformationByHandle(tcx, shims);
    MiriInterpCx::register_SetFileInformationByHandle(tcx, shims);
    MiriInterpCx::register_FlushFileBuffers(tcx, shims);
    MiriInterpCx::register_MoveFileExW(tcx, shims);
    MiriInterpCx::register_DeleteFileW(tcx, shims);
    MiriInterpCx::register_NtWriteFile(tcx, shims);
    MiriInterpCx::register_NtReadFile(tcx, shims);
    MiriInterpCx::register_SetFilePointerEx(tcx, shims);
    MiriInterpCx::register_GetFullPathNameW(tcx, shims);

    // thread.rs
    MiriInterpCx::register_SetThreadDescription(tcx, shims);
    MiriInterpCx::register_GetThreadDescription(tcx, shims);

    // sync.rs
    MiriInterpCx::register_WaitOnAddress(tcx, shims);
    MiriInterpCx::register_WakeByAddressSingle(tcx, shims);
    MiriInterpCx::register_WakeByAddressAll(tcx, shims);
}
