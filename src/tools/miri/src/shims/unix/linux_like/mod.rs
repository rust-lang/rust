use rustc_middle::ty::TyCtxt;

use crate::shims::ShimTable;
use crate::shims::unix::linux_like::thread::EvalContextExt as _;
use crate::*;

pub mod epoll;
pub mod sync;
pub mod syscall;
pub mod thread;

pub fn register_shims<'tcx>(tcx: TyCtxt<'tcx>, shims: &mut ShimTable<'tcx>) {
    MiriInterpCx::register_gettid(tcx, shims);
    MiriInterpCx::register_prctl(tcx, shims);
    MiriInterpCx::register___cxa_thread_atexit_impl(tcx, shims);
}
