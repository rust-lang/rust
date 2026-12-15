use rustc_middle::ty::TyCtxt;

use crate::shims::ShimTable;
use crate::*;

pub mod epoll;
pub mod sync;
pub mod syscall;
pub mod thread;

pub fn register_shims<'tcx>(_tcx: TyCtxt<'tcx>, _shims: &mut ShimTable<'tcx>) {}
