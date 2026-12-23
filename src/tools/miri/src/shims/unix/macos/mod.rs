use rustc_middle::ty::TyCtxt;

use crate::shims::ShimTable;
use crate::shims::unix::macos::sync::EvalContextExt as _;
use crate::*;

pub mod foreign_items;
pub mod sync;

pub fn register_shims<'tcx>(tcx: TyCtxt<'tcx>, shims: &mut ShimTable<'tcx>) {
    MiriInterpCx::register_os_sync_wait_on_address(tcx, shims);
    MiriInterpCx::register_os_sync_wait_on_address_with_deadline(tcx, shims);
    MiriInterpCx::register_os_sync_wait_on_address_with_timeout(tcx, shims);
    MiriInterpCx::register_os_sync_wake_by_address_any(tcx, shims);
    MiriInterpCx::register_os_sync_wake_by_address_all(tcx, shims);
}
