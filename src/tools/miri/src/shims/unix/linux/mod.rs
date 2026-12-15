use rustc_middle::ty::TyCtxt;

use crate::shims::ShimTable;
use crate::*;

pub mod foreign_items;
pub mod mem;

pub fn register_shims<'tcx>(_tcx: TyCtxt<'tcx>, _shims: &mut ShimTable<'tcx>) {}
