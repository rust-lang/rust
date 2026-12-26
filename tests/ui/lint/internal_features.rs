#![forbid(internal_features)]
// Lang and lib internal features.
#![feature(intrinsics)]
//~^ ERROR: the feature `intrinsics` is internal
#![feature(panic_internals)]
//~^ ERROR: the feature `panic_internals` is internal
#![feature(core_intrinsics)]
//~^ ERROR: the feature `core_intrinsics` is internal
#![feature(pattern_types)]
//~^ ERROR: the feature `pattern_types` is internal
#![feature(internal_output_capture)]
//~^ ERROR: the feature `internal_output_capture` is internal

#[rustc_intrinsic]
unsafe fn copy_nonoverlapping<T>(src: *const T, dst: *mut T, count: usize);

fn main() {}
