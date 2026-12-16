#![feature(fn_static)]
use std::ffi::c_void;
use std::ops::FnAddr;

fn main() {
    fn f(_: *const u8) {}

    let g = unsafe { std::mem::transmute::<fn(*const u8), fn(*const i32)>(f) };

    g(&42 as *const _);

    issue_miri_5759();
}

/// Regression test for https://github.com/rust-lang/miri/issues/5759
fn issue_miri_5759() {
    let f: unsafe extern "C" fn(*mut c_void) = unsafe { std::mem::transmute(-1_isize) };
    let _x = f.as_ptr();
}
