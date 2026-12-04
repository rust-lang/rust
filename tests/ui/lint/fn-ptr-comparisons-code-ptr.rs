//@ check-pass
#![feature(fn_static)]

use std::ops::FnAddr;

fn main() {
    let f: fn() = || ();
    let g: fn() = f;

    let _ = f.as_ptr() == g.as_ptr();
    //~^ WARN function pointer comparisons do not produce meaningful results since their addresses are not guaranteed to be unique
}
