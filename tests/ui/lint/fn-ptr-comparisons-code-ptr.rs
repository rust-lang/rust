//@ check-pass
#![feature(fn_static)]

use std::ops::FnAddr;

fn main() {
    let f: fn() = || ();
    let g: fn() = f;

    let _ = f.as_ptr() == g.as_ptr();
    //~^ WARN ambiguous wide pointer comparison, the comparison includes metadata which may not be expected
}
