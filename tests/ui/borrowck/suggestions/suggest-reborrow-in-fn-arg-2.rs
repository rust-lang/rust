//@ run-rustfix
// Issue #85161.
#![allow(unused)]
fn foo(a: &mut i32) {
    auto_reborrow(a); // works
    auto_reborrow(a); // works

    no_reborrow(a); // works
    no_reborrow(a); //~ ERROR: use of moved value
}

fn auto_reborrow(_: &mut i32) {}

fn no_reborrow(_: impl std::fmt::Debug) {}

fn main() {}
