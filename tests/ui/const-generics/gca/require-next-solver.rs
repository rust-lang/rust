//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@[next] check-pass
#![feature(gca_min_const_items)]
#![feature(gca_const_items)]
//[old]~^ ERROR next-solver
fn main() {}
