//@ revisions: next old
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[next] check-pass
//@[next] compile-flags: -Znext-solver=globally
//@[old] compile-flags: -Znext-solver=no
#![allow(incomplete_features)]
#![feature(lifetime_dependent_specialization)]
//[old]~^ ERROR `lifetime_dependent_specialization` requires -Znext-solver=globally

fn main() {}
