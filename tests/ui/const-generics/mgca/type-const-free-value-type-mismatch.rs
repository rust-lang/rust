#![feature(gca_min_const_items)]

//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[current] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ compile-flags: -Zvalidate-mir

use std::gca;

const N: usize = gca!("this isn't a usize");
//~^ ERROR the constant `"this isn't a usize"` is not of type `usize`

fn f() -> [u8; const { N }] {}

fn main() {}
