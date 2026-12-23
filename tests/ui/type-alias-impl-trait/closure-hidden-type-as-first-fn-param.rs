//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[current] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ build-pass
//
// Regression test for https://github.com/rust-lang/rust/issues/166486

#![feature(type_alias_impl_trait)]

pub type Diff = impl Fn(usize) -> usize;

#[define_opaque(Diff)]
pub fn add(n: Diff) -> Diff {
    let two = [1, 1];
    move |x: usize| &two[1] as *const _ as usize
}

fn main() {}
