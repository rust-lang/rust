//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@[next] check-pass

#![feature(marker_trait_attr)]

#[marker]
trait Marker {}

impl Marker for &'_ () {} //[old]~ ERROR type annotations needed
impl Marker for &'_ () {} //[old]~ ERROR type annotations needed

fn main() {}
