//@ revisions: bpass1 bfail2 bpass3
//@ compile-flags: -Z query-dep-graph -Z public-api-hash
//@ aux-build: dep.rs
//@ ignore-backends: gcc

// This tests that when we have two crates A and B, where A reexports an item from B,
// 1. changing the reexported item inside B changes the public hash of A
// 2. changing a another public item in B does not change the public hash of A

#![feature(rustc_attrs)]
#![crate_type = "bin"]
// FIXME bfail2 should be bpass2 (change it in the auxiliary files too)
// FIXME this should not fire, remove the error when public api hash is implemented
//[bfail2]~v ERROR expected dependency to be unchanged (green) but it was changed (red)
#![rustc_public_hash_unchanged(crate_name = "dep", cfg = "bfail2")]
#![rustc_public_hash_changed(crate_name = "dep", cfg = "bpass3")]

extern crate dep;

fn main() {
    dep::print();
}
