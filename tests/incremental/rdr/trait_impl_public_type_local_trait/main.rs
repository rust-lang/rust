//@ revisions: bpass1 bpass2 bfail3
//@ compile-flags: -Z query-dep-graph -Z public-api-hash
//@ aux-build: dep.rs
//@ ignore-backends: gcc

// Tests that adding an impl of local trait for a public type changes the public hash
// - adding a impl of a public trait to a public type changes the hash
// - adding a impl of a private trait to a public type does not change the hash

#![feature(rustc_attrs)]
#![crate_type = "bin"]
#![rustc_public_hash_changed(crate_name = "dep", cfg = "bpass2")]
// FIXME this should be bpass3
// FIXME the error below should be removed when public api hashing of trait impls is done
//[bfail3]~v ERROR expected dependency to be unchanged (green) but it was changed (red)
#![rustc_public_hash_unchanged(crate_name = "dep", cfg = "bfail3")]

extern crate dep;

fn main() {
    dep::anchor();
}
