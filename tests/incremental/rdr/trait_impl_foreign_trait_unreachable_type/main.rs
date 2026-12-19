//@ revisions: bpass1 bfail2
//@ compile-flags: -Z query-dep-graph -Z public-api-hash
//@ aux-build: dep.rs
//@ ignore-backends: gcc
//@ should-fail

// Adding an impl of a foreign trait to an unreachable local type should not change the
// public hash: downstream crates cannot name the type, so they can never observe the impl.

#![feature(rustc_attrs)]
#![crate_type = "bin"]
// FIXME this should be bpass2
// FIXME: this does not work yet. Currently an impl of a foreign trait is always included in the
// public hash a downstream crate could import the trait from its defining crate, so the trait
// itself is reachable. What is missing is gating on the implementing type being reachable.
#![rustc_public_hash_unchanged(crate_name = "dep", cfg = "cpass2")]

extern crate dep;

fn main() {
    dep::anchor();
}
