//@ revisions: cpass1 cpass2 cpass3 bpass4 bfail5 bfail6
//@ compile-flags: -Z query-dep-graph -Z public-api-hash
//@ aux-build: dep.rs
//@ ignore-backends: gcc

// tests that the `rustc_public_hash_changed` and `rustc_public_hash_unchanged` attributes can fire

#![feature(rustc_attrs)]
#![crate_type = "bin"]
#![rustc_public_hash_unchanged(crate_name = "dep", cfg = "cpass2")]
#![rustc_public_hash_changed(crate_name = "dep", cfg = "cpass3")]
#![rustc_public_hash_changed(crate_name = "dep", cfg = "bfail5")]
//[bfail5]~^ ERROR expected dependency to have changed (red) but it was unchanged (green)
#![rustc_public_hash_unchanged(crate_name = "dep", cfg = "bfail6")]
//[bfail6]~^ ERROR expected dependency to be unchanged (green) but it was changed (red)

extern crate dep;

fn main() {
    dep::generic::<u32>(1);
}
