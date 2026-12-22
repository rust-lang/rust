//@ revisions: binary library
//@[library] compile-flags: --crate-type=rlib
//@ aux-build: inherent_extension.rs
//@ aux-build: inherent_sibling.rs
//@ check-pass

// If two upstream crates end up having overlapping inherent impl methods, then
// we want to error when they are *available* together (they don't even need to
// be used).

extern crate inherent_extension;
extern crate inherent_sibling;

fn main() {}
