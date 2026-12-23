//@[library] check-pass
//@ revisions: local domain global library
//@[library] compile-flags: --crate-type=rlib
//@[local] compile-flags: -Zcoherence-mode=crate
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: value_u8.rs
//@ aux-build: conflicting_value_u8.rs

// When two upstream crates in the same coherence domain have overlapping impls,
// we do want to error *somewhere*.
// The rlib defers this check to the executable.

extern crate value_u8;
extern crate conflicting_value_u8;

fn main() {}

//[local,domain,global]~? ERROR conflicting implementations of trait `domain_base::Value` for type `u8`
