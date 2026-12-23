//@ revisions: local domain global
//@[local] compile-flags: -Zcoherence-mode=crate
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: blanket_key.rs

// Two separate upsteram crates could have impls that overlap only if the local
// crate (in the same coherence domain as one of the upstream crates), writes an
// impl that makes them overlap. We want to error on this.

extern crate blanket_impls;
extern crate blanket_key;

impl blanket_impls::Bound for blanket_key::Key {}
//[local,global]~^ ERROR only traits defined in the current crate

fn main() {}

//[domain]~? ERROR conflicting implementations of trait `Foo`
