//@ revisions: local domain global
//@[local] compile-flags: -Zcoherence-mode=crate
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: conditional_impls.rs
//@ aux-build: empty_sibling.rs
//@[domain] check-pass
//@[global] check-pass

// Adding an empty crate to a coherence domain shouldn't make two previously
// disjoint impls overlap.
//
// FIXME: When we recheck the impls from outside the domain, we consider impls
// that an upstream crate *could* add.

extern crate conditional_impls;
extern crate empty_sibling;

fn main() {}

//[local]~? ERROR conflicting implementations of trait `ByTrait`
//[local]~? ERROR conflicting implementations of trait `ByType`
