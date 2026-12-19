//@ revisions: local domain global
//@[local] compile-flags: -Zcoherence-mode=crate
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: domain_base.rs
//@[domain] check-pass
//@[global] check-pass

// Typically, if an upstream crate can write an impl that would cause two impls
// in the current crate to overlap, then we do not allow those two local impls.
// However, if the upstream crate is in the same coherence domain, we do allow.

extern crate domain_base;

use domain_base::{DomainTrait, DomainType};

trait ByTrait {}
impl<T: DomainTrait> ByTrait for T {}
impl ByTrait for u8 {}
//[local]~^ ERROR conflicting implementations

trait ByType {}
impl<T: std::fmt::Display> ByType for T {}
impl ByType for DomainType {}
//[local]~^ ERROR conflicting implementations

fn main() {}
