//@ revisions: local domain global
//@[local] compile-flags: -Zcoherence-mode=crate
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: domain_base.rs
//@[domain] check-pass
//@[global] check-pass

// We should be able to implement a trait for a foreign type in the same coherence domain.

extern crate domain_base;

use domain_base::{DomainTrait, DomainType};

struct Local;

// The trait comes from the dependency.
impl DomainTrait for Vec<u32> {}
//[local]~^ ERROR only traits defined

// The self type comes from the dependency.
impl std::fmt::Debug for DomainType {
//[local]~^ ERROR only traits defined
    fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        Ok(())
    }
}

// Both come from the dependency.
impl DomainTrait for DomainType {}
//[local]~^ ERROR only traits defined

impl<T> DomainTrait for (T,) {}
//[local]~^ ERROR only traits defined

impl DomainTrait for Local {}

fn main() {}
