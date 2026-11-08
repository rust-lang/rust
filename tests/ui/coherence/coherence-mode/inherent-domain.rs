//@ revisions: local domain global
//@[local] compile-flags: -Zcoherence-mode=crate
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: domain_base.rs

// This covers inherent impls on types in a different crate in a coherence domain.

extern crate domain_base;

use domain_base::DomainType;

impl DomainType {
    //~^ ERROR cannot define inherent
    const C: u32 = 7;

    fn doubled(&self) -> u32 {
        self.here() * 2
    }

    fn make(v: u32) -> Self {
        DomainType(v)
    }
}

fn main() {}
