//@ revisions: local domain global
//@[local] compile-flags: -Zcoherence-mode=crate
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: domain_base.rs
//@[domain] run-pass
//@[global] run-pass

// This covers inherent impls on types in a different crate in a coherence domain.

extern crate domain_base;

use domain_base::DomainType;

impl DomainType {
    //[local]~^ ERROR cannot define inherent
    const C: u32 = 7;

    fn doubled(&self) -> u32 {
        self.here() * 2
    }

    fn make(v: u32) -> Self {
        DomainType(v)
    }
}

#[cfg(local)]
fn main() {}

#[cfg(not(local))]
fn main() {
    assert_eq!(DomainType(21).doubled(), 42);
    assert_eq!(DomainType::make(3).here(), 3);
    assert_eq!(DomainType::C, 7);
}
