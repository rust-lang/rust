//@ revisions: local domain global
//@[local] compile-flags: -Zcoherence-mode=crate
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: foreign.rs
//@ aux-build: other_domain.rs

// Regardless of whether or not the current crate has opted in to a coherence
// domain, if the foreign crate has not then we cannot extend coherence to the
// current crate.

extern crate foreign;
extern crate other_domain;

use foreign::{ForeignTrait, ForeignType};

impl ForeignTrait for ForeignType {}
//~^ ERROR only traits defined in the current crate can be implemented for types defined outside of the crate

impl ForeignTrait for other_domain::OtherDomainType {}
//~^ ERROR only traits defined in the current crate can be implemented for types defined outside of the crate

impl other_domain::OtherDomainTrait for ForeignType {}
//~^ ERROR only traits defined in the current crate can be implemented for types defined outside of the crate

fn main() {}
