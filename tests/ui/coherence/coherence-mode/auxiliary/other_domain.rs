//@ compile-flags: -Zcoherence-mode=domain=other
//@ no-prefer-dynamic

#![crate_type = "rlib"]

pub trait OtherDomainTrait {}
pub struct OtherDomainType;
