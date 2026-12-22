//@ compile-flags: -Zcoherence-mode=domain=g
//@ aux-build: domain_base.rs
//@ no-prefer-dynamic

#![crate_type = "rlib"]

extern crate domain_base;

impl domain_base::Key {
    pub fn added(&self) {}
}

impl domain_base::DomainTrait for u8 {}
