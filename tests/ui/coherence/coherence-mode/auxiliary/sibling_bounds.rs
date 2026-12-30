//@ revisions: local domain global
//@[local] compile-flags: -Zcoherence-mode=domain=g
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: domain_base.rs
//@ no-prefer-dynamic

#![crate_type = "rlib"]

extern crate domain_base;
use domain_base::{DomainTrait, DomainType};

impl DomainTrait for u8 {}

impl std::fmt::Display for DomainType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DomainType")
    }
}
