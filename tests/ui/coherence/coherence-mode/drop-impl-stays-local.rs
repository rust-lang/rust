//@ revisions: local domain global
//@[local] compile-flags: -Zcoherence-mode=crate
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: domain_base.rs

// `Drop` impls cannot be written outside the current crate.

extern crate domain_base;

use domain_base::DomainType;

impl Drop for DomainType {
    //~^ ERROR the `Drop` trait may only be implemented for local structs, enums, and unions
    //[local]~^^ ERROR only traits defined
    fn drop(&mut self) {}
}

fn main() {}
