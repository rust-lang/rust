//@ revisions: local domain global
//@[local] compile-flags: -Zcoherence-mode=crate
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: domain_base.rs

// We need to ensure that we don't allow overlap of upstream impls in the same coherence domain.

extern crate domain_base;

impl domain_base::Existing for u8 {}
//[local]~^ ERROR only traits defined
//[domain,global]~^^ ERROR conflicting implementations

fn main() {}
