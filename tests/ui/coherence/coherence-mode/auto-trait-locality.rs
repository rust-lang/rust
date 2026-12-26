//@ revisions: local domain global
//@[local] compile-flags: -Zcoherence-mode=crate
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: domain_base.rs

// Auto traits are a little special in coherence. Even with expanded coherence
// domains, we can't currently allow impls outside the local (upstream) crate.

#![feature(negative_impls)]

extern crate domain_base;

impl !domain_base::Auto for domain_base::Key {}
//[local]~^ ERROR only traits defined
//[domain,global]~^^ ERROR cross-crate traits with a default impl

struct Local;
impl !domain_base::Auto for Local {}

fn main() {}
