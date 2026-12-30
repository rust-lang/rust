//@ revisions: domain global
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: domain_base.rs
//@ check-pass

// If we duplicate an inherent method from a crate in the same coherence domain,
// which may include the local crate itself, then we should allow this as long
// as we don't use the method.

extern crate domain_base;
use domain_base::Key;

impl Key {
    pub fn existing(&self) {}
    pub fn added(&self) {}
}

impl Key {
    pub fn added(&self) {}
}

fn main() {}
