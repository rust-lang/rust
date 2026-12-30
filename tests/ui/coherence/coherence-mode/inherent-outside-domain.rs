//@ revisions: local domain global
//@[local] compile-flags: -Zcoherence-mode=crate
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: foreign.rs

// Regardless of whether or not the current crate has opted in to a coherence
// domain, if the foreign crate has not then we cannot write an inherent impl on
// a foreign type.

extern crate foreign;

use foreign::ForeignType;

impl ForeignType {
    //~^ ERROR cannot define inherent `impl` for a type outside of the crate where the type is defined
    fn added(&self) {}
}

fn main() {}
