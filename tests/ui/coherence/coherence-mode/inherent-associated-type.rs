//@ revisions: local domain global
//@[local] compile-flags: -Zcoherence-mode=crate
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: domain_base.rs

// If we can define an inherent associated type on a type from another crate
// in the same coherence domain, we should be able to use it.

#![feature(inherent_associated_types)]
#![allow(incomplete_features)]

extern crate domain_base;
use domain_base::Key;

impl Key {
    //[local]~^ ERROR cannot define inherent
    pub type Assoc = u8;
}

fn main() {
    // FIXME: Even in the same coherence domain, lookup only considers inherent
    // impls from the crate defining `Key`.
    let _: Key::Assoc = 0;
    //~^ ERROR ambiguous associated type
}
