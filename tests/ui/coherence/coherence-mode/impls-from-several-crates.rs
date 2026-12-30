//@ run-pass
//@ revisions: local domain global
//@[local] compile-flags: -Zcoherence-mode=crate
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: value_u8.rs
//@ aux-build: value_u16.rs

// We should be able to use impls from crates sharing a coherence domain with other crates.

extern crate value_u8;
extern crate value_u16;
extern crate domain_base;

use domain_base::Value;

fn main() {
    assert_eq!(1u8.f(), 1);
    assert_eq!(3u16.f(), 3);
}
