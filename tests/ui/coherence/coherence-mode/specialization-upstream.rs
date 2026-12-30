//@ revisions: local domain global
//@[local] compile-flags: -Zcoherence-mode=crate
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: specialization_key.rs
//@[domain] run-pass
//@[global] run-pass

// Even if both `Value` impls are defined outside the coherence domain,
// two crates in the domain should agree on which impl applies to `Key`.

extern crate specialization_impls;
extern crate specialization_key;

use specialization_impls::{Marker, Value};
use specialization_key::Key;

impl Marker for Key {}
//[local]~^ ERROR only traits defined in the current crate

fn main() {
    // FIXME: Only the current crate sees `Key: Marker` and picks the specialized impl.
    assert_eq!(specialization_key::from_upstream(), 1);
    assert_eq!(Key::value(), 2);
}
