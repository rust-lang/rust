//@ compile-flags: -Zcoherence-mode=crate
//@ revisions: local domain global
//@[local] aux-build: domain_base.rs
//@[domain] aux-build: inherent_extension.rs
//@[global] aux-build: inherent_extension.rs
//@[domain] run-pass
//@[global] run-pass

// We should be able to use inherent impls from non-local crates in the same coherence domain.

extern crate domain_base;
#[cfg(not(local))]
extern crate inherent_extension;

fn main() {
    assert_eq!(domain_base::Key.existing(), 0);
    assert_eq!(domain_base::Key.added(), 1);
    //[local]~^ ERROR no method named `added`
    assert_eq!(domain_base::Generic(3u8).distinct(), 3);
    //[local]~^ ERROR no method named `distinct`
    assert_eq!(domain_base::Generic(4u16).distinct(), 4);
    //[local]~^ ERROR no method named `distinct`

    // Since u8 does not implement DomainTrait, only the concrete method applies.
    #[cfg(not(local))]
    assert_eq!(domain_base::Generic(3u8).conditional(), 1);
}
