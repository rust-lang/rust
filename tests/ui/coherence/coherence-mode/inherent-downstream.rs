//@ compile-flags: -Zcoherence-mode=crate
//@ revisions: local domain global
//@ aux-build: domain_base.rs

// Without the extension crate, only methods from the defining crate are available.

extern crate domain_base;

fn main() {
    assert_eq!(domain_base::Key.existing(), 0);
    assert_eq!(domain_base::Key.added(), 1);
    //~^ ERROR no method named `added`
    assert_eq!(domain_base::Generic(3u8).distinct(), 3);
    //~^ ERROR no method named `distinct`
    assert_eq!(domain_base::Generic(4u16).distinct(), 4);
    //~^ ERROR no method named `distinct`
}
