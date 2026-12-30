//@ revisions: local domain global
//@[local] compile-flags: -Zcoherence-mode=crate
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: conditional_impls.rs
//@ aux-build: sibling_bounds.rs

// One crate in a coherence domain may write two impls that only overlap when a
// different crate in the coherence domain writes a separate impl. We do want to
// error on this *somewhere*.

extern crate conditional_impls;
extern crate domain_base;
extern crate sibling_bounds;

fn main() {
    fn by_trait<T: domain_base::DomainTrait>() {}
    fn by_type<T: std::fmt::Display>() {}
    by_trait::<u8>();
    by_type::<domain_base::DomainType>();
}

//~? ERROR conflicting implementations of trait `ByTrait`
//~? ERROR conflicting implementations of trait `ByType`
