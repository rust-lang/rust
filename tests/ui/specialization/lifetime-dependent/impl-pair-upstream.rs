//@ revisions: lifetime combined foreign_trait missing ancestor
//@[combined] run-pass
//@[foreign_trait] run-pass
//@ aux-build: minimal_parent.rs
//@ compile-flags: -Znext-solver=globally

// Because we add `MaySpec` bounds to the parent impl, both the parent and child
// impls must be in the same crate.

#![feature(lifetime_dependent_specialization, where_clause_attrs)]
#![cfg_attr(any(combined, ancestor), feature(min_specialization))]
#![allow(incomplete_features)]

extern crate minimal_parent;
#[cfg(any(lifetime, combined, ancestor))]
use minimal_parent::Value;

// Only min_specialization can authorize specializing this upstream blanket impl.
#[cfg(any(lifetime, combined))]
struct Local;
// Specialized (base in minimal_parent)
#[cfg(any(lifetime, combined))]
impl Value for Local { fn value(self) -> u8 { 2 } }
//[lifetime]~^ ERROR lifetime-dependent specialization requires the parent and child impls to be in the same crate

#[cfg(any(foreign_trait, missing))]
mod local_impls {
    use std::marker::PhantomData;

    struct Wrapper<T>(bool, PhantomData<T>);
    trait Keep {}
    impl Keep for &'static u8 {}
    // Base
    impl<T> Default for Wrapper<T> {
        default fn default() -> Self { Wrapper(false, PhantomData) }
    }
    // Specialized
    impl<T: Keep> Default for Wrapper<T> {
        fn default() -> Self { Wrapper(true, PhantomData) }
    }

    fn forward<T>() -> bool where #[rustc_may_spec] T: Keep {
        Wrapper::<T>::default().0
    }

    #[cfg(missing)]
    fn missing<T>() -> Wrapper<T> {
        Default::default()
        //[missing]~^ ERROR type annotations needed
    }

    pub fn check() {
        assert!(forward::<&'static u8>());
        assert!(!forward::<u8>());
    }
}

#[cfg(ancestor)]
mod upstream_ancestor {
    use super::Value;

    struct Wrapper<T>(T);
    trait Keep {}
    impl Keep for &'static u8 {}

    impl<T> Value for Wrapper<T> { default fn value(self) -> u8 { 1 } }
    //[ancestor]~^ ERROR impl has child lifetime-dependent specialization
    impl<T: Keep> Value for Wrapper<T> { fn value(self) -> u8 { 2 } }
}

fn main() {
    #[cfg(any(lifetime, combined))]
    assert_eq!(Local.value(), 2);
    #[cfg(any(foreign_trait, missing))]
    local_impls::check();
}
