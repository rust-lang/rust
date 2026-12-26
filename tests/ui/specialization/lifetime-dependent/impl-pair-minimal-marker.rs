//@ revisions: lifetime combined lifetime_fail combined_fail
//@[lifetime] run-pass
//@[combined] run-pass
//@ compile-flags: -Znext-solver=globally

// We allow using `min_specialization` together with `lifetime_dependent_specialization`,
// and when the an added bound fits the always-applicable rule (or opts-out), we
// don't require it to be decidable.

#![feature(lifetime_dependent_specialization, rustc_attrs, marker_trait_attr)]
#![cfg_attr(any(combined, combined_fail), feature(min_specialization))]
#![allow(dead_code, incomplete_features, internal_features)]

// The exemption applies only when minimal specialization is enabled.
#[unsafe(rustc_allow_lifetime_dependent_specialization)]
trait Marker {}
impl Marker for u8 {}
trait Value: Sized { fn value(self) -> u8; }
impl<T> Value for T { default fn value(self) -> u8 { 1 } }
impl<T: Marker> Value for T { fn value(self) -> u8 { 2 } }

#[cfg(combined)]
fn generic<T>(x: T) -> u8 { x.value() }

#[cfg(lifetime_fail)]
fn missing<T>(x: T) -> u8 {
    x.value()
    //[lifetime_fail]~^ ERROR type annotations needed
}

mod ordinary {
    // An ordinary marker has no minimal-specialization exemption.
    #[marker]
    trait Marker {}
    impl Marker for u8 {}
    trait Value: Sized { fn value(self) -> u8; }
    impl<T> Value for T { default fn value(self) -> u8 { 1 } }
    impl<T: Marker> Value for T { fn value(self) -> u8 { 2 } }

    #[cfg(combined_fail)]
    fn missing<T>(x: T) -> u8 {
        x.value()
        //[combined_fail]~^ ERROR type annotations needed
    }
}

mod supertrait {
    // FusedIterator is exempt, but Iterator is not. This edge stays guarded.
    use std::iter::FusedIterator;
    trait Value: Sized { fn value(self) -> u8; }
    impl<T> Value for T { default fn value(self) -> u8 { 1 } }
    impl<T: FusedIterator> Value for T { fn value(self) -> u8 { 2 } }

    #[cfg(combined_fail)]
    fn missing<T>(x: T) -> u8 {
        x.value()
        //[combined_fail]~^ ERROR type annotations needed
    }
}

#[cfg(combined)]
mod well_formed {
    // IntoIterator is already required for Wrapper<T> to be well-formed.
    #[unsafe(rustc_allow_lifetime_dependent_specialization)]
    trait Marker: IntoIterator {}
    impl Marker for std::ops::Range<u8> {}
    struct Wrapper<T: IntoIterator>(T);
    trait Value: Sized { fn value(self) -> u8; }
    impl<T: Iterator> Value for Wrapper<T> { default fn value(self) -> u8 { 1 } }
    impl<T: Iterator + Marker> Value for Wrapper<T> { fn value(self) -> u8 { 2 } }

    pub fn generic<T: Iterator>(x: T) -> u8 { Wrapper(x).value() }
}

#[cfg(any(lifetime_fail, combined_fail))]
mod family_size {
    trait Keep {}
    impl Keep for &'static u8 {}
    trait Value: Sized { fn value(self) {} }
    impl<T> Value for T { default fn value(self) {} }
    impl<T: Keep> Value for T { fn value(self) {} }
    //[lifetime_fail]~^ ERROR a lifetime-dependent specialization family must have exactly two impls
    //[combined_fail]~^^ ERROR cannot specialize on trait `family_size::Keep`
    // This sibling is independently valid under the minimal rules.
    impl Value for u16 { fn value(self) {} }
    //[lifetime_fail]~^ ERROR a lifetime-dependent specialization family must have exactly two impls
}

#[cfg(combined_fail)]
mod always_applicable {
    // The new feature must preserve the guarantee on this internal trait kind.
    #[rustc_specialization_trait]
    trait Always: Sized { fn read(self); }
    trait Keep {}
    impl Keep for &'static u8 {}
    impl<T> Always for T { default fn read(self) {} }
    impl<T: Keep> Always for T { fn read(self) {} }
    //[combined_fail]~^ ERROR cannot specialize on trait `always_applicable::Keep`
}

fn main() {
    #[cfg(lifetime)]
    {
        assert_eq!(1u8.value(), 2);
        assert_eq!(1u16.value(), 1);
    }
    #[cfg(combined)]
    {
        assert_eq!(generic(1u8), 2);
        assert_eq!(generic(1u16), 1);
        assert_eq!(well_formed::generic(0..1u8), 2);
        assert_eq!(well_formed::generic(0..1u16), 1);
    }
}
