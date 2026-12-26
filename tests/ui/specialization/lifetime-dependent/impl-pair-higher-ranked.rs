//@ revisions: lifetime combined direct
//@[lifetime] run-pass
//@[combined] run-pass
//@ compile-flags: -Znext-solver=globally

// Higher-ranked extra bounds are a bit of a problem right now. When we have
// something like `for<'a> &'a u8: Keep` as a specialization bound, we end up
// asking both `for<'a> &'a u8: Keep` and `!(exists<'a> &'a u8: Keep)`, both of
// which are false. What we actually want to ask for the latter is
// `!(exists<> for<'a> &'a u8: Keep)` (i.e. there is no arg substitution where
// the extra may hold).

#![feature(lifetime_dependent_specialization)]
#![cfg_attr(combined, feature(min_specialization))]
#![allow(incomplete_features)]
#![forbid(unsafe_code)]

trait Keep { fn keep(self) -> &'static u8; }
impl Keep for &'static u8 { fn keep(self) -> &'static u8 { self } }
impl Keep for &u16 { fn keep(self) -> &'static u8 { &16 } }

// The helper requires every lifetime, including lifetimes shorter than 'static.
trait EveryRef { fn read(&self) -> &'static u8; }
impl<T> EveryRef for T where for<'a> &'a T: Keep {
    fn read(&self) -> &'static u8 { self.keep() }
}

trait Read: Sized { fn read(&self) -> Option<&'static u8>; }
impl<T> Read for T { default fn read(&self) -> Option<&'static u8> { None } }
impl<T: EveryRef> Read for T {
    fn read(&self) -> Option<&'static u8> { Some(EveryRef::read(self)) }
}

// The direct higher-ranked guard retains its binder when inferred on the parent.
trait Direct: Sized { fn selected() -> bool; }
impl<T> Direct for T { default fn selected() -> bool { false } }
impl<T> Direct for T where for<'a> &'a T: Keep {
    fn selected() -> bool { true }
}

#[cfg(direct)]
fn direct_impossible() {
    // FIXME: Naming this universal condition with EveryRef permits a negative decision.
    // The direct form currently requires deciding Keep for each arbitrary lifetime.
    assert!(!<u8 as Direct>::selected());
    //[direct]~^ ERROR the trait bound `u8: Direct` is not satisfied
}

// A minimal edge must also respect an impossible higher-ranked prerequisite
// when both features are enabled (the failure mode from #149257).
#[cfg(combined)]
mod minimal_impossible {
    trait Select { fn selected() -> bool; }
    impl<T> Select for Vec<T> { default fn selected() -> bool { false } }
    impl Select for Vec<u8> where for<'a> &'a u8: super::Keep {
        fn selected() -> bool { true }
    }

    fn selected<T>() -> bool { Vec::<T>::selected() }
    pub fn check() { assert!(!selected::<u8>()); }
}

fn main() {
    // The static-only impl cannot satisfy EveryRef for u8. Dispatching to that
    // impossible child would manufacture a static borrow from this local.
    let local = 42u8;
    assert_eq!(Read::read(&local), None);
    assert_eq!(Read::read(&0u16), Some(&16));
    assert_eq!(Read::read(&0u32), None);
    assert!(<u16 as Direct>::selected());
    assert!(!<u32 as Direct>::selected());
    #[cfg(combined)]
    minimal_impossible::check();
}
