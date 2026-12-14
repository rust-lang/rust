//@ revisions: pass fail full
//@[pass] run-pass
//@[full] run-pass
//@ compile-flags: -Znext-solver=globally

// Lifetime-dependent specialized impls cannot add new params, even ones present
// only in the additional bounds. However, a helper trait can be used to get the
// same specialization.

#![feature(where_clause_attrs)]
#![cfg_attr(full, feature(specialization))]
#![cfg_attr(not(full), feature(lifetime_dependent_specialization))]
#![allow(dead_code, incomplete_features)]

trait Bound<'a> { fn number(self) -> u16; }

trait Spec: Sized { fn read(self) -> Option<u16>; }
// Base
impl<T> Spec for T {
    default fn read(self) -> Option<u16> { None }
}

// Specialized (direct bound). Full specialization accepts.
#[cfg(full)]
impl<'a, T: Bound<'a>> Spec for T {
    fn read(self) -> Option<u16> { Some(Bound::number(self)) }
}

trait SomeLifetime { fn number(self) -> u16; }
// Helper (some lifetime)
impl<'a, T: Bound<'a>> SomeLifetime for T {
    fn number(self) -> u16 { Bound::number(self) }
}
// Specialized (helper)
#[cfg(not(full))]
impl<T: SomeLifetime> Spec for T {
    fn read(self) -> Option<u16> { Some(SomeLifetime::number(self)) }
}

// Using a `for<'a>` is not the same. This would replace:
// `impl<T: for<'a> Bound<'a>> Spec for T { ... }`
trait EveryLifetime {}
// Helper (every lifetime)
impl<T: for<'a> Bound<'a>> EveryLifetime for T {}

fn read<T>(value: T) -> Option<u16>
where
    #[cfg(not(full))]
    #[rustc_may_spec]
    T: SomeLifetime,
{
    Spec::read(value)
}
#[cfg(not(full))]
fn decide_every<T>() where #[rustc_may_spec] T: EveryLifetime {}

impl<'x: 'a, 'a> Bound<'a> for &'x u8 {
    fn number(self) -> u16 { u16::from(*self) }
}

fn borrow<'x>(value: &'x u8) {
    // Choose 'a = 'x. The impl only requires 'x: 'x, which always holds.
    assert_eq!(read(value), Some(u16::from(*value)));
    // Now try 'a = 'static. The impl requires 'x: 'static, so the answer
    // depends on which 'x the caller supplies.
    #[cfg(fail)]
    decide_every::<&'x u8>();
    //[fail]~^ ERROR lifetime may not live long enough
}

impl Bound<'static> for &'static u16 {
    fn number(self) -> u16 { *self }
}

#[cfg(fail)]
fn only_static<'x>() {
    // We can't choose the parent just because a short 'a fails. When 'x is
    // 'static the child applies with 'a = 'static. For a short 'x no 'a works.
    read::<&'x u16>(&0);
    //[fail]~^ ERROR lifetime may not live long enough
}

// Header matching must also rename parameters used only by shared bounds.
mod shared_parent {
    trait At<'a> {}
    impl<'a> At<'a> for &'a str {}
    impl<'a> At<'a> for String {}
    trait Shared: Sized { fn is_copy(&self) -> bool; }
    impl<'a, T: At<'a>> Shared for T { default fn is_copy(&self) -> bool { false } }
    impl<'b, T: At<'b> + Copy> Shared for T { fn is_copy(&self) -> bool { true } }

    pub fn check() {
        let owned = String::from("local");
        assert!(Shared::is_copy(&owned.as_str()));
        assert!(!Shared::is_copy(&owned));
    }
}

fn main() {
    shared_parent::check();
    let local = 0u8;
    borrow(&local); // Child even for a local borrow.
    #[cfg(not(full))]
    decide_every::<&'static u8>();
    assert_eq!(read(&123u16), Some(123)); // Only 'static works; one lifetime suffices.
    assert_eq!(read(()), None); // Parent: no Bound impl for () at any lifetime.
}
