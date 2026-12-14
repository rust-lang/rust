//@ revisions: pair disjoint together
//@[pair] run-pass
//@[disjoint] check-pass
//@ compile-flags: -Znext-solver=globally

// We currently only want to allow one specialized impl for a given base, with
// no further specializations. This is currently implemented by checking if
// there are two matching impls. This is nice because it's simple, but has the
// downside because it's not full disjointness checking.

#![feature(lifetime_dependent_specialization)]
#![allow(incomplete_features)]

trait Read<A> { fn read() -> u8; }

impl<T> Read<(T, T)> for () { default fn read() -> u8 { 0 } }

#[cfg(any(pair, together))]
impl<T: Copy> Read<(T, T)> for () { fn read() -> u8 { 1 } }
//[together]~^ ERROR a lifetime-dependent specialization family must have exactly two impls

// This impl can't actually overlap with the above two impls
// FIXME: adding this impl shouldn't result in an error
#[cfg(any(disjoint, together))]
impl Read<(u8, u16)> for () { fn read() -> u8 { 2 } }

// This impl (obviously) can't overlap with the above impls
impl Read<()> for () { fn read() -> u8 { 3 } }

fn main() {
    #[cfg(pair)]
    {
        assert_eq!(<() as Read<(String, String)>>::read(), 0);
        assert_eq!(<() as Read<(u8, u8)>>::read(), 1);
        assert_eq!(<() as Read<()>>::read(), 3);
    }
}
