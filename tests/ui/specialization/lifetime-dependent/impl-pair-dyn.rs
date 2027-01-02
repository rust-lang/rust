//@ revisions: pass fail
//@[pass] run-pass
//@ compile-flags: -Znext-solver=globally

// Trait-object coercion must establish the specialization decision before
// lifetimes are erased, including for an impl of a supertrait. Upcasting uses
// the impl selection established when the object was created.

#![feature(lifetime_dependent_specialization)]
#![allow(incomplete_features)]

trait Keep {}
impl Keep for &'static u8 {}
impl Keep for [u8] {}

struct Wrapper<T: ?Sized>(T);

trait Read { fn branch(&self) -> u8; }
impl<T: ?Sized> Read for Wrapper<T> { default fn branch(&self) -> u8 { 0 } }
impl<T: ?Sized + Keep> Read for Wrapper<T> { fn branch(&self) -> u8 { 1 } }

trait View: Read {}
impl<T: ?Sized> View for Wrapper<T> where Wrapper<T>: Read {}

#[cfg(fail)]
fn undecided_direct<'a>(value: &Wrapper<&'a u8>) {
    let _: &dyn Read = value;
    //[fail]~^ ERROR lifetime may not live long enough
}

#[cfg(fail)]
fn undecided_supertrait<'a>(value: &Wrapper<&'a u8>) {
    let _: &dyn View = value;
    //[fail]~^ ERROR lifetime may not live long enough
}

fn main() {
    static BYTE: u8 = 42;
    let guarded = Wrapper(&BYTE);
    let disjoint = Wrapper(42u8);

    assert_eq!((&guarded as &dyn Read).branch(), 1);
    assert_eq!((&disjoint as &dyn Read).branch(), 0);

    let guarded_object: &dyn View = &guarded;
    let disjoint_object: &dyn View = &disjoint;
    assert_eq!(guarded_object.branch(), 1);
    assert_eq!(disjoint_object.branch(), 0);
    assert_eq!((guarded_object as &dyn Read).branch(), 1);
    assert_eq!((disjoint_object as &dyn Read).branch(), 0);

    let unsized_value: &Wrapper<[u8]> = &Wrapper([42u8]);
    assert_eq!(unsized_value.branch(), 1);
}
