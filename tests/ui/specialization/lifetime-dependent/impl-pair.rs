//@ revisions: lifetime fail
//@[lifetime] run-pass
//@ compile-flags: -Znext-solver=globally

// Lifetime-dependent impls require that the parent base impl decide the added
// bounds on the child specialized impls.

#![feature(lifetime_dependent_specialization, where_clause_attrs)]
#![allow(dead_code, incomplete_features)]
#![forbid(unsafe_code)]

trait Keep { fn keep(self) -> &'static u8; }
impl Keep for &'static u8 { fn keep(self) -> &'static u8 { self } }

trait Read: Sized { fn read(self) -> Option<&'static u8>; }
impl<T> Read for T { default fn read(self) -> Option<&'static u8> { None } }
impl<U: Keep> Read for U { fn read(self) -> Option<&'static u8> { Some(self.keep()) } }

fn read<T: Read>(x: T) -> Option<&'static u8> { x.read() }
fn forward<T>(x: T) -> Option<&'static u8> where #[rustc_may_spec] T: Keep { read(x) }

fn forward_ref<'a>(x: &'a u8) -> Option<&'static u8>
where #[rustc_may_spec] &'a u8: Keep,
{
    Read::read(x)
}

#[cfg(fail)]
fn missing<T>(x: T) -> Option<&'static u8> {
    // The blanket impl itself now requires MaySpec(T: Keep), even through read<T: Read>.
    read(x)
    //[fail]~^ ERROR type annotations needed
}

#[cfg(fail)]
fn short<'a>(x: &'a u8) -> Option<&'static u8> {
    read(x)
    //[fail]~^ ERROR borrowed data escapes outside of function
}

#[cfg(fail)]
fn pointer<'a>() -> fn(&'a u8) -> Option<&'static u8> {
    <&'a u8 as Read>::read
    //[fail]~^ ERROR lifetime may not live long enough
}

fn main() {
    assert_eq!(forward(&42u8), Some(&42));
    assert_eq!(forward(42u8), None);
    assert_eq!(forward_ref(&42), Some(&42));
    let negative: fn(u8) -> _ = Read::read;
    assert_eq!(negative(42), None);
    let positive: fn(&'static u8) -> _ = Read::read;
    assert_eq!(positive(&42), Some(&42));
}
