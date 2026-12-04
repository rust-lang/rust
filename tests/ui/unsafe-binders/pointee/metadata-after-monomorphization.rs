//@ compile-flags: -Znext-solver
//@ run-pass
//@ compile-flags: -Zunstable-options -Csymbol-mangling-version=legacy -Cdebuginfo=2

// After monomorphization, the metadata of every binder must be concrete: the
// rigid projection from `alias-tail-bound-lifetime.rs` now has a concrete tail.
// This exercises pointer layout, `PtrMetadata` codegen, `size_of_val` /
// `align_of_val` through the binder, debuginfo for wide pointers to binders, and
// unwrapping through a wide pointer. It uses legacy mangling because v0
// mangling ICEs on unsafe binders (#154367).

#![feature(unsafe_binders, ptr_metadata)]
#![allow(incomplete_features, dead_code)]

use std::fmt::Debug;
use std::mem::{ManuallyDrop as MD, align_of_val, size_of, size_of_val};
use std::marker::PhantomData;
use std::ptr;
use std::unsafe_binder::unwrap_binder;

trait Tr {
    type Assoc<'a>: ?Sized;
}

struct Slice;
impl Tr for Slice {
    type Assoc<'a> = [&'a u8];
}

struct Dyn;
impl Tr for Dyn {
    type Assoc<'a> = dyn Debug + 'a;
}

fn generic<T: Tr>(p: *const unsafe<'a> MD<T::Assoc<'a>>) -> (usize, usize) {
    assert_eq!(size_of::<*const unsafe<'a> MD<T::Assoc<'a>>>(), 2 * size_of::<usize>());
    let q: *const unsafe<'a> MD<T::Assoc<'a>>
        = ptr::from_raw_parts(p.to_raw_parts().0, ptr::metadata(p));
    let r = unsafe { &*q };
    let inner: &MD<T::Assoc<'_>> = unsafe { &unwrap_binder!(*r) };
    assert_eq!(size_of_val(inner), size_of_val(r));
    (size_of_val(r), align_of_val(r))
}

// The `dyn` tail is reached through a struct that isn't `ManuallyDrop`.
struct Wd<'a, T: ?Sized>(u8, PhantomData<&'a ()>, MD<T>);

fn main() {
    let (a, b, c) = (1u8, 2u8, 3u8);
    let s: &[&u8] = &[&a, &b, &c];
    let p = ptr::from_raw_parts::<unsafe<'a> MD<[&'a u8]>>(s.as_ptr(), s.len());
    assert_eq!(generic::<Slice>(p), (3 * size_of::<usize>(), size_of::<usize>()));

    let x = MD::new(0u64);
    let p: *const unsafe<'a> MD<dyn Debug + 'a> = unsafe {
        std::mem::transmute(&x as &MD<dyn Debug>)
    };
    assert_eq!(generic::<Dyn>(p), (8, 8));
    let r = unsafe { &unwrap_binder!(*p) };
    assert_eq!(format!("{:?}", &**r), "0");

    let w = Wd(1u8, PhantomData, MD::new(0u64));
    let p: *const unsafe<'a> MD<Wd<'a, dyn Debug + 'a>> =
        unsafe { std::mem::transmute(&w as &Wd<'_, dyn Debug>) };
    let r = unsafe { &*p };
    assert_eq!(size_of_val(r), size_of_val(&w));
    let inner: &MD<Wd<'_, dyn Debug>> = unsafe { &unwrap_binder!(*r) };
    assert_eq!(format!("{:?}", &*inner.2), "0");
}
