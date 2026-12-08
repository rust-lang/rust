//@ compile-flags: -Znext-solver -Zunleash-the-miri-inside-of-you
//@ check-pass

// Const-eval computes the metadata and dynamic size of binders on its own path.

#![feature(unsafe_binders, ptr_metadata)]
#![allow(incomplete_features, dead_code)]

use std::mem::{ManuallyDrop as MD, size_of_val, transmute};
use std::ptr::{self, Pointee};

const S: &[u8] = &[1, 2, 3];
const P: *const unsafe<> MD<[u8]> = ptr::from_raw_parts(S.as_ptr(), S.len());

const LEN: usize = ptr::metadata(P);
const _: () = assert!(LEN == 3);
const SIZE: usize = unsafe { size_of_val(&*P) };
const _: () = assert!(SIZE == 3);

trait Tr<'a> {}
impl Tr<'_> for () {}

type Nested = unsafe<'a> MD<unsafe<'b> MD<dyn Tr<'b> + 'a>>;
type Flat = unsafe<'a, 'b> MD<dyn Tr<'b> + 'a>;

fn same_metadata<A: ?Sized, B: ?Sized + Pointee<Metadata = <A as Pointee>::Metadata>>() {}

const fn accept(_: *const Nested) {}

const _: () = {
    let f: fn(*const Flat) = unsafe { transmute(accept as fn(*const Nested)) };
    let raw: *const dyn Tr<'static> = &();
    // This indirect call requires -Zunleash-the-miri-inside-of-you so CTFE can
    // compare the caller's Flat pointer metadata with the callee's Nested pointer metadata.
    f(unsafe { transmute::<*const dyn Tr<'static>, *const Flat>(raw) });
};

fn main() {
    same_metadata::<Nested, Flat>();
}
//~? WARN skipping const checks
