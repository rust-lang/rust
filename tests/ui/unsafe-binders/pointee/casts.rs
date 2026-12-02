//@ compile-flags: -Znext-solver

// Matching metadata does not permit a pointer cast across an unsafe binder.

#![feature(unsafe_binders)]
#![allow(incomplete_features, dead_code)]

use std::fmt::Debug;
use std::mem::ManuallyDrop as MD;

trait Tr {
    type Assoc<'a>: ?Sized;
}

fn slice_in(p: *const MD<[u8]>) -> *const unsafe<> MD<[u8]> {
    p as _ //~ ERROR is invalid
}
fn slice_out(p: *const unsafe<> MD<[u8]>) -> *const MD<[u8]> {
    p as _ //~ ERROR is invalid
}
fn dyn_in<'x>(p: *const MD<dyn Debug + 'x>) -> *const unsafe<'a> MD<dyn Debug + 'a> {
    p as _ //~ ERROR is invalid
}
fn to_thin(p: *const unsafe<'a> MD<dyn Debug + 'a>) -> *const u8 {
    p as _ //~ ERROR is invalid
}
fn param<U: ?Sized>(p: *const MD<U>) -> *const unsafe<'a> MD<(&'a u8, U)> {
    p as _ //~ ERROR is invalid
}
fn alias_identity<T: Tr>(
    p: *const unsafe<'a> MD<T::Assoc<'a>>,
) -> *const unsafe<'b> MD<T::Assoc<'b>> {
    p as _
}
fn alias_in<'x, T: Tr>(p: *const MD<T::Assoc<'x>>) -> *const unsafe<'a> MD<T::Assoc<'a>> {
    p as _ //~ ERROR is invalid
}

fn thin(p: *const u32) -> *const unsafe<> u32 {
    p as _
}

struct Tail(unsafe<> MD<[u8]>);
fn wrapped_tail(p: *const Tail) -> *const [u8] {
    p as _ //~ ERROR casting `*const Tail` as `*const [u8]` is invalid
}

fn from_addr(addr: usize) -> *const unsafe<> u32 {
    addr as _
}
fn to_addr(p: *const unsafe<> u32) -> usize {
    p as _
}
fn from_fn(f: fn()) -> *const unsafe<> u32 {
    f as _
}

fn main() {}
