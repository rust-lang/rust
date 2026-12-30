//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[current] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver

// Auto traits of a view type only look at the viewed fields.

#![feature(view_types, sized_hierarchy)]

use std::cell::Cell;
use std::marker::PointeeSized;
use std::view::view_type;

struct S {
    a: u8,
    b: Cell<u8>,
    c: *mut u8,
}

struct G<T> {
    a: u8,
    b: T,
}

fn is_send<T: PointeeSized + Send>() {}
fn is_sync<T: PointeeSized + Sync>() {}

fn main() {
    is_send::<view_type!(S.{ a })>();
    is_sync::<view_type!(S.{ a })>();
    is_send::<view_type!(S.{ a, b })>();
    is_send::<&mut view_type!(S.{ a })>();
    is_sync::<&view_type!(S.{ a })>();
    is_send::<view_type!(G<*mut u8>.{ a })>();

    is_sync::<view_type!(S.{ a, b })>();
    //~^ ERROR `Cell<u8>` cannot be shared between threads safely
    is_send::<view_type!(S.{ c })>();
    //~^ ERROR `*mut u8` cannot be sent between threads safely
    is_send::<&view_type!(S.{ b })>();
    //~^ ERROR `Cell<u8>` cannot be shared between threads safely
    is_send::<view_type!(G<*mut u8>.{ b })>();
    //~^ ERROR `*mut u8` cannot be sent between threads safely
}
