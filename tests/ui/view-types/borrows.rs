//@ revisions: legal illegal_ref illegal_view
//@[legal] check-pass

#![feature(view_types)]
#![allow(warnings)]

use std::view::{view_projection, view_type};

struct S {
    a: T,
    b: T,
    c: T,
}

struct T;

#[cfg(legal)]
fn disjoint_borrow_local_ref() {
    let mut s = S { a: T, b: T, c: T };

    let a = &mut s.a;
    let b = &mut view_projection!(s.{ b });
    let c = &mut s.c;

    drop(a);
    drop(b);
    drop(c);
}

#[cfg(legal)]
fn disjoint_borrow_local_view() {
    let mut s = S { a: T, b: T, c: T };

    let a = &mut view_projection!(s.{ a });
    let b = &mut view_projection!(s.{ b });
    let c = &mut view_projection!(s.{ c });

    drop(a);
    drop(b);
    drop(c);
}

#[cfg(illegal_ref)]
fn overlap_local_ref() {
    let mut s = S { a: T, b: T, c: T };

    let a = &mut s.a;
    let a_b_c = &mut view_projection!(s.{ a, b, c });
    //[illegal_ref]~^ ERROR cannot borrow `s.{ a, b, c }` as mutable more than once at a time
    let c = &mut s.c;
    //[illegal_ref]~^ ERROR cannot borrow `s.c` as mutable more than once at a time

    drop(a);
    drop(a_b_c);
    drop(c);
}

#[cfg(illegal_view)]
fn overlap_local_view() {
    let mut s = S { a: T, b: T, c: T };

    let a = &mut view_projection!(s.{ a });
    let a_b_c = &mut view_projection!(s.{ a, b, c });
    //[illegal_view]~^ ERROR cannot borrow `s.{ a, b, c }` as mutable more than once at a time
    let c = &mut view_projection!(s.{ c });
    //[illegal_view]~^ ERROR cannot borrow `s.{ c }` as mutable more than once at a time

    drop(a);
    drop(a_b_c);
    drop(c);
}

fn main() {}
