//@ revisions: legal illegal_ref illegal_view
//@[legal] known-bug: rust-lang/rust#155938
//@[legal] failure-status: 101
//@[legal] dont-check-compiler-stderr
//@[illegal_ref] known-bug: rust-lang/rust#155938
//@[illegal_ref] failure-status: 101
//@[illegal_ref] dont-check-compiler-stderr
//@[illegal_view] known-bug: rust-lang/rust#155938
//@[illegal_view] failure-status: 101
//@[illegal_view] dont-check-compiler-stderr

#![feature(view_types)]

use std::view::{view_projection, view_type};

struct S {
    a: T,
    b: T,
    c: T,
}

struct T;

#[cfg(legal)]
fn disjoint_borrow_local_ref() {
    // from a struct
    let mut s = S { a: T, b: T, c: T };

    let a = &mut s.a;
    let b = &mut view_projection!(s.{ b });
    let c = &mut s.c;

    let _ = a;
    let _ = b;
    let _ = c;

    // from a view
    let mut s = &mut view_projection!(s.{ a, b, c });

    let a = &mut s.a;
    let b = &mut view_projection!(s.{ b });
    let c = &mut s.c;

    let _ = a;
    let _ = b;
    let _ = c;
}

#[cfg(legal)]
fn disjoint_borrow_local_view() {
    // from a struct
    let mut s = S { a: T, b: T, c: T };

    let a = &mut view_projection!(s.{ a });
    let b = &mut view_projection!(s.{ b });
    let c = &mut view_projection!(s.{ c });

    let _ = a;
    let _ = b;
    let _ = c;

    // from a view
    let mut s = &mut view_projection!(s.{ a, b, c });

    let a = &mut view_projection!(s.{ a });
    let b = &mut view_projection!(s.{ b });
    let c = &mut view_projection!(s.{ c });

    let _ = a;
    let _ = b;
    let _ = c;
}

#[cfg(illegal_ref)]
fn overlap_local_ref() {
    // from a struct
    let mut s = S { a: T, b: T, c: T };

    let a = &mut s.a;
    let a_b_c = &mut view_projection!(s.{ a, b, c });
    let c = &mut s.c;

    let _ = a;
    let _ = a_b_c;
    let _ = c;

    // from a view
    let mut s = &mut view_projection!(s.{ a, b, c });

    let a = &mut s.a;
    let a_b_c = &mut view_projection!(s.{ a, b, c });
    let c = &mut s.c;

    let _ = a;
    let _ = a_b_c;
    let _ = c;
}

#[cfg(illegal_view)]
fn overlap_local_view() {
    // from a struct
    let mut s = S { a: T, b: T, c: T };

    let a = &mut view_projection!(s.{ a });
    let a_b_c = &mut view_projection!(s.{ a, b, c });
    let c = &mut view_projection!(s.{ c });

    let _ = a;
    let _ = a_b_c;
    let _ = c;

    // from a view
    let mut s = &view_projection!(s.{ a, b, c });

    let a = &mut view_projection!(s.{ a });
    let a_b_c = &mut view_projection!(s.{ a, b, c });
    let c = &mut view_projection!(s.{ c });

    let _ = a;
    let _ = a_b_c;
    let _ = c;
}

fn main() {}
