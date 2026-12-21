//@ revisions: good bad
//@[good] check-pass

#![feature(view_types)]

use std::view::{view_projection, view_type};

struct S {
    a: T,
    b: T,
    c: T,
}

struct T;

#[cfg(good)]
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

#[cfg(good)]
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

#[cfg(bad)]
fn overlap_local_ref() {
    // from a struct
    let mut s = S { a: T, b: T, c: T };

    let a = &mut s.a;
    let a_b_c = &mut view_projection!(s.{ a, b, c });
    //[bad]~^ ERROR cannot borrow `s.{ a, b, c }` as mutable more than once at a time
    let c = &mut s.c;
    //[bad]~^ ERROR cannot borrow `s.c` as mutable more than once at a time

    let _ = a;
    let _ = a_b_c;
    let _ = c;

    // from a view
    let mut s = &mut view_projection!(s.{ a, b, c });

    let a = &mut s.a;
    let a_b_c = &mut view_projection!(s.{ a, b, c });
    //[bad]~^ ERROR cannot borrow `s.{ a, b, c }` as mutable more than once at a time
    let c = &mut s.c;
    //[bad]~^ ERROR cannot borrow `s.c` as mutable more than once at a time

    let _ = a;
    let _ = a_b_c;
    let _ = c;
}

#[cfg(bad)]
fn overlap_local_view() {
    // from a struct
    let mut s = S { a: T, b: T, c: T };

    let a = &mut view_projection!(s.{ a });
    let a_b_c = &mut view_projection!(s.{ a, b, c });
    //[bad]~^ ERROR cannot borrow `s.{ a, b, c }` as mutable more than once at a time
    let c = &mut view_projection!(s.{ c });
    //[bad]~^ ERROR cannot borrow `s.{ c }` as mutable more than once at a time

    let _ = a;
    let _ = a_b_c;
    let _ = c;

    // from a view
    let mut s = &mut view_projection!(s.{ a, b, c });

    let a = &mut view_projection!(s.{ a });
    let a_b_c = &mut view_projection!(s.{ a, b, c });
    //[bad]~^ ERROR cannot borrow `s.{ a, b, c }` as mutable more than once at a time
    let c = &mut view_projection!(s.{ c });
    //[bad]~^ ERROR cannot borrow `s.{ c }` as mutable more than once at a time

    let _ = a;
    let _ = a_b_c;
    let _ = c;
}

fn main() {}
