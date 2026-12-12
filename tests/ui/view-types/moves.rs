//@ revisions: good bad
//@[good] known-bug: rust-lang/rust#155938
//@[good] failure-status: 101
//@[good] dont-check-compiler-stderr
//@[bad] known-bug: rust-lang/rust#155938
//@[bad] failure-status: 101
//@[bad] dont-check-compiler-stderr

#![feature(view_types)]

use std::view::view_projection;

struct S {
    a: T,
    b: T,
    c: T,
}

#[derive(Debug)]
struct T;

const WAGU_WAGU: S = S { a: T, b: T, c: T };

#[cfg(good)]
fn good() {
    let mut s: S = WAGU_WAGU;
    let wagu = &view_projection!(s.{ a, b });
    let meow = s.c;
    let _ = wagu;

    let mut s: S = WAGU_WAGU;
    let wagu = &mut view_projection!(s.{ a, b });
    let meow = s.c;
    let _ = wagu;
}

#[cfg(bad)]
fn illegal() {
    let mut s: S = WAGU_WAGU;
    let wagu = &mut view_projection!(s.{ a });
    let meow = s.a;
    let _ = wagu;
}

fn main() {}
