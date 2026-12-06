//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[next] compile-flags: -Znext-solver
//@[next] known-bug: trait-system-refactor-initiative#314
//@[next] failure-status: 101
//@[next] dont-check-compiler-stderr

#![feature(view_types, sized_hierarchy)]

use std::marker::{MetaSized, PointeeSized, Sized};
use std::view::view_type;

struct A {
    b: (),
    c: (),
}

fn assert_sized<T>() {}
fn assert_metasized<T: MetaSized>() {}
fn assert_pointeesized<T: PointeeSized>() {}

fn main() {
    assert_sized::<view_type!(A.{})>();
    //[old]~^ ERROR the size for values of type `view_type!(A.{})` cannot be known at compilation time
    assert_metasized::<view_type!(A.{})>();
    //[old]~^ ERROR the size for values of type `view_type!(A.{})` cannot be known
    assert_pointeesized::<view_type!(A.{})>();

    // View types stay unsized even if they borrow some/all the fields.
    assert_sized::<view_type!(A.{ b })>();
    //[old]~^ ERROR the size for values of type `view_type!(A.{ b })` cannot be known at compilation time
    assert_metasized::<view_type!(A.{ b })>();
    //[old]~^ ERROR the size for values of type `view_type!(A.{ b })` cannot be known
    assert_pointeesized::<view_type!(A.{ b })>();

    assert_sized::<view_type!(A.{ b, c })>();
    //[old]~^ ERROR the size for values of type `view_type!(A.{ b, c })` cannot be known at compilation time
    assert_metasized::<view_type!(A.{ b, c })>();
    //[old]~^ ERROR the size for values of type `view_type!(A.{ b, c })` cannot be known
    assert_pointeesized::<view_type!(A.{ b, c })>();
}
