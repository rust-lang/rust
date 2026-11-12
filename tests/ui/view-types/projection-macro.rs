//@ revisions: legal field_mismatch unknown_field

#![feature(view_types)]
#![allow(unused)]

use std::ops::Deref;
use std::view::{view_projection, view_type};

struct Foo {
    a: (),
    b: (),
}

struct Bar {
    a: (),
}

impl Deref for Bar {
    type Target = Foo;

    fn deref(&self) -> &Foo {
        todo!()
    }
}

#[cfg(legal)]
fn legal() {
    let foo = Foo { a: (), b: () };
    let foo_ref = &foo;
    let bar = Bar { a: () };

    let _foo_a: &view_type!(Foo.{ a }) = &view_projection!(foo.{ a });
    //[legal]~^ ERROR expected expression, found `k#view_projection`
    let _through_deref: &view_type!(Foo.{ a }) = &view_projection!(foo_ref.{ a });
    //[legal]~^ ERROR expected expression, found `k#view_projection`
    let _through_deref_impl: &view_type!(Foo.{ b }) = &view_projection!(bar.{ b });
    //[legal]~^ ERROR expected expression, found `k#view_projection`
    let _not_through_deref_impl: &view_type!(Bar.{ a }) = &view_projection!(bar.{ a });
    //[legal]~^ ERROR expected expression, found `k#view_projection`
    let _inferred = &view_projection!(foo.{ a });
    //[legal]~^ ERROR expected expression, found `k#view_projection`
}

#[cfg(field_mismatch)]
fn field_mismatch() {
    let foo = Foo { a: (), b: () };
    let _field_mismatch: &view_type!(Foo.{ a }) = &view_projection!(foo.{ b });
    //[field_mismatch]~^ ERROR expected expression, found `k#view_projection`
}

#[cfg(unknown_field)]
fn unknown_field() {
    let foo = Foo { a: (), b: () };

    let _unknown_field = &view_projection!(foo.{ c });
    //[unknown_field]~^ ERROR expected expression, found `k#view_projection`
}

fn main() {}
