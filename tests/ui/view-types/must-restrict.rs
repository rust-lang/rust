//@ revisions: bad good

#![feature(view_types)]
#![allow(unused)]

use std::view::{view_projection, view_type};

struct S {
    foo: (),
    bar: (),
}

#[cfg(bad)]
fn bad() {
    let _field_addition: &view_type!(view_type!(S.{}).{ foo }) = loop {};
    let _field_replacement: &view_type!(view_type!(S.{ foo }).{ bar }) = loop {};
    let _intermediate_empty: &view_type!(view_type!(view_type!(S.{ foo }).{}).{ foo }) = loop {};

    let s = S { foo: (), bar: () };

    let tmp = &view_projection!(s.{});
    let _field_addition = &view_projection!(tmp.{ foo });
    //[bad]~^ ERROR field `foo` cannot be viewed from type `&view_type!(S.{})`

    let tmp = &view_projection!(s.{ foo });
    let _field_replacement = &view_projection!(tmp.{ bar });
    //[bad]~^ ERROR field `bar` cannot be viewed from type `&view_type!(S.{ foo })`

    let tmp = &view_projection!(s.{ foo });
    let tmp = &view_projection!(tmp.{});
    //[bad]~^ ERROR fields  cannot be viewed from type `&view_type!(S.{ foo })`
    let _intermediate_empty = &view_projection!(tmp.{ foo });
    //[bad]~^ ERROR field `foo` cannot be viewed from type `{type error}`
}

#[cfg(good)]
fn good() {
    let _restriction: &view_type!(view_type!(S.{ foo, bar }).{ foo }) = loop {};
    let _empty_set: &view_type!(view_type!(S.{ foo }).{}) = loop {};

    let s = S { foo: (), bar: () };

    let tmp = &view_projection!(s.{ foo, bar });
    let _restriction = &view_projection!(tmp.{ foo });
    //[good]~^ ERROR field `foo` cannot be viewed from type `&view_type!(S.{ foo, bar })`

    let tmp = &view_projection!(s.{ foo });
    let _empty_set = &view_projection!(tmp.{});
    //[good]~^ ERROR fields  cannot be viewed from type `&view_type!(S.{ foo })`
}

fn main() {}
