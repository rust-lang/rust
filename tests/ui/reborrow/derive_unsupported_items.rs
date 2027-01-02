//! Test that deriving CoerceShared errors on different kinds of ADTs.

#![feature(reborrow)]

use std::marker::{CoerceShared, Reborrow};

#[derive(Reborrow)]
enum ReborrowEnum<'a> {
    Variant(&'a mut ()),
}

#[derive(CoerceShared)] //~ ERROR the trait `CoerceShared` may only be implemented for a coercion between structures
#[coerce_shared(CoerceSharedEnumRef<'a>)]
enum CoerceSharedEnum<'a> {
    Variant(&'a mut ()),
}

#[derive(Clone, Copy)]
struct CoerceSharedEnumRef<'a>(&'a ());

#[derive(Reborrow, CoerceShared)] //~ ERROR the trait `CoerceShared` may only be implemented for a coercion between structures
#[coerce_shared(CoerceSharedUnionRef<'a>)]
union CoerceSharedUnion<'a> {
    field: &'a mut (),
}

#[derive(Clone, Copy)]
struct CoerceSharedUnionRef<'a> {
    field: &'a (),
}

fn main() {}
