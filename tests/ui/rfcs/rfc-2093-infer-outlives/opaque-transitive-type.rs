#![feature(rustc_attrs, type_alias_impl_trait)]
#![allow(internal_features)]

// This test shows that we actually *elaborate* the implied bounds for opaques,
// but we do not for ADTs. This shouldn't make any behavioral difference,
// but is necessary at least for RPITs/RPITITs because some args in implied
// bounds from the parent may not be captured.

struct Foo<'a, 'b, T> where 'b: 'a {
    a: &'a (),
    b: &'b T,
}

#[rustc_dump_inferred_outlives]
struct StructWrapper<'a, 'b, T>(Foo<'a, 'b, T>);
//~^ ERROR rustc_dump_inferred_outlives

type Opaque<'a, 'b, T: 'b> where 'b: 'a = impl Sized + use<'a, T>;

#[define_opaque(Opaque)]
fn define<'a, 'b: 'a, T: 'b>() -> Opaque<'a, 'b, T> {}

#[rustc_dump_inferred_outlives]
struct Wrapper<'a, 'b, T>(Opaque<'a, 'b, T>);
//~^ ERROR rustc_dump_inferred_outlives

trait Trait {
    type Assoc;
}

type Projection<'a, 'b, T: Trait>
where
    T::Assoc: 'b,
    'b: 'a,
= impl Sized + use<'a, T>;

#[define_opaque(Projection)]
fn define_projection<'a, 'b: 'a, T: Trait<Assoc: 'b>>() -> Projection<'a, 'b, T> {}

#[rustc_dump_inferred_outlives]
struct ProjectionWrapper<'a, 'b, T: Trait>(Projection<'a, 'b, T>);
//~^ ERROR rustc_dump_inferred_outlives

fn main() {}
