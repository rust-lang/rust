#![feature(type_info)]
#![allow(dead_code)]

use std::any::TypeId;

struct Holder<const TY: TypeId>;

fn hrtb_to_static(
    x: Holder<{ TypeId::of::<fn(&u8)>() }>,
) -> Holder<{ TypeId::of::<fn(&'static u8)>() }> {
    x
    //~^ ERROR mismatched types
}

fn two_lifetimes_to_one(
    x: Holder<{ TypeId::of::<for<'a, 'b> fn(&'a u8, &'b u8)>() }>,
) -> Holder<{ TypeId::of::<for<'a> fn(&'a u8, &'a u8)>() }> {
    x
    //~^ ERROR mismatched types
}

fn nested_binder_no_subtyping(
    x: Holder<{ TypeId::of::<for<'a> fn(fn(&'a u8, &'static u8))>() }>,
) -> Holder<{ TypeId::of::<for<'a> fn(for<'b> fn(&'a u8, &'b u8))>() }> {
    x
    //~^ ERROR mismatched types
}

fn main() {}
