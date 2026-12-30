#![feature(bikeshed_guaranteed_no_drop, discriminant_kind, fn_static, tuple_trait, view_types)]

use std::marker::{BikeshedGuaranteedNoDrop, DiscriminantKind, Tuple};
use std::ops::FnPtr;
use std::view::view_type;

struct Foo;

fn assert_is_fnptr<T: FnPtr + ?Sized>() {}
fn assert_is_tuple<T: Tuple + ?Sized>() {}
fn assert_is_sync<T: Sync>() {}
fn assert_is_bikeshed_guaranteed_no_drop<T: BikeshedGuaranteedNoDrop>() {}
fn assert_is_discriminant_kind<T: DiscriminantKind>() {}

fn main() {
    assert_is_fnptr::<view_type!(Foo.{})>();
    //~^ ERROR the trait bound `view_type!(Foo.{}): std::ops::FnPtr` is not satisfied
    assert_is_tuple::<view_type!(Foo.{})>();
    //~^ ERROR view_type!(Foo.{})` is not a tuple
    assert_is_sync::<&view_type!(Foo.{})>();
    assert_is_bikeshed_guaranteed_no_drop::<view_type!(Foo.{})>();
    //~^ ERROR the trait bound `view_type!(Foo.{}): std::marker::BikeshedGuaranteedNoDrop` is not satisfied
    assert_is_discriminant_kind::<view_type!(Foo.{})>();
    //~^ ERROR the size for values of type `view_type!(Foo.{})` cannot be known at compilation time
}
