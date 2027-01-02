//@ revisions: normal const_ async_
//@ compile-flags: -Znext-solver

#![feature(const_trait_impl, view_types, unboxed_closures, tuple_trait, fn_traits, async_fn_traits)]

use std::future::Future;
use std::marker::Tuple;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::view::{view_projection, view_type};

struct Foo;

fn assert_callable<F>()
where
    F: FnOnce(),
{
}

#[cfg(const_)]
const impl FnOnce<()> for view_type!(Foo.{}) {
    //[const_]~^ ERROR the size for values of type `view_type!(Foo.{})` cannot be known
    type Output = ();

    extern "rust-call" fn call_once(self, _: ()) {}
    //[const_]~^ ERROR the size for values of type `view_type!(Foo.{})` cannot be known
}

#[cfg(async_)]
impl AsyncFnOnce<()> for view_type!(Foo.{}) {
    //[async_]~^ ERROR the size for values of type `view_type!(Foo.{})` cannot be known
    type CallOnceFuture = FooFuture;
    type Output = ();

    extern "rust-call" fn async_call_once(self, _: ()) -> FooFuture {
        //[async_]~^ ERROR the size for values of type `view_type!(Foo.{})` cannot be known
        FooFuture
    }
}

struct FooFuture;

impl Future for FooFuture {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        todo!()
    }
}

fn main() {
    #[cfg(normal)]
    assert_callable::<view_type!(Foo.{})>();
    //[normal]~^ ERROR expected `FnOnce()` signature
    //[normal]~| ERROR the size for values of type
}
