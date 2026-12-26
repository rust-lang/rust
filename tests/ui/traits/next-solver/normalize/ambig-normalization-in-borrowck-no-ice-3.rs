//@ compile-flags: -Znext-solver
//@ edition: 2024

// Regression test for <https://github.com/rust-lang/rust/issues/162680>

#![feature(
    explicit_tail_calls,
    type_alias_impl_trait,
    async_fn_traits,
    unboxed_closures,
)]

type MyClosure = impl AsyncFnOnce<()>;
//~^ ERROR: unconstrained opaque type

type MyFuture = <MyClosure as AsyncFnOnce<()>>::CallOnceFuture;

impl MyClosure {
//~^ ERROR: no nominal type found for inherent implementation
    async fn foo(self) -> MyFuture {
        become self()
        //~^ ERROR: `become` is not allowed in closures
    }
}

fn main() {}
