//@ edition: 2024
//@ compile-flags: -Copt-level=0
//@ aux-build:cgu_async_fn.rs

#![crate_type = "lib"]

extern crate cgu_async_fn;

use cgu_async_fn::{Struct, Trait};

// Only `generic_method` has a `{closure#0}` item here, because `T` is only known in this crate.
// The other bodies are already compiled in `cgu_async_fn`, so we just link to them.
//~ MONO_ITEM fn caller
//~ MONO_ITEM fn caller::{closure#0}
pub async fn caller() {
    //~ MONO_ITEM fn <{async fn body of cgu_async_fn::function()} as std::future::IntoFuture>::into_future
    //~ MONO_ITEM fn std::pin::Pin::<&mut {async fn body of cgu_async_fn::function()}>::new_unchecked
    //~ MONO_ITEM fn std::ptr::drop_glue::<{async fn body of cgu_async_fn::function()}> - shim(Some({async fn body of cgu_async_fn::function()}))
    cgu_async_fn::function().await;

    //~ MONO_ITEM fn <{async fn body of cgu_async_fn::Struct::method()} as std::future::IntoFuture>::into_future
    //~ MONO_ITEM fn std::pin::Pin::<&mut {async fn body of cgu_async_fn::Struct::method()}>::new_unchecked
    //~ MONO_ITEM fn std::ptr::drop_glue::<{async fn body of cgu_async_fn::Struct::method()}> - shim(Some({async fn body of cgu_async_fn::Struct::method()}))
    Struct.method().await;

    //~ MONO_ITEM fn <{async fn body of <cgu_async_fn::Struct as cgu_async_fn::Trait>::trait_method()} as std::future::IntoFuture>::into_future
    //~ MONO_ITEM fn std::pin::Pin::<&mut {async fn body of <cgu_async_fn::Struct as cgu_async_fn::Trait>::trait_method()}>::new_unchecked
    //~ MONO_ITEM fn std::ptr::drop_glue::<{async fn body of <cgu_async_fn::Struct as cgu_async_fn::Trait>::trait_method()}> - shim(Some({async fn body of <cgu_async_fn::Struct as cgu_async_fn::Trait>::trait_method()}))
    Struct.trait_method().await;

    //~ MONO_ITEM fn <{async fn body of cgu_async_fn::Struct::generic_method<u8>()} as std::future::IntoFuture>::into_future
    //~ MONO_ITEM fn std::pin::Pin::<&mut {async fn body of cgu_async_fn::Struct::generic_method<u8>()}>::new_unchecked
    //~ MONO_ITEM fn std::ptr::drop_glue::<{async fn body of cgu_async_fn::Struct::generic_method<u8>()}> - shim(Some({async fn body of cgu_async_fn::Struct::generic_method<u8>()}))
    //~ MONO_ITEM fn cgu_async_fn::Struct::generic_method::<u8>
    //~ MONO_ITEM fn cgu_async_fn::Struct::generic_method::<u8>::{closure#0}
    Struct.generic_method(1u8).await;
}
