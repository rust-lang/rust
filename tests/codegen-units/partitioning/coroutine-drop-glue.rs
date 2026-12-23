//@ incremental
//@ compile-flags: -Copt-level=0
//@ edition: 2024

#![crate_type = "rlib"]

// This test checks that drop glue of coroutines is put next to the CGU of the coroutine itself,
// rather than in the fallback CGU.
// This is done because the drop glue of coroutines changes with pretty much any modification of
// the coroutine, and we want to avoid invalidating the whole fallback CGU when that happens.

//~ MONO_ITEM fn foo @@ coroutine_drop_glue[External]
//~ MONO_ITEM fn foo::{closure#0} @@ coroutine_drop_glue.volatile[External]
//~ MONO_ITEM fn <{async fn body of foo()} as std::future::IntoFuture>::into_future @@ coroutine_drop_glue.volatile[External]
//~ MONO_ITEM fn std::pin::Pin::<&mut {async fn body of foo()}>::new_unchecked @@ coroutine_drop_glue.volatile[Internal]

// The mono item below should not be placed into the fallback CGU
//~ MONO_ITEM fn std::ptr::drop_glue::<{async fn body of foo()}> - shim(Some({async fn body of foo()})) @@ coroutine_drop_glue.volatile[External]
async fn foo() {}

//~ MONO_ITEM fn bar @@ coroutine_drop_glue[External]
//~ MONO_ITEM fn bar::{closure#0} @@ coroutine_drop_glue.volatile[External]
pub async fn bar() {
    foo().await
}
