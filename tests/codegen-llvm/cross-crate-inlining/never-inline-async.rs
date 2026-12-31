//@ edition: 2024
//@ compile-flags: -Copt-level=3 -Zinline-mir=no
//@ aux-build:never_async.rs

#![crate_type = "lib"]

extern crate never_async;

use std::pin::pin;
use std::task::{Context, Poll};

use never_async::Struct;

// Check that `#[inline]` still copies the body into this crate
// CHECK-LABEL: @inline_outer
#[unsafe(no_mangle)]
pub fn inline_outer(cx: &mut Context<'_>) -> Poll<u32> {
    // CHECK-NOT: call {{.*}}method_with_inline0
    pin!(Struct.method_with_inline()).poll(cx)
}

#[unsafe(no_mangle)]
pub fn fn_outer(cx: &mut Context<'_>) -> Poll<u32> {
    pin!(never_async::async_function()).poll(cx)
}

#[unsafe(no_mangle)]
pub fn method_outer(cx: &mut Context<'_>) -> Poll<u32> {
    pin!(Struct.method()).poll(cx)
}

#[unsafe(no_mangle)]
pub fn inline_never_outer(cx: &mut Context<'_>) -> Poll<u32> {
    pin!(Struct.method_with_inline_never()).poll(cx)
}

// CHECK-DAG: declare {{.*}}async_function0
// CHECK-DAG: declare {{.*}}method0
// CHECK-DAG: declare {{.*}}method_with_inline_never0
