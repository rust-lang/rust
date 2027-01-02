//@ edition: 2024
//@ revisions: classic captures_only
//@ dont-check-compiler-stdout
//@ [classic] check-pass
//@ [classic] compile-flags: -Z pack-coroutine-layout=classic -Z print-type-sizes
//@ [captures_only] check-pass
//@ [captures_only] compile-flags: -Z pack-coroutine-layout=captures-only -Z print-type-sizes
//[captures_only]~? WARN `-Z pack-coroutine-layout=captures-only` is incomplete and futures may malfunction

#![feature(async_fn_traits)]
#![crate_type = "lib"]

use std::ops::{AsyncFn, AsyncFnOnce};

fn touch<T>(_: &T) {}
fn consume<T>(_: T) {}

#[allow(dead_code)]
#[derive(Clone, Copy)]
#[repr(align(8))]
struct Aligned8([u8; 8]);

async fn consume_then_suspend(x: [u8; 64]) {
    consume(x);
    let y = [0u8; 64];
    core::future::pending::<()>().await;
    touch(&y);
}

async fn aligned_upvar_and_suspend(x: Aligned8) {
    consume(x);
    let y = Aligned8([0; 8]);
    core::future::pending::<()>().await;
    touch(&y);
}

async fn no_suspend(x: [u8; 64]) {
    touch(&x);
}

async fn zero_upvars() {
    let y = [0u8; 32];
    core::future::pending::<()>().await;
    touch(&y);
}

const fn return_size_1<A, R>(_: fn(A) -> R) -> usize {
    std::mem::size_of::<R>()
}

const fn return_size_0<R>(_: fn() -> R) -> usize {
    std::mem::size_of::<R>()
}

const fn async_closure_fut_size<F: AsyncFnOnce()>(_: &F) -> usize {
    std::mem::size_of::<F::CallOnceFuture>()
}

const fn async_closure_arg_fut_size<'a, F: AsyncFn([u8; 64]) + 'a>(_: &'a F) -> (usize, usize) {
    (std::mem::size_of::<F::CallOnceFuture>(), std::mem::size_of::<F::CallRefFuture<'a>>())
}

const _: () = {
    assert!(return_size_1(no_suspend) == 65);
    assert!(return_size_0(zero_upvars) == 33);
};

#[cfg(classic)]
const _: () = {
    assert!(return_size_1(consume_then_suspend) == 129);
    assert!(return_size_1(aligned_upvar_and_suspend) == 24);
};

#[cfg(captures_only)]
const _: () = {
    assert!(return_size_1(consume_then_suspend) == 65);
    assert!(return_size_1(aligned_upvar_and_suspend) == 16);
};

const _: () = {
    let x = [0u8; 64];
    let c = async move || {
        touch(&x);
        let y = [0u8; 64];
        core::future::pending::<()>().await;
        touch(&y);
    };
    let size = async_closure_fut_size(&c);
    #[cfg(classic)]
    assert!(size == 129);
    #[cfg(captures_only)]
    assert!(size == 65);
};

const _: () = {
    let x = [0u8; 64];
    let c = async |arg: [u8; 64]| {
        touch(&x);
        consume(arg);
        let y = [0u8; 64];
        core::future::pending::<()>().await;
        touch(&y);
    };
    let (once_size, ref_size) = async_closure_arg_fut_size(&c);
    assert!(once_size == ref_size);
    #[cfg(classic)]
    assert!(once_size >= 129);
    #[cfg(captures_only)]
    assert!(once_size < 128);
};
