//@ compile-flags: -Znext-solver
//@ edition: 2021
//! Regression test for <https://github.com/rust-lang/rust/issues/168050>.
//! We should talk about the mismatched signature instead of a missing `Fn` impl.

#![feature(coroutines, coroutine_trait)]

use std::ops::Coroutine;

fn takes_i32<F: Fn(i32)>(_: F) {}

fn takes_ref<F: Fn(&i32)>(_: F) {}

fn takes_async_i32<F: AsyncFn(i32)>(_: F) {}

fn takes_str(_: &str) {}

fn wrong_args() {
    takes_i32(|_: &str| {});
    //~^ ERROR type mismatch in closure arguments
    takes_i32(takes_str);
    //~^ ERROR type mismatch in function arguments
    takes_i32(|| {});
    //~^ ERROR closure is expected to take 1 argument, but it takes 0 arguments
    takes_i32(takes_str as fn(&str));
    //~^ ERROR type mismatch in function arguments
    takes_async_i32(async |_: &str| {});
    //~^ ERROR type mismatch in function arguments
}

// We should only emit a single error.
fn higher_ranked() {
    takes_ref(|_: i32| {});
    //~^ ERROR type mismatch in closure arguments
    let closure = |_: i32| {};
    takes_ref(closure);
    //~^ ERROR type mismatch in closure arguments
}

// We don't know the closure kind when checking `&closure`.
fn behind_reference() {
    let closure = |_: &str| {};
    takes_i32(&closure);
    //~^ ERROR type mismatch in closure arguments
}

fn coroutine() -> impl Coroutine<u8> {
    //~^ ERROR type mismatch in coroutine arguments
    #[coroutine]
    |_: ()| {}
}

// The arguments match here.
fn wrong_kind() {
    let mut x = 0;
    let only_fn_mut = move |y: i32| x += y;
    //~^ ERROR expected a closure that implements the `Fn` trait
    takes_i32(only_fn_mut);
}

// Changing the closure kind would not be enough here.
fn wrong_kind_and_args() {
    let mut x = 0;
    let only_fn_mut = move |y: &str| x += y.len();
    takes_i32(only_fn_mut);
    //~^ ERROR type mismatch in closure arguments
}

fn main() {}
