//@ run-pass

#![feature(coroutines, coroutine_trait)]

use std::ops::Coroutine;

fn assert_coroutine<G: for <'a> Coroutine<'a>>(_: G) {
}

fn main() {
    assert_coroutine(#[coroutine] static || yield);
    assert_coroutine(Box::pin(#[coroutine] static || yield));
}
