//@ compile-flags: --emit metadata
#![feature(coroutines, coroutine_trait)]

use std::marker::Unpin;
use std::ops::Coroutine;

pub fn g<'a>() -> impl Coroutine<'a, (), Yield = (), Return = ()> {
    #[coroutine]
    || {
        yield;
    }
}
