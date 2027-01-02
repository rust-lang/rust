//@ edition:2015..2021
//@ compile-flags: -Z print-type-sizes --crate-type=lib
//@ build-pass
//@ no-pass-override (codegen affects -Zprint-type-sizes)

#![feature(coroutines, coroutine_trait)]

use std::ops::Coroutine;

fn coroutine<const C: usize>(
    array: [u8; C],
) -> impl for<'a> Coroutine<'a, Yield = (), Return = ()> {
    #[coroutine]
    move |()| {
        yield ();
        let _ = array;
    }
}

pub fn foo() {
    let _ = coroutine([0; 8192]);
}
