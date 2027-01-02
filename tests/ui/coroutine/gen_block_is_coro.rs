//@ edition: 2024
//@ compile-flags: --diagnostic-width=300
#![feature(coroutines, coroutine_trait, gen_blocks)]

use std::ops::Coroutine;

fn foo() -> impl Coroutine<'static, Yield = u32, Return = ()> { //~ ERROR: Coroutine<'static>` is not satisfied
    gen { yield 42 }
}

fn bar() -> impl Coroutine<'static, Yield = i64, Return = ()> { //~ ERROR: Coroutine<'static>` is not satisfied
    gen { yield 42 }
}

fn baz() -> impl Coroutine<'static, Yield = i32, Return = ()> { //~ ERROR: Coroutine<'static>` is not satisfied
    gen { yield 42 }
}

fn main() {}
