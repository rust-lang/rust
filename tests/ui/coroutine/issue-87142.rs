//@ compile-flags: -Cdebuginfo=2
//@ build-pass

// Regression test for #87142
// This test needs the above flags and the "lib" crate type.

#![feature(impl_trait_in_assoc_type, coroutine_trait, coroutines)]
#![crate_type = "lib"]

use std::ops::Coroutine;

pub trait CoroutineProviderAlt<'a>: Sized {
    type Coro: Coroutine<'a, (), Return = (), Yield = ()>;

    fn start(ctx: Context<'a, Self>) -> Self::Coro;
}

pub struct Context<'a, G: 'static + CoroutineProviderAlt<'a>> {
    pub link: Box<G::Coro>,
}

impl<'a> CoroutineProviderAlt<'a> for () {
    type Coro = impl Coroutine<'a, (), Return = (), Yield = ()>;
    fn start(ctx: Context<'a, Self>) -> Self::Coro {
        #[coroutine]
        move || {
            match ctx {
                _ => (),
            }
            yield ();
        }
    }
}
