//@ edition: 2024
//@ revisions: next old
//@[next] compile-flags: -Znext-solver
#![feature(coroutines, yield_expr, unsafe_unpin, freeze, unsafe_pinned)]

use std::marker::{Freeze, UnsafeUnpin};

fn require_unpin<T: UnsafeUnpin>(_x: T) {}
fn require_freeze<T: Freeze>(_x: T) {}

fn make_coro_with_unsafe_pinned() -> impl Sized {
    #[coroutine]
    |a: u8| {
        let c = std::pin::UnsafePinned::new(0);
        yield ();
        dbg!(c);
    }
}

fn main() {
    require_unpin(async {}); //~ERROR: is not satisfied
    require_freeze(async {}); //~ERROR: is not satisfied
    require_unpin(
        #[coroutine]
        static |a: u8| {
            //~^ERROR: is not satisfied
            yield ();
        },
    );
    require_freeze(
        #[coroutine]
        static |a: u8| {
            //~^ERROR: is not satisfied
            yield ();
        },
    );
    // Also test movable coroutine with "bad" field. Needs separate helper to avoid query cycle.
    // Auto traits leak out of `impl Sized` so we can still check whether they are present.
    require_unpin(make_coro_with_unsafe_pinned());
    //~^ERROR: is not satisfied
    require_freeze(make_coro_with_unsafe_pinned());
    //~^ERROR: is not satisfied
}
