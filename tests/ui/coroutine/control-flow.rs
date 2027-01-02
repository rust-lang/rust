//@ run-pass

//@ revisions: default nomiropt
//@[nomiropt]compile-flags: -Z mir-opt-level=0

#![feature(coroutines, coroutine_trait)]

use std::ops::{CoroutineState, Coroutine};
use std::pin::Pin;

fn finish<T, R>(mut amt: usize, mut t: T) -> R
    where T: for<'a> Coroutine<'a, (), Yield = (), Return = R> + Unpin,
{
    loop {
        match Pin::new(&mut t).resume(()) {
            CoroutineState::Yielded(()) => amt = amt.checked_sub(1).unwrap(),
            CoroutineState::Complete(ret) => {
                assert_eq!(amt, 0);
                return ret
            }
        }
    }

}

fn main() {
    finish(1, #[coroutine] || yield);
    finish(8, #[coroutine] || {
        for _ in 0..8 {
            yield;
        }
    });
    finish(1, #[coroutine] || {
        if true {
            yield;
        } else {
        }
    });
    finish(1, #[coroutine] || {
        if false {
        } else {
            yield;
        }
    });
    finish(2, #[coroutine] || {
        if { yield; false } {
            yield;
            panic!()
        }
        yield
    });
}
