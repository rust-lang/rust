//@ run-pass
//@ edition:2021
//@ revisions: default mir-opt
//@[mir-opt] compile-flags: -Zmir-opt-level=4

#![feature(stmt_expr_attributes)]
#![feature(closure_track_caller)]
#![feature(unboxed_closures)]
#![feature(fn_traits)]
#![feature(coroutine_trait)]
#![feature(coroutines)]
#![feature(async_fn_track_caller)]

use std::future::Future;
use std::ops::{Coroutine, CoroutineState};
use std::panic::Location;
use std::pin::pin;
use std::task::{Context, Poll, Waker};

type Loc = &'static Location<'static>;

fn call_fn_ptr<T, A, R>(target: T, f: fn(T, A) -> R, arg: A) -> R {
    f(target, arg)
}

fn call_rust_call_fn_ptr<T, R>(
    target: T,
    f: extern "rust-call" fn(T, (i32,)) -> R,
    arg: i32,
) -> R {
    f(target, (arg,))
}

fn test_closure_fn_ptr() {
    let unit_ptr: fn() = #[track_caller] || {
        let loc = Location::caller();
        assert_ne!(loc.file(), file!());
    };
    unit_ptr();

    let loc_ptr: fn() -> Loc = #[track_caller] || Location::caller();
    assert_ne!(loc_ptr().file(), file!());

    let named = #[track_caller] || Location::caller();
    let named_ptr: fn() -> Loc = named;
    assert_ne!(named_ptr().file(), file!());

    let with_args: fn(i32, &str) -> (i32, Loc) =
        #[track_caller] |x: i32, s: &str| (x + s.len() as i32, Location::caller());
    let (sum, loc) = with_args(10, "hello");
    assert_eq!(sum, 15);
    assert_ne!(loc.file(), file!());

    let unsafe_unit: unsafe fn() = #[track_caller] || {
        assert_ne!(Location::caller().file(), file!());
    };
    unsafe { unsafe_unit() };

    let unsafe_with_arg: unsafe fn(i32) -> (i32, Loc) =
        #[track_caller] |x: i32| (x * 2, Location::caller());
    let (doubled, loc) = unsafe { unsafe_with_arg(21) };
    assert_eq!(doubled, 42);
    assert_ne!(loc.file(), file!());
}

fn test_reified_fn_traits() {
    let mut fn_closure = #[track_caller] |x: i32| (x + 1, Location::caller());
    let (val, loc) = call_rust_call_fn_ptr(&fn_closure, Fn::call, 41);
    assert_eq!(val, 42);
    assert_ne!(loc.file(), file!());

    let (val, loc) = call_rust_call_fn_ptr(&mut fn_closure, FnMut::call_mut, 42);
    assert_eq!(val, 43);
    assert_ne!(loc.file(), file!());

    let (val, loc) = call_rust_call_fn_ptr(fn_closure, FnOnce::call_once, 43);
    assert_eq!(val, 44);
    assert_ne!(loc.file(), file!());

    let mut acc = 10;
    let mut mut_closure = #[track_caller] |x: i32| {
        acc += x;
        (acc, Location::caller())
    };
    let (val, loc) = call_rust_call_fn_ptr(&mut mut_closure, FnMut::call_mut, 5);
    assert_eq!(val, 15);
    assert_ne!(loc.file(), file!());

    let (val, loc) = call_rust_call_fn_ptr(mut_closure, FnOnce::call_once, 7);
    assert_eq!(val, 22);
    assert_ne!(loc.file(), file!());

    let owned = String::from("abc");
    let once_closure = #[track_caller] move |x: i32| {
        let len = owned.len() as i32;
        drop(owned);
        (x + len, Location::caller())
    };
    let (val, loc) = call_rust_call_fn_ptr(once_closure, FnOnce::call_once, 39);
    assert_eq!(val, 42);
    assert_ne!(loc.file(), file!());
}

fn test_reified_coroutine_and_future() {
    let coro = #[track_caller] #[coroutine] |x: i32| {
        let loc1 = Location::caller();
        let y = yield (x + 1, loc1);
        (y + 1, Location::caller())
    };
    let mut pinned = pin!(coro);
    match call_fn_ptr(pinned.as_mut(), Coroutine::resume, 10) {
        CoroutineState::Yielded((val, loc)) => {
            assert_eq!(val, 11);
            assert_ne!(loc.file(), file!());
        }
        CoroutineState::Complete(_) => unreachable!(),
    }
    match call_fn_ptr(pinned.as_mut(), Coroutine::resume, 20) {
        CoroutineState::Complete((val, loc)) => {
            assert_eq!(val, 21);
            assert_ne!(loc.file(), file!());
        }
        CoroutineState::Yielded(_) => unreachable!(),
    }

    let mut cx = Context::from_waker(Waker::noop());

    let fut = #[track_caller] async { Location::caller() };
    let mut pinned_fut = pin!(fut);
    match call_fn_ptr(pinned_fut.as_mut(), Future::poll, &mut cx) {
        Poll::Ready(loc) => assert_ne!(loc.file(), file!()),
        Poll::Pending => unreachable!(),
    }

    let async_closure = #[track_caller] async || Location::caller();
    let fut = async_closure();
    let mut pinned_fut = pin!(fut);
    match call_fn_ptr(pinned_fut.as_mut(), Future::poll, &mut cx) {
        Poll::Ready(loc) => assert_ne!(loc.file(), file!()),
        Poll::Pending => unreachable!(),
    }

    let owned = String::from("async");
    let async_once = #[track_caller] async move || {
        let len = owned.len();
        drop(owned);
        (len, Location::caller())
    };
    let fut = async_once();
    let mut pinned_fut = pin!(fut);
    match call_fn_ptr(pinned_fut.as_mut(), Future::poll, &mut cx) {
        Poll::Ready((len, loc)) => {
            assert_eq!(len, 5);
            assert_ne!(loc.file(), file!());
        }
        Poll::Pending => unreachable!(),
    }
}

fn main() {
    test_closure_fn_ptr();
    test_reified_fn_traits();
    test_reified_coroutine_and_future();
}
