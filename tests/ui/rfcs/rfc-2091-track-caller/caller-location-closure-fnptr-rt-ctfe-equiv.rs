// Ensure that `#[track_caller]` closures coerced to function pointers or reified
// via `FnOnce::call_once` inside a `const fn` produce identical `Location::caller()`
// values in const and runtime contexts.

//@ run-pass
//@ compile-flags: -Z unleash-the-miri-inside-of-you

#![feature(stmt_expr_attributes)]
#![feature(closure_track_caller)]
#![feature(const_closures)]
#![feature(unboxed_closures)]
#![feature(fn_traits)]

use std::panic::Location;

type L = &'static Location<'static>;

struct NonCopy(i32);

const fn eval_closures() -> (L, (i32, L), (i32, L), (i32, L)) {
    let unit_ptr: fn() = #[track_caller] const || {
        let _ = Location::caller();
    };
    unit_ptr();

    let zero_ptr: fn() -> L = #[track_caller] const || Location::caller();
    let loc0 = zero_ptr();

    let arg_ptr: fn(i32) -> (i32, L) =
        #[track_caller] const |x: i32| (x + 1, Location::caller());
    let res1 = arg_ptr(41);

    let closure = #[track_caller] const |x: i32| (x + 2, Location::caller());
    let reified_ptr: extern "rust-call" fn(_, (i32,)) -> (i32, L) = FnOnce::call_once;
    let res2 = reified_ptr(closure, (40,));

    let captured = NonCopy(30);
    let once_closure = #[track_caller] const move |x: i32| {
        let NonCopy(n) = captured;
        (n + x, Location::caller())
    };
    let once_ptr: extern "rust-call" fn(_, (i32,)) -> (i32, L) = FnOnce::call_once;
    let res3 = once_ptr(once_closure, (12,));

    (loc0, res1, res2, res3)
}

fn assert_loc_eq(rt: L, ct: L) {
    assert_ne!(rt.file(), file!());
    assert_eq!(
        (rt.file(), rt.line(), rt.column()),
        (ct.file(), ct.line(), ct.column()),
    );
}

fn main() {
    const CONSTANT: (L, (i32, L), (i32, L), (i32, L)) = eval_closures();
    let runtime = eval_closures();

    assert_loc_eq(runtime.0, CONSTANT.0);

    assert_eq!(runtime.1.0, 42);
    assert_eq!(CONSTANT.1.0, 42);
    assert_loc_eq(runtime.1.1, CONSTANT.1.1);

    assert_eq!(runtime.2.0, 42);
    assert_eq!(CONSTANT.2.0, 42);
    assert_loc_eq(runtime.2.1, CONSTANT.2.1);

    assert_eq!(runtime.3.0, 42);
    assert_eq!(CONSTANT.3.0, 42);
    assert_loc_eq(runtime.3.1, CONSTANT.3.1);
}

//~? WARN skipping const checks
