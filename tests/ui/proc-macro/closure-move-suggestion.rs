//! Check that E0373 only suggests where to add `move` if the source has the closure or block there.
//! A proc macro can put its closure anywhere.

//@ proc-macro: closure-move-suggestion.rs
//@ edition: 2021

use closure_move_suggestion::{closure, fn_to_block, spanned_block, spanned_closure};

macro_rules! nested {
    ($($input:tt)*) => { spanned_closure!($($input)*) };
}

fn call<T: 'static>(_: T) {}
fn generate(_: &i32) {}

fn main() {
    let x = 0;
    call(closure!(generate(&x))); //~ ERROR closure may outlive the current function
    call(spanned_closure!(generate(&x))); //~ ERROR closure may outlive the current function
    call(spanned_closure!(async move { generate(&x) })); //~ ERROR closure may outlive the current function
    call(nested!(generate(&x))); //~ ERROR closure may outlive the current function

    call(spanned_block!(generate(&x))); //~ ERROR async block may outlive the current function
    call(spanned_block!(loop { generate(&x) })); //~ ERROR async block may outlive the current function
    call(spanned_block!(async move { generate(&x) })); //~ ERROR async block may outlive the current function

    // The input has a closure or block of its own, which is not the one that needs `move`.
    call(spanned_closure!(|_: i32| generate(&x))); //~ ERROR closure may outlive the current function
    call(spanned_closure!(async { generate(&x) })); //~ ERROR closure may outlive the current function
    call(spanned_block!(async { generate(&x) })); //~ ERROR async block may outlive the current function
    call(fn_to_block!(async fn f() { generate(&x) })); //~ ERROR async block may outlive the current function
}
