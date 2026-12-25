//! Check that E0373 suggests `move` right before the arguments of a closure, or right after the
//! keywords of a block.

//@ edition: 2021
//@ run-rustfix

#![feature(closure_lifetime_binder, const_closures)]

macro_rules! block {
    ($body:block) => { async $body }; //~ ERROR async block may outlive the current function
}

const fn call<T: 'static>(value: T) {
    std::mem::forget(value);
}

const fn constant() {
    let x = 0;
    call(const || x); //~ ERROR closure may outlive the current function
}

fn main() {
    constant();

    let x = 0;
    call(for<'a> |y: &'a i32| -> i32 { x + y }); //~ ERROR closure may outlive the current function

    let text = String::new();
    call(async /* comment */ { println!("{text}") }); //~ ERROR async block may outlive the current function

    let text = String::new();
    call(block!({ println!("{text}") }));
}
