#![feature(explicit_tail_calls)]
#![expect(incomplete_features)]

extern "C" fn g(_: i32) {}

unsafe extern "C" fn f(x: i32, _: ...) {
    become g(x)
    //~^ ERROR tail-calls are not allowed in c-variadic functions
}

fn main() {}
