//@ run-rustfix
#![allow(dead_code)]
#![deny(dangling_pointers_from_temporaries)]

fn heap_size(_: &usize) -> usize {
    0
}

const F: *const fn(*const usize) -> usize =
    (&heap_size as *const fn(&usize) -> usize)
    //~^ ERROR casting
        as *const fn(*const usize) -> usize;

fn foo() {}
fn generic<T>(_: T) {}

struct S;
impl S {
    fn method(_: &u32) {}
}

fn main() {
    let _ = &foo as *const fn();
    //~^ ERROR casting
    let _ = &generic::<u32> as *const fn(u32);
    //~^ ERROR casting
    let _ = &<S>::method as *const for<'a> fn(&'a u32);
    //~^ ERROR casting

    let f = foo as fn();
    let _ = &f as *const fn();
}
