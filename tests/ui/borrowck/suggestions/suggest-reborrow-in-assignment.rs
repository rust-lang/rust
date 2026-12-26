//@ run-rustfix
#![allow(unused)]

fn do_something<T>(_a: &mut T, _b: &mut T) {}

fn foo<T: Default>(r: &mut T) {
    let mut a = T::default();
    let b = r;
    do_something(&mut a, b);
    *r = a; //~ ERROR: use of moved value
}

fn main() {}
