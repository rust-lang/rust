//@ run-rustfix
// Issue #81772.
#![allow(unused)]
struct Wrapped<T> { value: T }

fn test(value: &mut i32) {
    let _w = Wrapped { value: value };
    *value += 1; //~ ERROR: use of moved value
    let _w = Wrapped { value };
    *value += 1; //~ ERROR: use of moved value
}

fn main() {
    test(&mut 0);
}
