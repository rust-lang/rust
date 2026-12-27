#![deny(dead_code)]

trait Trait {
    type X;
    const X: u8; //~ ERROR associated constant `X` is never used
}

impl Trait for () {
    type X = u8;
    const X: u8 = 0;
}

fn check<T: Trait<X = u8>>() {}

fn main() {
    check::<()>();
}
