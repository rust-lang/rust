//@ check-pass

#![deny(dead_code)]

#![feature(gca_min_const_items)]
#![expect(incomplete_features)]

trait Super {
    #[rustc_always_gca]
    const X: u8;
}
impl Super for () {
    const X: u8 = std::gca!(0);
}

trait Sub: Super {}
impl Sub for () {}

fn take<T: Sub<X = 0u8>>() {}
fn main() {
    take::<()>();
}
