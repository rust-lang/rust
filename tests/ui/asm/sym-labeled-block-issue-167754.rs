//@ check-pass
//@ needs-asm-support

#![allow(unused_labels)]

fn f<const N: usize>() {}

fn main() {
    unsafe {
        std::arch::asm!("/* {} */", sym f::<{ 'a: { 0 } }>);
    }
}
