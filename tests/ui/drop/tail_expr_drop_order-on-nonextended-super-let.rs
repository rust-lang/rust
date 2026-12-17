//! `tail_expr_drop_order` works on the initializer temporary of a non-extended `super let`
//! statement binding by ref. In a normal `let` statement, that would lifetime-extend the initialzer
//! and bypass checking whether it's temporary scope is future-incompatible. But for non-extended
//! `super let`, binding by ref doesn't change the initializer's temporary scope, so we still check.
//@ edition: 2021

#![feature(super_let)]
#![deny(tail_expr_drop_order)]

struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) { println!("{}", self.0); }
}

fn check() -> usize {
    let _local = D("local");
    std::hint::black_box({
        super let ref r = D("temp");
        //~^ ERROR: relative drop order changing in Rust 2024 [tail_expr_drop_order]
        //~| WARN: this changes meaning in Rust 2024
        r.0.len()
    })
}

fn main() { let _ = check(); }
