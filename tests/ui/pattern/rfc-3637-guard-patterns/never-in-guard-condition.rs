// Regression test for https://github.com/rust-lang/rust/issues/165169
//
// NOTE: this should *not* compile (as the `x` local is not initialized, even though used),
// but currently does due to guard patterns not being lowered to MIR.

//@ check-pass

#![feature(guard_patterns)]

fn main() {
    let x: !;
    match 1 {
        ((y if x)) => {}
        _ => {}
    }
}
