//! Regression test for <https://github.com/rust-lang/rust/issues/166990>.
//! `elseif`, `elsif` and `elif` should suggest `else if`, not `else`.

fn a(n: i32) {
    if n > 1 {
    } elseif n == 1 {
    //~^ ERROR expected one of
    }
}

fn b(n: i32) {
    if n > 1 {
    } elsif n == 1 {
    //~^ ERROR expected one of
    }
}

fn c(n: i32) {
    if n > 1 {
    } elif n == 1 {
    //~^ ERROR expected one of
    }
}

fn main() {}
