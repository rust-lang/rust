//! Regression test for <https://github.com/rust-lang/rust/issues/166990>.
//! `elseif`, `elsif` and `elif` should suggest `else if`, not `else`.
//@ run-rustfix

#![allow(dead_code)]

fn a(n: i32) {
    if n > 1 {
    } elseif n == 1 {
    //~^ ERROR misspelled `else if`
    }
}

fn b(n: i32) {
    if n > 1 {
    } elsif n == 1 {
    //~^ ERROR misspelled `else if`
    }
}

fn c(n: i32) {
    if n > 1 {
    } elif n == 1 {
    //~^ ERROR misspelled `else if`
    }
}

fn d(a: bool, b: bool) -> i32 {
    let x = if a { 1 } elseif b { 2 } else { 3 };
    //~^ ERROR misspelled `else if`
    x
}

fn main() {}
