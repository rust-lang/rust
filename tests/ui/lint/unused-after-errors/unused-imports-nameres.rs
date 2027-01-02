//! Code from https://github.com/rust-lang/rust/issues/118303

#![deny(unused_imports)]

// No unused_imports because due to the nameres error, we don’t know this isn’t intended to be used.
use std::ops::ControlFlow::{self, Continue, Break};
use std::cmp::Ordering::*;

fn chain_less(a: &u32, other: &u32) -> ControlFlow<bool> {
    match a.partial_cmp(other) {
        None => Break(false),
        Some(Less) => Break(true),
        Some(Equal) => Contine(()),
        //~^ ERROR: cannot find function
        Some(Greater) => Break(false),
    }
}

fn main() {}
