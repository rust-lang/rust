#![feature(reborrow)]

use std::marker::{CoerceShared, Reborrow};

#[repr(u8)]
#[derive(Reborrow, CoerceShared)] //~ ERROR implementing `CoerceShared` requires source and target types to use the same field style
#[coerce_shared(Target<'a>)]
enum Source<'a> {
    A(&'a mut u8) = 1,
    B(&'a mut u16) = 2,
}

#[repr(u8)]
#[derive(Clone, Copy)]
enum Target<'a> {
    B(&'a u16) = 3,
    A(&'a u8) = 1,
}

fn main() {}
