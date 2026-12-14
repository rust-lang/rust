//@ check-pass

#![feature(reborrow)]

use std::marker::{CoerceShared, Reborrow};

#[repr(u8)]
#[derive(Reborrow, CoerceShared)]
#[coerce_shared(Target<'a>)]
enum Source<'a> {
    A(&'a mut u8) = 1,
    B(&'a mut u16) = 2,
}

#[repr(u8)]
#[derive(Clone, Copy)]
enum Target<'a> {
    B(&'a u16) = 2,
    A(&'a u8) = 1,
}

fn read(value: Target<'_>) -> u16 {
    match value {
        Target::A(value) => u16::from(*value),
        Target::B(value) => *value,
    }
}

fn main() {
    let a = Source::A(&mut 11);
    let b = Source::B(&mut 257);
    assert_eq!(read(a), 11);
    assert_eq!(read(b), 257);
    assert_eq!(read(a), 11);
    assert_eq!(read(b), 257);
}
