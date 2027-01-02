//! This scenario verifies that we cannot read files as const evaluation time
//! using a foreign crate's constant, even if we allowed it in our current crate.

//@aux-build:foreign_assoc_const.rs
//@ compile-flags: -Z experimental-comptime-files=files/P
//@ dont-require-annotations: ERROR

extern crate foreign_assoc_const;

const _: () = {
    let _ = foreign_assoc_const::LetterFileReader::<b'P'>::CONTENT;
    // ERROR: not allowed to read `../files/P`: not whitelisted
};

fn main() {}
