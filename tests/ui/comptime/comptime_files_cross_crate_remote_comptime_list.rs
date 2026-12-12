//! This scenario tests that we do not allow reading comptime files from another

//@aux-build:foreign_assoc_const.rs
//@ dont-require-annotations: ERROR

extern crate foreign_assoc_const;

const _: () = {
    let _ = foreign_assoc_const::LetterFileReader::<b'N'>::CONTENT;

    let _ = foreign_assoc_const::LetterFileReader::<b'P'>::CONTENT;
    // ERROR: not allowed to read `../files/P`: not whitelisted
};

fn main() {}
