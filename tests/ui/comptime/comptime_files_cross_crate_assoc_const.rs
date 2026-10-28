//@aux-build:foreign_assoc_const.rs
//@ check-pass

extern crate foreign_assoc_const;

const _: () = {
    let content = foreign_assoc_const::LetterFileReader::<b'N'>::CONTENT;
    assert!(content[0] == b'5');
    assert!(content.len() == 1);
};

fn main() {}
