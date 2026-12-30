//! Regression tests for #168318: derive(Clone) fails to collapse into a copy in
//! the presence of ZST
//@ check-pass
//@ compile-flags: -Z unpretty=expanded

#[derive(Clone)]
pub enum HasUnit {
    A,
    B(u8),
}

#[derive(Clone)]
pub enum HasEmptyTuple {
    A(),
    B(u8),
}

#[derive(Clone)]
pub enum HasTupleWithZST {
    A(()),
    B(u8),
}

#[derive(Clone)]
pub enum HasEmptyStruct {
    A{},
    B(u8),
}

#[derive(Clone)]
pub enum HasStructWithZST {
    A{ f: () },
    B(u8),
}
