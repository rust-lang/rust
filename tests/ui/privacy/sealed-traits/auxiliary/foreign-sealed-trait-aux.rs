//@ aux-build:foreign-sealed-trait-indirect-aux.rs

extern crate foreign_sealed_trait_indirect_aux as indirect;

mod private {
    pub trait Hidden {}
}

pub trait Sealed: private::Hidden {}
pub trait NotSealed: indirect::Super {}
