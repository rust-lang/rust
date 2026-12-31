//@ edition: 2024
//@ compile-flags: -Copt-level=0

#![crate_type = "lib"]

pub struct Struct;

pub trait Trait {
    async fn trait_method(&self) -> u32;
}

pub async fn function() -> u32 {
    1
}

impl Struct {
    pub async fn method(&self) -> u32 {
        2
    }

    pub async fn generic_method<T>(&self, _x: T) -> u32 {
        3
    }
}

impl Trait for Struct {
    async fn trait_method(&self) -> u32 {
        4
    }
}
