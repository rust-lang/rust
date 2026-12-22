//@ revisions: local domain global binary library
//@[binary] compile-flags: -Zcoherence-mode=domain=g
//@[library] compile-flags: -Zcoherence-mode=domain=g
//@[local] compile-flags: -Zcoherence-mode=domain=g
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ no-prefer-dynamic

#![crate_type = "rlib"]
#![feature(auto_traits)]

pub auto trait Auto {}
pub struct Key;
pub struct Generic<T>(pub T);

impl Key {
    pub fn existing(&self) -> u8 {
        0
    }
}

pub struct DomainType(pub u32);

impl DomainType {
    pub fn here(&self) -> u32 {
        self.0
    }
}

pub trait DomainTrait {}

pub trait Existing {}
impl Existing for u8 {}

pub trait Value {
    fn f(&self) -> u32;
}
