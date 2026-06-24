//@ compile-flags: -Z public-api-hash

#![crate_name = "dep"]
#![crate_type = "rlib"]
#![allow(dead_code)]

pub trait T {
    fn m(&self);
}
pub struct S;

pub fn anchor() {}

#[cfg(any(bpass2))]
impl T for S {
    fn m(&self) {}
}

#[cfg(any(bfail3))]
trait T2 {
    fn m(&self);
}

#[cfg(any(bfail3))]
impl T for S {
    fn m(&self) {}
}
