#![crate_type = "dylib"]

#[track_caller]
#[inline(never)]
pub fn tracked() {}

pub trait MyTrait {
    fn method(&self);
}

pub struct S;

impl MyTrait for S {
    #[track_caller]
    #[inline(never)]
    fn method(&self) {}
}

#[inline]
pub fn inlined_fn() {}
