#![crate_type = "dylib"]

#[track_caller]
#[inline(never)]
pub fn tracked() -> usize {
    1
}

#[track_caller]
pub fn generic_tracked<T>() -> usize {
    2
}

pub trait MyTrait {
    fn method(&self) -> usize;
}

pub struct S;

impl MyTrait for S {
    #[track_caller]
    #[inline(never)]
    fn method(&self) -> usize {
        3
    }
}

#[inline]
pub fn inlined_fn() -> usize {
    4
}
