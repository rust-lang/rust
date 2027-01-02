//@ edition: 2024
//@ compile-flags: -Copt-level=3 -Zcross-crate-inline-threshold=never

#![crate_type = "lib"]

pub struct Struct;

pub async fn async_function() -> u32 {
    1
}

impl Struct {
    pub async fn method(&self) -> u32 {
        2
    }

    #[inline(never)]
    pub async fn method_with_inline_never(&self) -> u32 {
        3
    }

    #[inline]
    pub async fn method_with_inline(&self) -> u32 {
        4
    }
}
