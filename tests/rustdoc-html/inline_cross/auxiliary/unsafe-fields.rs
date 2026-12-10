#![allow(incomplete_features)]
#![feature(unsafe_fields)]

pub struct Struct {
    pub unsafe len: usize,
    pub ptr: *const u8,
    unsafe private: u32,
}

pub union Union {
    pub unsafe a: u8,
    pub b: u32,
}

pub enum Enum {
    Unsafe {
        unsafe field: u8,
    },
}
