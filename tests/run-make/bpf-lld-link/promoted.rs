#![feature(no_core)]
#![no_core]
#![no_std]
#![crate_type = "rlib"]

extern crate minicore;

// Built with two codegen units. With `-Z thinlto`, ThinLTO imports `fast` into
// the codegen unit of `entry` and makes `slow` global under a new name for it.

pub mod a {
    #[inline(never)]
    fn slow(p: *mut u32) {
        unsafe { *p = 7 }
    }

    pub fn fast(p: *mut u32) {
        slow(p)
    }
}

pub mod b {
    pub fn entry(p: *mut u32) {
        crate::a::fast(p)
    }
}
