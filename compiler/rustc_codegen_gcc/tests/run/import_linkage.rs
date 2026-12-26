// Compiler:
//
// Run-time:
//   status: 0

// Checks the `#[linkage]` flavours an `extern` static can be imported with, against the symbols
// `tests/c/import_linkage.c` defines.
//
// The value of such an import is the address of the symbol rather than its contents, which is why
// the types are pointers: an `extern_weak` import of a symbol nobody defines reads as null instead
// of failing the link.

#![feature(linkage, no_core, rustc_private)]
#![no_std]
#![no_core]
#![no_main]

extern crate mini_core;
use mini_core::*;

extern "C" {
    #[linkage = "available_externally"]
    static mut available_externally_value: Weak<i32>;
    #[linkage = "linkonce"]
    static mut linkonce_value: Weak<i32>;
    #[linkage = "linkonce_odr"]
    static mut linkonce_odr_value: Weak<i32>;
    #[linkage = "weak"]
    static mut weak_value: Weak<i32>;
    #[linkage = "weak_odr"]
    static mut weak_odr_value: Weak<i32>;
    #[linkage = "extern_weak"]
    static mut extern_weak_value: Weak<i32>;

    // Nothing defines this one, so it stays null instead of breaking the link.
    #[linkage = "extern_weak"]
    static mut undefined_value: Weak<i32>;
}

#[no_mangle]
extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    unsafe {
        if *(&raw mut available_externally_value).as_ptr() != 2 {
            return 2;
        }
        if *(&raw mut linkonce_value).as_ptr() != 3 {
            return 3;
        }
        if *(&raw mut linkonce_odr_value).as_ptr() != 4 {
            return 4;
        }
        if *(&raw mut weak_value).as_ptr() != 5 {
            return 5;
        }
        if *(&raw mut weak_odr_value).as_ptr() != 6 {
            return 6;
        }
        if *(&raw mut extern_weak_value).as_ptr() != 8 {
            return 8;
        }
        if (&raw mut undefined_value).as_ptr() as usize != 0 {
            return 10;
        }
    }
    0
}
