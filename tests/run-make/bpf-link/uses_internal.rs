#![feature(no_core)]
#![no_core]
#![no_std]
#![no_main]

extern crate internal;
extern crate minicore;

// CHECK-SYM:      R LICENSE
// CHECK-SYM-NEXT: t __rustc::internal_helper
// CHECK-SYM-NEXT: T prog
// CHECK-SYM-NOT:  {{.}}

#[unsafe(no_mangle)]
#[unsafe(link_section = "xdp")]
pub extern "C" fn prog(ctx: *mut u32) -> u32 {
    internal::internal_helper(ctx)
}

#[unsafe(no_mangle)]
#[unsafe(link_section = "license")]
pub static LICENSE: [u8; 4] = *b"GPL\0";
