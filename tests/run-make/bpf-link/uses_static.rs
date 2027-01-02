#![feature(no_core)]
#![no_core]
#![no_std]
#![no_main]

extern crate minicore;

// CHECK-SYM:      R LICENSE
// CHECK-SYM-NEXT: t bc_helper
// CHECK-SYM-NEXT: T prog
// CHECK-SYM-NOT:  {{.}}

#[link(name = "bc_helper", kind = "static")]
unsafe extern "C" {
    fn bc_helper(p: *mut u32);
}

#[unsafe(no_mangle)]
#[unsafe(link_section = "xdp")]
pub extern "C" fn prog(ctx: *mut u32) -> u32 {
    unsafe { bc_helper(ctx) };
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = "license")]
pub static LICENSE: [u8; 4] = *b"GPL\0";
