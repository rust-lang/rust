#![feature(no_core)]
#![no_core]
#![no_std]
#![no_main]

extern crate minicore;
extern crate static_dep;

// CHECK-SYM:      R LICENSE
// CHECK-SYM-NEXT: t bc_helper
// CHECK-SYM-NEXT: T prog
// CHECK-SYM-NOT:  {{.}}

// The library isn't linked if its `cfg` doesn't hold.
//
// CHECK-CFG:      R LICENSE
// CHECK-CFG-NEXT: U bc_helper
// CHECK-CFG-NEXT: T prog
// CHECK-CFG-NOT:  {{.}}

#[unsafe(no_mangle)]
#[unsafe(link_section = "xdp")]
pub extern "C" fn prog(ctx: *mut u32) -> u32 {
    static_dep::helper(ctx);
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = "license")]
pub static LICENSE: [u8; 4] = *b"GPL\0";
