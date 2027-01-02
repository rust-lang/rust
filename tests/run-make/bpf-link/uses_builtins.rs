#![feature(no_core)]
#![no_core]
#![no_std]
#![no_main]

extern crate builtins;
extern crate minicore;

// `memset` is kept although nothing calls it: code generation could have.
//
// CHECK-SYM:      R LICENSE
// CHECK-SYM-NEXT: T copy
// CHECK-SYM-NEXT: t memcpy
// CHECK-SYM-NEXT: t memset
// CHECK-SYM-NOT:  {{.}}

// Too large to copy inline, so code generation calls `memcpy`.
#[unsafe(no_mangle)]
#[unsafe(link_section = "xdp")]
pub extern "C" fn copy(dst: &mut [u64; 512], src: &[u64; 512]) -> u32 {
    *dst = *src;
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = "license")]
pub static LICENSE: [u8; 4] = *b"GPL\0";
