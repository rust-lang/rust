#![feature(no_core)]
#![no_core]
#![no_std]
#![no_main]

extern crate minicore;

// Built with `-C llvm-args=-bpf-expand-memcpy-in-order`, which code generation uses.
// Without it, the copy starts from the last word.
//
// CHECK-LABEL: <cp>:
// CHECK:       = *(u64 *)(r2 + 0x0)
// CHECK:       = *(u64 *)(r2 + 0x8)
// CHECK:       = *(u64 *)(r2 + 0x10)
// CHECK:       = *(u64 *)(r2 + 0x18)
// CHECK:       = *(u64 *)(r2 + 0x20)
// CHECK:       = *(u64 *)(r2 + 0x28)
#[unsafe(no_mangle)]
#[unsafe(link_section = "xdp")]
pub extern "C" fn cp(dst: &mut [u64; 6], src: &[u64; 6]) {
    *dst = *src;
}

#[unsafe(no_mangle)]
#[unsafe(link_section = "license")]
pub static LICENSE: [u8; 4] = *b"GPL\0";
