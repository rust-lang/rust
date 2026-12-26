#![feature(no_core)]
#![no_core]
#![no_std]
#![no_main]

extern crate builtins;
extern crate minicore;

unsafe extern "C" {
    fn memcpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8;
}

// BPF targets are `no_builtins`, so linking doesn't take `memcpy` for the
// library function and replace the call with a copy.
//
// CHECK-LABEL: <copy8>:
// CHECK-NEXT:  r3 = 0x8
// CHECK-NEXT:  call
#[unsafe(no_mangle)]
#[unsafe(link_section = "xdp")]
pub extern "C" fn copy8(dst: *mut u8, src: *const u8) -> u32 {
    unsafe { memcpy(dst, src, 8) };
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = "license")]
pub static LICENSE: [u8; 4] = *b"GPL\0";
