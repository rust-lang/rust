#![feature(no_core)]
#![no_core]
#![no_std]
#![no_main]

extern crate minicore;

unsafe extern "C" {
    fn sink(p: *mut [u64; 512]);
}

// 4 KiB on the stack, twice the 2048 bytes that BPF allows.
#[unsafe(no_mangle)]
#[unsafe(link_section = "xdp")]
pub extern "C" fn big() -> u32 {
    let mut a = [0u64; 512];
    unsafe { sink(&raw mut a) };
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = "license")]
pub static LICENSE: [u8; 4] = *b"GPL\0";
