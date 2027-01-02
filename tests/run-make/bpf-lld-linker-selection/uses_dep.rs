#![feature(no_core)]
#![no_core]
#![no_std]
#![no_main]

extern crate dep;
extern crate minicore;

#[unsafe(no_mangle)]
#[unsafe(link_section = "xdp")]
pub extern "C" fn prog() -> u32 {
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = "license")]
pub static LICENSE: [u8; 4] = *b"GPL\0";
