#![feature(no_core, link_arg_attribute)]
#![no_core]
#![no_std]
#![no_main]

extern crate minicore;

#[link(kind = "link-arg", name = "--verbose")]
unsafe extern "C" {}

#[unsafe(no_mangle)]
#[unsafe(link_section = "xdp")]
pub extern "C" fn prog() -> u32 {
    0
}
