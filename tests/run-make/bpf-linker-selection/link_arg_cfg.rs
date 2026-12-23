#![feature(no_core, link_arg_attribute, link_cfg)]
#![no_core]
#![no_std]
#![crate_type = "rlib"]

extern crate minicore;

#[link(kind = "link-arg", name = "--btf", cfg(target_arch = "x86_64"))]
unsafe extern "C" {}
