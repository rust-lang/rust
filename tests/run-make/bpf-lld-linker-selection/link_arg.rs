#![feature(no_core, link_arg_attribute)]
#![no_core]
#![no_std]
#![crate_type = "rlib"]

extern crate minicore;

#[link(kind = "link-arg", name = "--verbose")]
unsafe extern "C" {}
