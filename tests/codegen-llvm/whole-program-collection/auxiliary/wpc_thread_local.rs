//@ add-minicore
//@ no-prefer-dynamic
//@ compile-flags: --target x86_64-pc-windows-msvc -Zwhole-program-collection
//@ needs-llvm-components: x86

#![feature(no_core, thread_local)]
#![crate_type = "rlib"]
#![no_core]

extern crate minicore;

#[thread_local]
pub static mut THREAD_LOCAL: u32 = 0;
