//@ check-pass
//@ ignore-backends: gcc
//@ add-minicore
//@ edition: 2024
//@ compile-flags: --target nvptx64-nvidia-cuda
//@ needs-llvm-components: nvptx

#![feature(no_core, abi_ptx)]
#![no_core]
#![crate_type = "lib"]

extern crate minicore;
use minicore::*;

#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn mangled_kernel() {}
//~^ WARN the ptx-kernel ABI is deprecated and will be removed in the future
