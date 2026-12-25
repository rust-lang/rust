//@ add-minicore
//@ needs-llvm-components: nvptx
//@ compile-flags: --target=nvptx64-nvidia-cuda --crate-type=rlib
//@ ignore-backends: gcc
#![no_core]
#![feature(no_core, lang_items)]

extern crate minicore;
use minicore::*;

extern "ptx-kernel" fn fu() {} //~ ERROR extern "ptx-kernel" ABI is experimental
//~^ WARN the ptx-kernel ABI is deprecated and will be removed in the future

trait T {
    extern "ptx-kernel" fn mu(); //~ ERROR extern "ptx-kernel" ABI is experimental
    //~^ WARN the ptx-kernel ABI is deprecated and will be removed in the future
    extern "ptx-kernel" fn dmu() {} //~ ERROR extern "ptx-kernel" ABI is experimental
    //~^ WARN the ptx-kernel ABI is deprecated and will be removed in the future
}

struct S;
impl T for S {
    extern "ptx-kernel" fn mu() {} //~ ERROR extern "ptx-kernel" ABI is experimental
    //~^ WARN the ptx-kernel ABI is deprecated and will be removed in the future
}

impl S {
    extern "ptx-kernel" fn imu() {} //~ ERROR extern "ptx-kernel" ABI is experimental
    //~^ WARN the ptx-kernel ABI is deprecated and will be removed in the future
}

type TAU = extern "ptx-kernel" fn(); //~ ERROR extern "ptx-kernel" ABI is experimental
//~^ WARN the ptx-kernel ABI is deprecated and will be removed in the future

extern "ptx-kernel" {} //~ ERROR extern "ptx-kernel" ABI is experimental
//~^ WARN the ptx-kernel ABI is deprecated and will be removed in the future
