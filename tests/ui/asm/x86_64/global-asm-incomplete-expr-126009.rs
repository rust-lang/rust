//! Regression test for <https://github.com/rust-lang/rust/issues/126009>.
//! An incomplete expression in `global_asm!` used to crash LLVM with
//! "SmallVector unable to grow" instead of reporting an error.

//@ add-minicore
//@ build-fail
//@ compile-flags: --target x86_64-unknown-linux-gnu -Ccodegen-units=1 -Cembed-bitcode=false -Clto=no
//@ needs-llvm-components: x86
//@ ignore-backends: gcc

#![crate_type = "lib"]
#![feature(no_core)]
#![no_core]

extern crate minicore;
use minicore::*;

global_asm!("i-");

//~? ERROR unknown token in expression
