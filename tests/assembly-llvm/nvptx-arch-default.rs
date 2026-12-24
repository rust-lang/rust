//@ assembly-output: emit-asm
//@ compile-flags: --crate-type cdylib
//@ only-nvptx64
//@ no-prefer-dynamic

#![no_std]

//@ aux-build: breakpoint-panic-handler.rs
extern crate breakpoint_panic_handler;

// Verify default arch with llvm-bitcode-linker.
// CHECK: .version 7.0
// CHECK: .target sm_70
// CHECK: .address_size 64
