//@ add-minicore
//@ no-prefer-dynamic
//@ compile-flags: -Zwhole-program-collection

// Stands in for the real `compiler_builtins`, which isn't part of a `no_core` crate graph.

#![crate_type = "rlib"]
#![feature(compiler_builtins, no_core)]
#![compiler_builtins]
#![no_core]

extern crate minicore;

#[unsafe(no_mangle)]
pub extern "C" fn __wpc_builtin() {}
