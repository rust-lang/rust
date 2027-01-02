//! `x87` is a required target feature on some x86 targets, but not on this one as this one
//! uses soft-floats. So ensure disabling the target feature here (which is a NOP) does
//! not trigger a warning.
//@ compile-flags: --target=x86_64-unknown-none --crate-type=lib
//@ needs-llvm-components: x86
//@ compile-flags: -Zunstable-target-features -Ctarget-feature=-x87
//@ build-pass
//@ add-minicore
#![feature(no_core)]
#![no_core]

extern crate minicore;
use minicore::*;
