//@ revisions: default enable disable
//@ add-minicore
//@ compile-flags: --target=riscv32e-unknown-none-elf
//@[enable] compile-flags: -Ctarget-feature=+i
//@[disable] compile-flags: -Ctarget-feature=-i
//@ needs-llvm-components: riscv

// default: "target-features"="+e,+forced-atomics,+relax"
// enable: "target-features"="+e,+forced-atomics,+relax,-e"
// disable: "target-features"="+e,+forced-atomics,+relax,+e"

#![feature(no_core)]
#![crate_type = "lib"]
#![no_core]

extern crate minicore;
use minicore::*;

#[inline(never)]
pub fn f() {}
