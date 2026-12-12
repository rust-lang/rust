//@ revisions: x86 riscv_disable_e riscv_enable_e
//@[x86] compile-flags: -Ctarget-feature=+rdrnd,-pclmul --target=x86_64-unknown-linux-gnu
//@[x86] needs-llvm-components: x86
//@[riscv_disable_e] compile-flags: -Ctarget-feature=-e --target=riscv32e-unknown-none-elf
//@[riscv_disable_e] needs-llvm-components: riscv
//@[riscv_enable_e] compile-flags: -Ctarget-feature=+e --target=riscv32e-unknown-none-elf
//@[riscv_enable_e] needs-llvm-components: riscv
//@ build-pass
//@ compile-flags: --crate-type=rlib

#![feature(no_core)]
#![no_core]

//[x86]~? WARN unknown and unstable feature specified for `-Ctarget-feature`: `rdrnd`
//[x86]~? WARN unknown and unstable feature specified for `-Ctarget-feature`: `pclmul`
//[riscv_disable_e]~? WARN unknown and unstable feature specified for `-Ctarget-feature`: `e`
//[riscv_enable_e]~? WARN unknown and unstable feature specified for `-Ctarget-feature`: `e`
