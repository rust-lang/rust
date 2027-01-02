//! Check that disabling linker-plugin-lto emits a warning for targets that require lto.

//@ revisions: amdgcn amdgcn_nolto
//@ compile-flags: --target=amdgcn-amd-amdhsa -Ctarget-cpu=gfx900
//@ needs-llvm-components: amdgpu
//@ needs-rust-lld
//@ no-prefer-dynamic
//@ build-pass

//@[amdgcn_nolto] compile-flags: -Clinker-plugin-lto=false

#![crate_type = "rlib"]
#![feature(no_core)]
#![no_core]

//[amdgcn_nolto]~? WARN `-Clinker-plugin-lto=no` is not supported for target amdgcn-amd-amdhsa and will be ignored
