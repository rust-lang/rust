//@ add-minicore
//@ check-pass
//@ compile-flags: --target bpfel-unknown-none
//@ needs-llvm-components: bpf

// BPF programs run on several CPUs at once and share maps with each other and
// with user space, so the BPF targets have threads.
#![crate_type = "lib"]
#![feature(no_core, cfg_target_has_threads)]
#![no_core]

extern crate minicore;

#[cfg(target_has_threads)]
fn has_threads() {}

pub fn check() {
    has_threads()
}
