//@ add-minicore
//@ compile-flags: --target bpfel-unknown-none
//@ needs-llvm-components: bpf
//@ min-llvm-version: 24

// BPF programs run on several CPUs at once and share maps, so the BPF targets
// are not single-threaded. With the "thread-model"="single" module flag, LLVM
// would lower atomic operations to plain memory operations.
#![crate_type = "lib"]
#![feature(no_core)]
#![no_core]

extern crate minicore;

// CHECK-NOT: !"thread-model"
#[no_mangle]
pub fn f() {}
