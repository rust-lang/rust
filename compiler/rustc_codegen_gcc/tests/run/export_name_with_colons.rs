// Compiler:
//
// Run-time:
//   status: 0

// Checks that a symbol name containing `::`, like the kernel's `module_path!()`-based device tables,
// links: a backend that emits it unquoted produces assembly that GAS rejects.

#![feature(no_core, rustc_private)]
#![no_std]
#![no_core]
#![no_main]

extern crate mini_core;
use mini_core::*;

#[export_name = "__mod_device_table__42__kmod_doctests_kernel_generated::rust_doctest_kernel_pci_rs_0__pci__ID_TABLE"]
pub static ID_TABLE: u32 = 0x1234;

#[no_mangle]
extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    if ID_TABLE != 0x1234 {
        return 1;
    }
    0
}
