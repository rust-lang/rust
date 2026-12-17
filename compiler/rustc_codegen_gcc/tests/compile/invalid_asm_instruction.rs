#![cfg_attr(target_arch = "m68k", feature(asm_experimental_arch))]

// Compiler:
//   status: error
//   stderr:
//     ...
//     error: libgccjit failed to compile `...
//     ...

// The assembler rejects this instruction, so the build must stop with an error that names the
// libgccjit failure instead of panicking or failing later at link time.

use std::arch::asm;

fn main() {
    unsafe {
        asm!("this_is_not_an_instruction");
    }
}
