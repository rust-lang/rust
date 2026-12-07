// Compiler:
//
// Run-time:
//   status: 0

// A symbol name starting with `\u{1}` names the symbol spelled without that byte: a backend that
// keeps it in the name declares symbols the linker cannot match with the unprefixed spelling.

#![feature(linkage)]
#![cfg_attr(target_arch = "m68k", feature(asm_experimental_arch))]

use std::arch::{global_asm, naked_asm};
use std::hint::black_box;
use std::ptr;

#[unsafe(no_mangle)]
extern "C" fn plain_function() -> i32 {
    1
}

#[unsafe(export_name = "\u{1}verbatim_function")]
extern "C" fn verbatim_function_definition() -> i32 {
    2
}

#[unsafe(no_mangle)]
static plain_static: i32 = 3;

#[unsafe(export_name = "\u{1}verbatim_static")]
static VERBATIM_STATIC_DEFINITION: i32 = 4;

#[unsafe(export_name = "\u{1}verbatim_naked_function")]
#[unsafe(naked)]
extern "C" fn verbatim_naked_function_definition() {
    #[cfg(target_arch = "m68k")]
    naked_asm!("rts");
    #[cfg(not(target_arch = "m68k"))]
    naked_asm!("ret");
}

global_asm!(
    ".globl verbatim_asm_alias",
    ".set verbatim_asm_alias, {}",
    ".globl verbatim_asm_static_alias",
    ".set verbatim_asm_static_alias, {}",
    sym verbatim_function_definition,
    sym VERBATIM_STATIC_DEFINITION,
);

unsafe extern "C" {
    #[link_name = "\u{1}plain_function"]
    fn plain_function_through_marker() -> i32;
    #[link_name = "verbatim_function"]
    fn verbatim_function() -> i32;
    #[link_name = "\u{1}plain_static"]
    static PLAIN_STATIC_THROUGH_MARKER: i32;
    #[link_name = "verbatim_static"]
    static VERBATIM_STATIC: i32;
    #[linkage = "extern_weak"]
    #[link_name = "\u{1}verbatim_static"]
    static WEAK_VERBATIM_STATIC: *const i32;
    #[link_name = "verbatim_naked_function"]
    fn verbatim_naked_function();
    fn verbatim_asm_alias() -> i32;
    static verbatim_asm_static_alias: i32;
}

fn main() {
    unsafe {
        assert_eq!(black_box(plain_function_through_marker)(), plain_function());
        assert_eq!(black_box(verbatim_function)(), 2);
        assert_eq!(black_box(verbatim_function_definition)(), 2);
        assert_eq!(black_box(verbatim_asm_alias)(), 2);
        assert!(ptr::eq(&raw const PLAIN_STATIC_THROUGH_MARKER, &raw const plain_static));
        assert!(ptr::eq(&raw const VERBATIM_STATIC, &raw const VERBATIM_STATIC_DEFINITION));
        assert!(ptr::eq(WEAK_VERBATIM_STATIC, &raw const VERBATIM_STATIC_DEFINITION));
        assert!(ptr::eq(
            &raw const verbatim_asm_static_alias,
            &raw const VERBATIM_STATIC_DEFINITION
        ));
        black_box(verbatim_naked_function)();
        black_box(verbatim_naked_function_definition)();
    }
}
