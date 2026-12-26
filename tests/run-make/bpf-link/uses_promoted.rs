#![feature(no_core)]
#![no_core]
#![no_std]
#![no_main]

extern crate minicore;
extern crate promoted;

// CHECK-SYM:      R LICENSE
// CHECK-SYM-NEXT: t promoted::a::slow{{$}}
// CHECK-SYM-NEXT: T prog
// CHECK-SYM-NOT:  {{.}}

// CHECK-THIN:      R LICENSE
// CHECK-THIN-NEXT: t promoted::a::slow (.llvm.{{[0-9]+}})
// CHECK-THIN-NEXT: T prog
// CHECK-THIN-NOT:  {{.}}

#[unsafe(no_mangle)]
#[unsafe(link_section = "xdp")]
pub extern "C" fn prog(ctx: *mut u32) -> u32 {
    promoted::b::entry(ctx);
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = "license")]
pub static LICENSE: [u8; 4] = *b"GPL\0";
