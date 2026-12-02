//@ compile-flags: -O
#![crate_type = "lib"]
#![feature(ascii_char)]

use std::ascii;

// CHECK-LABEL: @empty_string
#[unsafe(no_mangle)]
pub fn empty_string(s: &[u8; 0]) -> usize {
    // CHECK: ret i{{16|32|64}} 0
    unsafe { str::from_utf8_unchecked(s) }.chars().count()
}

// CHECK-LABEL: @ascii_string
#[unsafe(no_mangle)]
pub fn ascii_string(s: &[ascii::Char]) -> usize {
    // CHECK: ret i{{16|32|64}} 0
    s.as_str().chars().count()
}
