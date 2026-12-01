//@ compile-flags: -O
#![crate_type = "lib"]
#![no_std]

// CHECK-LABEL: @find_newline(
// CHECK: [[BYTE:%.*]] = load i8,
// CHECK: icmp {{(eq|ne)}} i8 [[BYTE]], 10
#[no_mangle]
pub fn find_newline(s: &str) -> Option<usize> {
    s.chars().position(|c| c == '\n')
}

// CHECK-LABEL: @rfind_newline(
// CHECK: [[BYTE:%.*]] = load i8,
// CHECK: icmp {{(eq|ne)}} i8 [[BYTE]], 10
#[no_mangle]
pub fn rfind_newline(s: &str) -> Option<usize> {
    s.chars().rev().position(|c| c == '\n')
}
