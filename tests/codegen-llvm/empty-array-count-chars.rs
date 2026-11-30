//@ compile-flags: -O
#![crate_type = "lib"]

// CHECK-LABEL: @empty_array_has_zero_chars
#[unsafe(no_mangle)]
pub fn empty_array_has_zero_chars(s: &[u8; 0]) -> usize {
    // CHECK: ret i{{8|16|32|64}} 0
    unsafe { str::from_utf8_unchecked(s) }.chars().count()
}
