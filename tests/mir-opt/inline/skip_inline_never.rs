//@ test-mir-pass: Inline
//@ compile-flags: -Zinline-mir
#![recursion_limit = "8"]

#[inline(never)]
fn opaque<T>(value: T) -> T {
    value
}

#[inline]
fn helper(value: u32) -> u32 {
    value
}

// Three distinct instances exceed the reduced recursion limit for cycle checks.
pub fn siblings() -> (u8, u16, u32) {
    // CHECK-LABEL: fn siblings(
    // CHECK: (inlined helper)
    (opaque(1), opaque(2), helper(opaque(3)))
}
