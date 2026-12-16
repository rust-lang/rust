//! Bit manipulation utilities.

/// Tests the `bit` of `x`.
#[allow(dead_code)]
#[inline]
pub(crate) fn test(x: usize, bit: u32) -> bool {
    debug_assert!(bit < usize::BITS, "bit index out-of-bounds");
    x & (1 << bit) != 0
}

/// Tests the `bit` of `x`.
#[allow(dead_code)]
#[inline]
pub(crate) fn test32(x: u32, bit: u32) -> bool {
    debug_assert!(bit < u32::BITS, "bit index out-of-bounds");
    x & (1 << bit) != 0
}
