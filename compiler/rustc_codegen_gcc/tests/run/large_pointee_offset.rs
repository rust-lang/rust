// Compiler:
//
// Run-time:
//   status: 0

// The size of the pointee does not fit in 32 bits, so a backend that truncates the size moves the
// pointer by a wrong offset.

use std::hint::black_box;

#[cfg(target_pointer_width = "64")]
fn main() {
    const SIZE: usize = (1 << 32) + 1;
    const ADDRESS: usize = 1 << 40;
    let pointer = black_box(ADDRESS) as *const [u8; SIZE];
    assert_eq!(pointer.wrapping_add(black_box(3)).addr(), ADDRESS + 3 * SIZE);
    assert_eq!(pointer.wrapping_sub(black_box(3)).addr(), ADDRESS - 3 * SIZE);
}

// A type cannot be larger than `isize::MAX` bytes, which fits in 32 bits on these targets.
#[cfg(not(target_pointer_width = "64"))]
fn main() {}
