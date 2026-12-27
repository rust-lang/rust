//@ run-pass

#![feature(core_intrinsics)]
#![feature(const_trait_impl)]

use std::intrinsics::wrapping_abs;

fn main() {
    const {
        assert!(wrapping_abs(4_i8) == 4);
        assert!(wrapping_abs(-4_i8) == 4);

        assert!(wrapping_abs(i16::MIN) == i16::MIN);
        assert!(wrapping_abs(i32::MIN) == i32::MIN);
        assert!(wrapping_abs(i64::MIN) == i64::MIN);
    }
}
