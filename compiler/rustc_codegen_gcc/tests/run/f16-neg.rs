// Compiler:
//
// Run-time:
//   status: 0

#![feature(f16)]

use std::hint::black_box;

fn main() {
    // Include both zeros, a finite value, a subnormal, infinity, and a NaN payload.
    for bits in [0x0000, 0x8000, 0x3c00, 0x0001, 0x7c00, 0x7e35] {
        let x = f16::from_bits(black_box(bits));
        assert_eq!((-x).to_bits(), bits ^ 0x8000);
    }
}
