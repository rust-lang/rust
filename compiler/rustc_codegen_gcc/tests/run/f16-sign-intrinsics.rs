// Compiler:
//
// Run-time:
//   status: 0

#![feature(core_intrinsics, f16, repr_simd)]
#![allow(internal_features)]

use std::hint::black_box;

#[derive(Clone, Copy)]
#[repr(simd)]
struct Half4([f16; 4]);

fn main() {
    // Include a signaling NaN. Sign operations must preserve its payload and quiet bit.
    let bits = black_box([0x8000_u16, 0xbc00, 0xfc01, 0x7e35]);
    for x in bits {
        let f = f16::from_bits(x);
        assert_eq!(f.abs().to_bits(), x & 0x7fff);
        for donor in black_box([0_u16, 0x8000, 0xfc01, 0x7e00]) {
            let expected = (x & 0x7fff) | (donor & 0x8000);
            assert_eq!(f.copysign(f16::from_bits(donor)).to_bits(), expected);
        }
    }

    let input = Half4(bits.map(f16::from_bits));
    let magnitude = unsafe { std::intrinsics::simd::simd_fabs(input) };
    let actual: [u16; 4] = unsafe { std::mem::transmute(magnitude) };
    assert_eq!(actual, bits.map(|x| x & 0x7fff));
}
