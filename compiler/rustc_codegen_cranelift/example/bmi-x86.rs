// Regression test for BMI bit-manipulation lowering in
// rustc_codegen_cranelift (Project Ferrum, backlog B17, batch bmi):
//   llvm.x86.bmi.{bextr,bzhi,pdep,pext}.32
//
// Semantics (Intel SDM + hardware verification, see Project Ferrum
// documentation/bmi-semantica.md):
// - bzhi(x, y) zeroes the bits of x at positions >= y; y >= 32 keeps x;
// - bextr2(x, control) extracts a bit field, control = start | (len << 8);
// - pdep(x, mask) deposits the low bits of x into the bit positions set in
//   mask, keeping their relative order;
// - pext(x, mask) extracts the bits of x at the positions set in mask and
//   packs them into the low bits of the result.
//
// The four intrinsics are lowered as inline asm on general-purpose
// registers (OP dest, src, control), bit-identical to the hardware
// instruction emitted by the LLVM backend.
//
// The test is skipped when the CPU does not expose BMI1/BMI2.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi1,bmi2")]
unsafe fn check_bmi() {
    // bzhi: zero bits from position y onward.
    assert_eq!(_bzhi_u32(0xFFFF_FFFF, 4), 0x0000_000F, "bzhi keep low 4 bits");
    assert_eq!(_bzhi_u32(0xABCD_EF01, 8), 0x0000_0001, "bzhi keep low byte");
    assert_eq!(_bzhi_u32(0xFFFF_FFFF, 32), 0xFFFF_FFFF, "bzhi index >= 32 keeps all");

    // bextr2: control = start | (len << 8).
    // bits[7:4] of 0x12345678 are 0b0111 = 7.
    assert_eq!(
        _bextr2_u32(0x1234_5678, 4 | (4 << 8)),
        0x0000_0007,
        "bextr2 field [7:4]"
    );
    // low byte of 0x12345678 is 0x78.
    assert_eq!(
        _bextr2_u32(0x1234_5678, 0 | (8 << 8)),
        0x0000_0078,
        "bextr2 low byte"
    );

    // pdep: deposit low bits of x into mask positions.
    assert_eq!(
        _pdep_u32(0xFFFF_FFFF, 0x0000_000F),
        0x0000_000F,
        "pdep into low nibble"
    );
    assert_eq!(
        _pdep_u32(0x0000_00FF, 0x0000_FF00),
        0x0000_FF00,
        "pdep into bits[15:8]"
    );

    // pext: extract mask-position bits, packed low.
    assert_eq!(
        _pext_u32(0xFFFF_FFFF, 0x0000_000F),
        0x0000_000F,
        "pext from low nibble"
    );
    assert_eq!(
        _pext_u32(0x0000_FF00, 0x0000_FF00),
        0x0000_00FF,
        "pext from bits[15:8]"
    );
}

#[cfg(target_arch = "x86_64")]
fn main() {
    unsafe {
        if is_x86_feature_detected!("bmi1") && is_x86_feature_detected!("bmi2") {
            check_bmi();
        }
    }
    println!("bmi ok");
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("bmi ok (skipped: not x86_64)");
}
