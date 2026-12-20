// Regression test for the FXSR batch lowering in rustc_codegen_cranelift
// (Project Ferrum, lote fxsr): llvm.x86.fxsave and llvm.x86.fxrstor —
// legacy save/restore (x87 + SSE + MMX) into a 512-byte, 16-byte
// aligned area (misalignment raises #GP/#AC: caller contract). Full
// write-up in Project Ferrum documentation/fxsr-semantica.md.
//
// Semantics (Intel SDM + hardware verification):
// - single pointer operand; lowered as inline asm `fxsave [rax]` /
//   `fxrstor [rax]` (GAS 2.40 accepts the [reg] form in
//   .intel_syntax noprefix, validated per D-017);
// - round-trip evidence uses ADJACENT saves (the codegen register
//   residue in xmm4-15 would make non-adjacent comparisons
//   non-deterministic — lesson from the xsave batch): save the state,
//   clobber the registers, restore from the area, save again and
//   compare with the baseline.
//
// Expected values verified on hardware through the LLVM x Cranelift
// differential (experiments/fxsr-test). The sections are skipped when
// the CPU does not expose the required feature.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[repr(align(16))]
struct Aligned512([u8; 512]);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fxsr,sse2")]
unsafe fn check_fxsr() {
    // Estado conhecido materializado.
    std::hint::black_box((_mm_set1_epi8(0x11), _mm_set1_epi8(0x22)));

    let mut base = Aligned512([0u8; 512]);
    let mut area1 = Aligned512([0u8; 512]);
    let mut area2 = Aligned512([0u8; 512]);
    _fxsave(base.0.as_mut_ptr());
    _fxsave(area1.0.as_mut_ptr());
    std::hint::black_box((_mm_set1_epi8(0xBBu8 as i8), _mm_set1_epi8(0xCCu8 as i8)));
    _fxrstor(area1.0.as_ptr() as *const u8);
    _fxsave(area2.0.as_mut_ptr());
    assert!(area2.0 == base.0, "fxrstor round-trip restaura o estado");
    assert!(
        base.0.iter().any(|&b| b != 0),
        "fxsave grava estado não trivial"
    );
}

#[cfg(target_arch = "x86_64")]
fn main() {
    if is_x86_feature_detected!("fxsr") && is_x86_feature_detected!("sse2") {
        unsafe { check_fxsr() };
        println!("fxsr batch ok");
    } else {
        println!("fxsr/sse2 not detected (skipped)");
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("fxsr batch ok (skipped: not x86_64)");
}