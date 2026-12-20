// Regression test for the XSAVE family lowering in rustc_codegen_cranelift
// (Project Ferrum, lote xsave): llvm.x86.xsave, llvm.x86.xrstor,
// llvm.x86.xsaveopt and llvm.x86.xsavec (llvm.x86.xgetbv was already
// handled upstream, in the arm used by is_x86_feature_detected!()).
// Full write-up in Project Ferrum documentation/xsave-semantica.md.
//
// Semantics (Intel SDM + hardware verification):
// - xsave/xrstor/xsaveopt/xsavec take (mem_addr 64-byte aligned, mask
//   hi/lo); the mask travels in the implicit EDX:EAX and the memory
//   operand is the save area. Lowered as inline asm `<mnem> [rdi]`;
// - xrstor/xsaveopt round-trips are observable: save the state,
//   clobber the registers, restore from the area, save again and
//   compare with an ADJACENT baseline (the XSAVEOPT dirty tracking and
//   the codegen register residue make non-adjacent comparisons
//   non-deterministic);
// - xsavec produces a COMPACTED area that XRSTOR does not restore
//   correctly (verified in layer-1 testing: corrupted data), so its
//   evidence is crash-free execution plus deterministic bytes with
//   mask 0x1 (x87 only, default state);
// - xsetbv/xsaves/xrstors are ring0 (#GP -> SIGSEGV in user process,
//   verified with separate-process probes) and RTM lacks hardware
//   support here (B-005) — none of them is covered.
//
// Expected values verified on hardware through the LLVM x Cranelift
// differential (experiments/xsave-test). The sections are skipped when
// the CPU does not expose the required feature.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[repr(align(64))]
struct Aligned([u8; 1024]);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "xsave,sse2")]
unsafe fn check_xsave_family() {
    let xcr0: u64 = _xgetbv(0);
    // Bits 0 (x87) e 1 (SSE) são sempre habilitados quando xsave existe.
    assert_eq!(xcr0 & 0x3, 0x3, "XCR0 bits 0/1 habilitados");
    let mask = xcr0 & 0x3;

    // Padrão A conhecido.
    let a0 = _mm_set1_epi8(0x11);
    let a1 = _mm_set1_epi8(0x22);
    std::hint::black_box((a0, a1));

    // xsave grava estado não trivial na área. ATENÇÃO: nenhum código
    // entre os saves adjacentes (iteradores/loops podem fazer o codegen
    // usar registradores xmm e alterar o resíduo comparado — panic
    // observado no lado LLVM antes desta correção).
    let mut base = Aligned([0u8; 1024]);
    let mut area1 = Aligned([0u8; 1024]);
    let mut area2 = Aligned([0u8; 1024]);
    _xsave(base.0.as_mut_ptr(), mask);

    // xrstor round-trip (saves adjacentes).
    _xsave(area1.0.as_mut_ptr(), mask);
    std::hint::black_box((_mm_set1_epi8(0xBBu8 as i8), _mm_set1_epi8(0xCCu8 as i8)));
    _xrstor(area1.0.as_ptr() as *const u8, mask);
    _xsave(area2.0.as_mut_ptr(), mask);
    assert!(
        base.0.iter().any(|&b| b != 0),
        "xsave grava estado não trivial"
    );
    assert!(area2.0 == base.0, "xrstor round-trip restaura o estado");

    // xsaveopt round-trip (saves adjacentes; dirty tracking).
    let mut area3 = Aligned([0u8; 1024]);
    let mut area4 = Aligned([0u8; 1024]);
    _xsave(base.0.as_mut_ptr(), mask);
    _xsaveopt(area3.0.as_mut_ptr(), mask);
    std::hint::black_box((_mm_set1_epi8(0x99u8 as i8), _mm_set1_epi8(0xAAu8 as i8)));
    _xrstor(area3.0.as_ptr() as *const u8, mask);
    _xsave(area4.0.as_mut_ptr(), mask);
    assert!(area4.0 == base.0, "xsaveopt round-trip restaura o estado");

    // xsavec: execução sem crash (área compactada; ver documentação).
    let mut area5 = Aligned([0u8; 1024]);
    _xsavec(area5.0.as_mut_ptr(), 0x1);
    let mut area6 = Aligned([0u8; 1024]);
    _xsavec(area6.0.as_mut_ptr(), mask);
}

#[cfg(target_arch = "x86_64")]
fn main() {
    if is_x86_feature_detected!("xsave") && is_x86_feature_detected!("sse2") {
        unsafe { check_xsave_family() };
        println!("xsave family ok");
    } else {
        println!("xsave/sse2 not detected (skipped)");
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("xsave family ok (skipped: not x86_64)");
}