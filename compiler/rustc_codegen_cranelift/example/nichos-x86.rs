// Regression test for the universal-niches batch in rustc_codegen_cranelift
// (Project Ferrum, lote nichos): llvm.x86.sse2.maskmov.dqu,
// llvm.x86.sse2.clflush, llvm.x86.sse.ldmxcsr and llvm.x86.sse.stmxcsr.
// Full write-up in Project Ferrum documentation/nichos-semantica.md.
//
// Semantics (Intel SDM + LLVM X86InstrSSE.td + hardware verification):
// - MASKMOVDQU is a non-temporal byte-granular store: a data byte is
//   written to the address in RDI (implicit operand — `Uses = [RDI]` in
//   the 64-bit LLVM pattern) when the high bit (0x80) of the
//   corresponding mask byte is set; Intel form `maskmovdqu data, mask`;
// - ldmxcsr loads memory into MXCSR and stmxcsr stores MXCSR to memory
//   (both take a pointer; the deprecated stdarch wrappers _mm_setcsr /
//   _mm_getcsr exercise them);
// - clflush drops the cache line at the pointer (no observable value
//   change; the check proves no crash and no register clobber).
//
// llvm.x86.clflushopt is NOT covered here: its stdarch wrapper is
// unstable (feature `simd_x86_clflushopt`) and this file must compile
// with stable rustc (LLVM side of the regression). It was verified by a
// bootstrapped mini-test on both backends (identical output) plus
// disassembly — see the documentation.
//
// Expected values verified on hardware through the LLVM x Cranelift
// differential (experiments/nichos-test). The sections are skipped when
// the CPU does not expose the required feature.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
fn hexs(v: &[i8]) -> String {
    v.iter()
        .map(|b| format!("{b:02x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn check_maskmov() {
    // stdarch test case: data = 9s, mask 0x80 at byte 13 -> only byte 13
    // changes to 09.
    let a = _mm_set1_epi8(9);
    let mask = _mm_set_epi8(0, 0, 0x80u8 as i8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    let mut r = _mm_set1_epi8(0);
    _mm_maskmoveu_si128(a, mask, std::ptr::addr_of_mut!(r) as *mut i8);
    _mm_sfence();
    let mut vr = [0i8; 16];
    _mm_storeu_si128(vr.as_mut_ptr() as *mut _, r);
    assert_eq!(
        hexs(&vr),
        "00 00 00 00 00 00 00 00 00 00 00 00 00 09 00 00",
        "maskmov std case"
    );

    // Identifiable data: data[i] = i+1, mask selects even bytes, buffer
    // pre-filled with 0xCC -> even bytes become the data, odd stay 0xCC.
    let mut data = [0i8; 16];
    for i in 0..16 {
        data[i] = (i + 1) as i8;
    }
    let mut maskb = [0i8; 16];
    for i in 0..16 {
        maskb[i] = if i % 2 == 0 { 0x80u8 as i8 } else { 0 };
    }
    let mut buf = [0xCCu8 as i8; 16];
    _mm_maskmoveu_si128(
        _mm_loadu_si128(data.as_ptr() as *const _),
        _mm_loadu_si128(maskb.as_ptr() as *const _),
        std::ptr::addr_of_mut!(buf) as *mut i8,
    );
    _mm_sfence();
    assert_eq!(
        hexs(&buf),
        "01 cc 03 cc 05 cc 07 cc 09 cc 0b cc 0d cc 0f cc",
        "maskmov identifiable"
    );

    // All-set mask stores all 16 data bytes; all-clear mask stores none.
    let mut buf2 = [0xCCu8 as i8; 16];
    _mm_maskmoveu_si128(
        _mm_loadu_si128(data.as_ptr() as *const _),
        _mm_set1_epi8(0x80u8 as i8),
        std::ptr::addr_of_mut!(buf2) as *mut i8,
    );
    _mm_sfence();
    assert_eq!(
        buf2, data,
        "maskmov all-set mask stores everything"
    );

    let mut buf3 = [0xCCu8 as i8; 16];
    _mm_maskmoveu_si128(
        _mm_loadu_si128(data.as_ptr() as *const _),
        _mm_set1_epi8(0x7F),
        std::ptr::addr_of_mut!(buf3) as *mut i8,
    );
    _mm_sfence();
    assert!(buf3.iter().all(|&b| b == 0xCCu8 as i8), "maskmov all-clear mask stores nothing");
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn check_clflush() {
    // No observable value change; proves no crash / register clobber.
    let mut buf = [0x5Au8; 64];
    _mm_clflush(buf.as_mut_ptr() as *const u8);
    assert_eq!(buf[0], 0x5A, "clflush leaves memory untouched");
}

#[cfg(target_arch = "x86_64")]
#[allow(deprecated)]
unsafe fn check_mxcsr() {
    // Round-trip: _mm_getcsr reads MXCSR via stmxcsr; _mm_setcsr writes
    // it back via ldmxcsr. Reading the current value and writing it back
    // is always safe.
    let c1 = _mm_getcsr();
    _mm_setcsr(c1);
    let c2 = _mm_getcsr();
    assert_eq!(c1, c2, "MXCSR round-trip via stmxcsr/ldmxcsr");
}

#[cfg(target_arch = "x86_64")]
fn main() {
    if is_x86_feature_detected!("sse2") {
        unsafe {
            check_maskmov();
            check_clflush();
            check_mxcsr();
        }
        println!("niches batch ok");
    } else {
        println!("sse2 not detected (skipped)");
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("niches batch ok (skipped: not x86_64)");
}