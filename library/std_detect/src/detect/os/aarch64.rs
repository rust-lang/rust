//! Run-time feature detection for Aarch64 on any OS that emulates the mrs instruction.
//!
//! On FreeBSD >= 12.0, Linux >= 4.11 and other operating systems, it is possible to use
//! privileged system registers from userspace to check CPU feature support.
//!
//! AArch64 system registers ID_AA64ISAR0_EL1, ID_AA64PFR0_EL1, ID_AA64ISAR1_EL1
//! have bits dedicated to features like AdvSIMD, CRC32, AES, atomics (LSE), etc.
//! Each part of the register indicates the level of support for a certain feature, e.g.
//! when ID_AA64ISAR0_EL1\[7:4\] is >= 1, AES is supported; when it's >= 2, PMULL is supported.
//!
//! For proper support of [SoCs where different cores have different capabilities](https://medium.com/@jadr2ddude/a-big-little-problem-a-tale-of-big-little-gone-wrong-e7778ce744bb),
//! the OS has to always report only the features supported by all cores, like [FreeBSD does](https://reviews.freebsd.org/D17137#393947).
//!
//! References:
//!
//! - [Zircon implementation](https://fuchsia.googlesource.com/zircon/+/master/kernel/arch/arm64/feature.cpp)
//! - [Linux documentation](https://www.kernel.org/doc/Documentation/arm64/cpu-feature-registers.txt)
//! - [ARM documentation](https://developer.arm.com/documentation/ddi0601/2022-12/AArch64-Registers?lang=en)

use core::arch::asm;

use crate::detect::{FeatureSet, cache};

/// Try to read the features from the system registers.
///
/// This will cause SIGILL if the current OS is not trapping the mrs instruction.
pub(crate) fn detect_features() -> cache::Initializer {
    // ID_AA64ISAR0_EL1 - Instruction Set Attribute Register 0
    let aa64isar0: u64;
    unsafe {
        asm!(
            "mrs {}, ID_AA64ISAR0_EL1",
            out(reg) aa64isar0,
            options(pure, nomem, preserves_flags, nostack)
        );
    }

    // ID_AA64ISAR1_EL1 - Instruction Set Attribute Register 1
    let aa64isar1: u64;
    unsafe {
        asm!(
            "mrs {}, ID_AA64ISAR1_EL1",
            out(reg) aa64isar1,
            options(pure, nomem, preserves_flags, nostack)
        );
    }

    // ID_AA64MMFR2_EL1 - AArch64 Memory Model Feature Register 2
    let aa64mmfr2: u64;
    unsafe {
        asm!(
            "mrs {}, ID_AA64MMFR2_EL1",
            out(reg) aa64mmfr2,
            options(pure, nomem, preserves_flags, nostack)
        );
    }

    // ID_AA64PFR0_EL1 - Processor Feature Register 0
    let aa64pfr0: u64;
    unsafe {
        asm!(
            "mrs {}, ID_AA64PFR0_EL1",
            out(reg) aa64pfr0,
            options(pure, nomem, preserves_flags, nostack)
        );
    }

    parse_system_registers(aa64isar0, aa64isar1, aa64mmfr2, Some(aa64pfr0))
}

pub(crate) fn parse_system_registers(
    aa64isar0: u64,
    aa64isar1: u64,
    aa64mmfr2: u64,
    aa64pfr0: Option<u64>,
) -> cache::Initializer {
    let fp = aa64pfr0.map_or(false, |x| bits_shift(x, 19, 16) < 0xF);
    let fphp = aa64pfr0.map_or(false, |x| bits_shift(x, 19, 16) >= 1);
    let asimd = aa64pfr0.map_or(false, |x| bits_shift(x, 23, 20) < 0xF);
    let asimdhp = aa64pfr0.map_or(false, |x| bits_shift(x, 23, 20) >= 1);
    let sha1 = bits_shift(aa64isar0, 11, 8) >= 1;
    let sha2 = bits_shift(aa64isar0, 15, 12) >= 1;

    let set = FeatureSet {
        // ID_AA64ISAR0_EL1 - Instruction Set Attribute Register 0
        pmull: bits_shift(aa64isar0, 7, 4) >= 2,
        lse: bits_shift(aa64isar0, 23, 20) >= 2,
        crc: bits_shift(aa64isar0, 19, 16) >= 1,

        // ID_AA64PFR0_EL1 - Processor Feature Register 0
        fp,
        fp16: fphp,
        // SIMD support requires float support - if half-floats are
        // supported, it also requires half-float support:
        asimd: fp && asimd && (!fphp | asimdhp),
        // SIMD extensions require SIMD support:
        aes: asimd && bits_shift(aa64isar0, 7, 4) >= 2,
        sha2: asimd && sha1 && sha2,
        rdm: asimd && bits_shift(aa64isar0, 31, 28) >= 1,
        dotprod: asimd && bits_shift(aa64isar0, 47, 44) >= 1,
        sve: aa64pfr0.map_or(false, |x| asimd && bits_shift(x, 35, 32) >= 1),

        // ID_AA64ISAR1_EL1 - Instruction Set Attribute Register 1
        // Check for either APA or API field
        paca: bits_shift(aa64isar1, 11, 4) >= 1,
        rcpc: bits_shift(aa64isar1, 23, 20) >= 1,
        // Check for either GPA or GPI field
        pacg: bits_shift(aa64isar1, 31, 24) >= 1,

        // ID_AA64MMFR2_EL1 - AArch64 Memory Model Feature Register 2
        lse2: bits_shift(aa64mmfr2, 35, 32) >= 1,

        // Not yet supported
        bf16: false,
        bti: false,
        cssc: false,
        dit: false,
        dpb: false,
        dpb2: false,
        ecv: false,
        f32mm: false,
        f64mm: false,
        faminmax: false,
        fcma: false,
        fhm: false,
        flagm: false,
        flagm2: false,
        fp8: false,
        fp8dot2: false,
        fp8dot4: false,
        fp8fma: false,
        fpmr: false,
        frintts: false,
        hbc: false,
        i8mm: false,
        jsconv: false,
        lse128: false,
        lut: false,
        mops: false,
        mte: false,
        pauth_lr: false,
        rand: false,
        rcpc2: false,
        rcpc3: false,
        sb: false,
        sha3: false,
        sm4: false,
        sme: false,
        sme2: false,
        sme2p1: false,
        sme_b16b16: false,
        sme_f16f16: false,
        sme_f64f64: false,
        sme_f8f16: false,
        sme_f8f32: false,
        sme_fa64: false,
        sme_i16i64: false,
        sme_lutv2: false,
        ssbs: false,
        ssve_fp8dot2: false,
        ssve_fp8dot4: false,
        ssve_fp8fma: false,
        sve2: false,
        sve2_aes: false,
        sve2_bitperm: false,
        sve2_sha3: false,
        sve2_sm4: false,
        sve2p1: false,
        sve_b16b16: false,
        tme: false,
        wfxt: false,
    };

    set.into_initializer()
}

#[inline]
fn bits_shift(x: u64, high: usize, low: usize) -> u64 {
    (x >> low) & ((1 << (high - low + 1)) - 1)
}
