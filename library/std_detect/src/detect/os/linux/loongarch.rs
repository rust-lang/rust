//! Run-time feature detection for LoongArch on Linux.

use core::arch::asm;

use super::auxvec;
use crate::detect::{Feature, bit, cache};

/* Defined in <https://github.com/torvalds/linux/blob/master/arch/loongarch/include/uapi/asm/hwcap.h> */

// const HWCAP_LOONGARCH_CPUCFG: usize = 1 << 0;
// const HWCAP_LOONGARCH_LAM: usize = 1 << 1;
const HWCAP_LOONGARCH_UAL: usize = 1 << 2;
const HWCAP_LOONGARCH_FPU: usize = 1 << 3;
const HWCAP_LOONGARCH_LSX: usize = 1 << 4;
const HWCAP_LOONGARCH_LASX: usize = 1 << 5;
// const HWCAP_LOONGARCH_CRC32: usize = 1 << 6;
// const HWCAP_LOONGARCH_COMPLEX: usize = 1 << 7;
// const HWCAP_LOONGARCH_CRYPTO: usize = 1 << 8;
const HWCAP_LOONGARCH_LVZ: usize = 1 << 9;
const HWCAP_LOONGARCH_LBT_X86: usize = 1 << 10;
const HWCAP_LOONGARCH_LBT_ARM: usize = 1 << 11;
const HWCAP_LOONGARCH_LBT_MIPS: usize = 1 << 12;
// const HWCAP_LOONGARCH_PTW: usize = 1 << 13;
// const HWCAP_LOONGARCH_LSPW: usize = 1 << 14;

/// Try to read the features from the auxiliary vector.
pub(crate) fn detect_features() -> cache::Initializer {
    let mut value = cache::Initializer::default();
    let mut enable_feature = |feature, enable| {
        if enable {
            value.set(feature as u32);
        }
    };

    // The values are part of the platform-specific [cpucfg]
    //
    // [cpucfg]: LoongArch Reference Manual Volume 1: Basic Architecture v1.1
    let cpucfg1: usize;
    let cpucfg2: usize;
    let cpucfg3: usize;
    unsafe {
        asm!(
            "cpucfg {}, {}",
            "cpucfg {}, {}",
            "cpucfg {}, {}",
            out(reg) cpucfg1, in(reg) 1,
            out(reg) cpucfg2, in(reg) 2,
            out(reg) cpucfg3, in(reg) 3,
            options(pure, nomem, preserves_flags, nostack)
        );
    }
    enable_feature(Feature::_32s, bit::test(cpucfg1, 0) || bit::test(cpucfg1, 1));
    enable_feature(Feature::frecipe, bit::test(cpucfg2, 25));
    enable_feature(Feature::div32, bit::test(cpucfg2, 26));
    enable_feature(Feature::lam_bh, bit::test(cpucfg2, 27));
    enable_feature(Feature::lamcas, bit::test(cpucfg2, 28));
    enable_feature(Feature::scq, bit::test(cpucfg2, 30));
    enable_feature(Feature::ld_seq_sa, bit::test(cpucfg3, 23));

    if let Ok(auxv) = auxvec::auxv() {
        enable_feature(Feature::f, bit::test(cpucfg2, 1) && auxv.hwcap & HWCAP_LOONGARCH_FPU != 0);
        enable_feature(Feature::d, bit::test(cpucfg2, 2) && auxv.hwcap & HWCAP_LOONGARCH_FPU != 0);
        enable_feature(Feature::lsx, auxv.hwcap & HWCAP_LOONGARCH_LSX != 0);
        enable_feature(Feature::lasx, auxv.hwcap & HWCAP_LOONGARCH_LASX != 0);
        let lbt_mask = HWCAP_LOONGARCH_LBT_X86 | HWCAP_LOONGARCH_LBT_ARM | HWCAP_LOONGARCH_LBT_MIPS;
        enable_feature(Feature::lbt, auxv.hwcap & lbt_mask == lbt_mask);
        enable_feature(Feature::lvz, auxv.hwcap & HWCAP_LOONGARCH_LVZ != 0);
        enable_feature(Feature::ual, auxv.hwcap & HWCAP_LOONGARCH_UAL != 0);
        return value;
    }
    value
}
