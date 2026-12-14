//! Run-time feature detection for MIPS on Linux.

use super::auxvec;
use crate::detect::{Feature, cache};

/* Defined in <https://github.com/torvalds/linux/blob/master/arch/mips/include/uapi/asm/hwcap.h>. */

// const HWCAP_MIPS_R6: usize = 1 << 0;
const HWCAP_MIPS_MSA: usize = 1 << 1;
// const HWCAP_MIPS_CRC32: usize = 1 << 2;
// const HWCAP_MIPS_MIPS16: usize = 1 << 3;
// const HWCAP_MIPS_MDMX: usize = 1 << 4;
// const HWCAP_MIPS_MIPS3D: usize = 1 << 5;
// const HWCAP_MIPS_SMARTMIPS: usize = 1 << 6;
// const HWCAP_MIPS_DSP: usize = 1 << 7;
// const HWCAP_MIPS_DSP2: usize = 1 << 8;
// const HWCAP_MIPS_DSP3: usize = 1 << 9;
// const HWCAP_MIPS_MIPS16E2: usize = 1 << 10;
// const HWCAP_LOONGSON_MMI: usize = 1 << 11;
// const HWCAP_LOONGSON_EXT: usize = 1 << 12;
// const HWCAP_LOONGSON_EXT2: usize = 1 << 13;
// const HWCAP_LOONGSON_CPUCFG: usize = 1 << 14;

/// Try to read the features from the auxiliary vector.
pub(crate) fn detect_features() -> cache::Initializer {
    let mut value = cache::Initializer::default();
    let mut enable_feature = |f, enable| {
        if enable {
            value.set(f as u32);
        }
    };

    if let Ok(auxv) = auxvec::auxv() {
        enable_feature(Feature::msa, auxv.hwcap & HWCAP_MIPS_MSA != 0);
        return value;
    }
    value
}
