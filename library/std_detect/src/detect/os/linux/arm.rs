//! Run-time feature detection for ARM on Linux.

use super::auxvec;
use crate::detect::{Feature, cache};

/* Defined in <https://github.com/torvalds/linux/blob/master/arch/arm/include/uapi/asm/hwcap.h> */

// const HWCAP_SWP: usize = 1 << 0;
// const HWCAP_HALF: usize = 1 << 1;
// const HWCAP_THUMB: usize = 1 << 2;
// const HWCAP_26BIT: usize = 1 << 3;
// const HWCAP_FAST_MULT: usize = 1 << 4;
// const HWCAP_FPA: usize = 1 << 5;
// const HWCAP_VFP: usize = 1 << 6;
// const HWCAP_EDSP: usize = 1 << 7;
// const HWCAP_JAVA: usize = 1 << 8;
// const HWCAP_IWMMXT: usize = 1 << 9;
// const HWCAP_CRUNCH: usize = 1 << 10;
// const HWCAP_THUMBEE: usize = 1 << 11;
const HWCAP_NEON: usize = 1 << 12;
// const HWCAP_VFPv3: usize = 1 << 13;
// const HWCAP_VFPv3D16: usize = 1 << 14;
// const HWCAP_TLS: usize = 1 << 15;
// const HWCAP_VFPv4: usize = 1 << 16;
// const HWCAP_IDIVA: usize = 1 << 17;
// const HWCAP_IDIVT: usize = 1 << 18;
// const HWCAP_VFPD32: usize = 1 << 19;
// const HWCAP_IDIV: usize = HWCAP_IDIVA | HWCAP_IDIVT;
// const HWCAP_LPAE: usize = 1 << 20;
// const HWCAP_EVTSTRM: usize = 1 << 21;
// const HWCAP_FPHP: usize = 1 << 22;
// const HWCAP_ASIMDHP: usize = 1 << 23;
const HWCAP_ASIMDDP: usize = 1 << 24;
// const HWCAP_ASIMDFHM: usize = 1 << 25;
// const HWCAP_ASIMDBF16: usize = 1 << 26;
const HWCAP_I8MM: usize = 1 << 27;

const HWCAP2_AES: usize = 1 << 0;
const HWCAP2_PMULL: usize = 1 << 1;
const HWCAP2_SHA1: usize = 1 << 2;
const HWCAP2_SHA2: usize = 1 << 3;
const HWCAP2_CRC32: usize = 1 << 4;
// const HWCAP2_SB: usize = 1 << 5;
// const HWCAP2_SSBS: usize = 1 << 6;

/// Try to read the features from the auxiliary vector.
pub(crate) fn detect_features() -> cache::Initializer {
    let mut value = cache::Initializer::default();
    let mut enable_feature = |f, enable| {
        if enable {
            value.set(f as u32);
        }
    };

    if let Ok(auxv) = auxvec::auxv() {
        enable_feature(Feature::i8mm, auxv.hwcap & HWCAP_I8MM != 0);
        enable_feature(Feature::dotprod, auxv.hwcap & HWCAP_ASIMDDP != 0);
        enable_feature(Feature::neon, auxv.hwcap & HWCAP_NEON != 0);
        enable_feature(Feature::pmull, auxv.hwcap2 & HWCAP2_PMULL != 0);
        enable_feature(Feature::crc, auxv.hwcap2 & HWCAP2_CRC32 != 0);
        enable_feature(Feature::aes, auxv.hwcap2 & HWCAP2_AES != 0);
        // SHA2 requires SHA1 & SHA2 features
        let sha1 = auxv.hwcap2 & HWCAP2_SHA1 != 0;
        let sha2 = auxv.hwcap2 & HWCAP2_SHA2 != 0;
        enable_feature(Feature::sha2, sha1 && sha2);
        return value;
    }
    value
}
