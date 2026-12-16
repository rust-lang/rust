//! Run-time feature detection for PowerPC on Linux.
//!
//! Constants for both 32- and 64-bit come from
//! <https://github.com/torvalds/linux/blob/master/arch/powerpc/include/uapi/asm/cputable.h>.

use super::auxvec;
use crate::detect::{FeatureSet, cache};

const PPC_FEATURE_HAS_ALTIVEC: usize = 0x10000000;
const PPC_FEATURE_HAS_VSX: usize = 0x00000080;
/// ISA 2.07, typically power8
const PPC_FEATURE2_ARCH_2_07: usize = 0x80000000;
/// ISA 3.00, typically power9
const PPC_FEATURE2_ARCH_3_00: usize = 0x00800000;

/// Try to read the features from the auxiliary vector.
pub(crate) fn detect_features() -> cache::Initializer {
    let auxv = auxvec::auxv().unwrap_or_default();

    let power8_features = auxv.hwcap2 & PPC_FEATURE2_ARCH_2_07 != 0;
    let power9_features = auxv.hwcap2 & PPC_FEATURE2_ARCH_3_00 != 0;

    let set = FeatureSet {
        altivec: auxv.hwcap & PPC_FEATURE_HAS_ALTIVEC != 0,
        vsx: auxv.hwcap & PPC_FEATURE_HAS_VSX != 0,
        // FIXME(powerpc_target_feature): this code assumes the ISA hwcaps imply vsx/altivec, but
        // this is not a correct assumption. See rust-lang/compiler-team#1046 for
        // a possible resolution.
        power8: power8_features,
        power8_altivec: power8_features,
        power8_crypto: power8_features,
        power8_vector: power8_features,
        power9: power9_features,
        power9_altivec: power9_features,
        power9_vector: power9_features,
    };

    set.into_initializer()
}
