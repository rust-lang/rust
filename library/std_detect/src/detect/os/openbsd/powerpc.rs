//! Run-time feature detection for PowerPC on OpenBSD.
//!
//! Constants for 32-bit are located at
//! <https://github.com/openbsd/src/blob/master/sys/arch/powerpc/include/elf.h>, and for 64-bit
//! <https://github.com/openbsd/src/blob/master/sys/arch/powerpc64/include/elf.h>.

use super::auxvec;
use crate::detect::{FeatureSet, cache};

/* Note that most constants are the same for 32- and 64-bit, but not all are */

const PPC_FEATURE_HAS_ALTIVEC: usize = 0x10000000;
const PPC_FEATURE_HAS_VSX: usize = 0x00000080;
/// ISA 2.07, typically power8
const PPC_FEATURE2_ARCH_2_07: usize = 0x80000000;

pub(crate) fn detect_features() -> cache::Initializer {
    let auxv = auxvec::auxv().unwrap_or_default();

    let set = FeatureSet {
        altivec: auxv.hwcap & PPC_FEATURE_HAS_ALTIVEC != 0,
        vsx: auxv.hwcap & PPC_FEATURE_HAS_VSX != 0,
        power8: auxv.hwcap2 & PPC_FEATURE2_ARCH_2_07 != 0,

        // Not yet supported
        power8_altivec: false,
        power8_crypto: false,
        power8_vector: false,
        power9: false,
        power9_altivec: false,
        power9_vector: false,
    };

    set.into_initializer()
}
