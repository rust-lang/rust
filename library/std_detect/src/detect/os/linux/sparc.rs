//! Run-time feature detection for Sparc on Linux.
//!
//! Constants for both 32- and 64-bit come from
//! <https://github.com/torvalds/linux/blob/master/arch/sparc/include/asm/elf_64.h>. For 32-bit,
//! this also matches <https://github.com/torvalds/linux/blob/master/arch/sparc/include/asm/elf_32.h>.

use super::auxvec;
use crate::detect::{Feature, cache};

const HWCAP_SPARC_V9: usize = 0x00000010;

/* Note that the kernel names these `AV_*` (seemingly for Solaris compatibility), but
 * glibc exports them as the usual `HWCAP_*`.
 * <https://sourceware.org/git/?p=glibc.git;a=blob;f=sysdeps/sparc/bits/hwcap.h>
 */

const AV_SPARC_FSMULD: usize = 0x00000400;
const AV_SPARC_V8PLUS: usize = 0x00000800;
const AV_SPARC_VIS: usize = 0x00002000;
const AV_SPARC_VIS2: usize = 0x00004000;
const AV_SPARC_FMAF: usize = 0x00010000;
const AV_SPARC_VIS3: usize = 0x00020000;

/// Try to read the features from the auxiliary vector.
pub(crate) fn detect_features() -> cache::Initializer {
    let mut value = cache::Initializer::default();
    let mut enable_feature = |f, enable| {
        if enable {
            value.set(f as u32);
        }
    };

    if let Ok(auxv) = auxvec::auxv() {
        enable_feature(Feature::v9, auxv.hwcap & HWCAP_SPARC_V9 != 0);
        enable_feature(Feature::fsmuld, auxv.hwcap & AV_SPARC_FSMULD != 0);
        enable_feature(Feature::v8plus, auxv.hwcap & AV_SPARC_V8PLUS != 0);
        enable_feature(Feature::vis, auxv.hwcap & AV_SPARC_VIS != 0);
        enable_feature(Feature::vis2, auxv.hwcap & AV_SPARC_VIS2 != 0);
        enable_feature(Feature::fmaf, auxv.hwcap & AV_SPARC_FMAF != 0);
        enable_feature(Feature::vis3, auxv.hwcap & AV_SPARC_VIS3 != 0);
    }

    // Ensure implications match the compiler's logic: v9<vis<vis2<vis3
    debug_assert!(value.test(Feature::v9 as u32) || !value.test(Feature::vis as u32));
    debug_assert!(value.test(Feature::vis as u32) || !value.test(Feature::vis2 as u32));
    debug_assert!(value.test(Feature::vis2 as u32) || !value.test(Feature::vis3 as u32));

    value
}
