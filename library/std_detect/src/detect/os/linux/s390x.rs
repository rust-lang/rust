//! Run-time feature detection for s390x on Linux.

use super::auxvec;
use crate::detect::{FeatureSet, cache};

/* Taken from the kernel definitions */

const HWCAP_NR_VXRS: u32 = 11;
const HWCAP_VXRS: usize = 1 << HWCAP_NR_VXRS;

/// Initializes the cache from the feature bits.
///
/// These values are part of the platform-specific [asm/elf.h][kernel], and are a selection of the
/// fields found in the [Facility Indications].
///
/// [Facility Indications]: https://www.ibm.com/support/pages/sites/default/files/2021-05/SA22-7871-10.pdf#page=63
/// [kernel]: https://github.com/torvalds/linux/blob/b62cef9a5c673f1b8083159f5dc03c1c5daced2f/arch/s390/include/asm/elf.h#L129
pub(crate) fn detect_features() -> cache::Initializer {
    let auxv = auxvec::auxv().unwrap_or_default();
    let facilities = ExtendedFacilityList::new();

    let vector = auxv.hwcap & HWCAP_VXRS != 0;

    let set = FeatureSet {
        // We also check HWCAP for `vector` because it requires both hardware and kernel support.
        // vector and related
        vector: vector && facilities.get_bit(129),

        vector_enhancements_1: vector && facilities.get_bit(135),
        vector_enhancements_2: vector && facilities.get_bit(148),
        vector_enhancements_3: vector && facilities.get_bit(198),

        vector_packed_decimal: vector && facilities.get_bit(134),
        vector_packed_decimal_enhancement: vector && facilities.get_bit(152),
        vector_packed_decimal_enhancement_2: vector && facilities.get_bit(192),
        vector_packed_decimal_enhancement_3: vector && facilities.get_bit(199),

        nnp_assist: vector && facilities.get_bit(165),

        // others
        message_security_assist_extension3: facilities.get_bit(76),
        message_security_assist_extension4: facilities.get_bit(77),
        message_security_assist_extension5: facilities.get_bit(57),
        message_security_assist_extension8: facilities.get_bit(146),
        message_security_assist_extension9: facilities.get_bit(155),
        message_security_assist_extension12: facilities.get_bit(86),

        miscellaneous_extensions_2: facilities.get_bit(58),
        miscellaneous_extensions_3: facilities.get_bit(61),
        miscellaneous_extensions_4: facilities.get_bit(84),

        high_word: facilities.get_bit(45),
        transactional_execution: facilities.get_bit(73),
        guarded_storage: facilities.get_bit(133),
        enhanced_sort: facilities.get_bit(150),
        deflate_conversion: facilities.get_bit(151),
        concurrent_functions: facilities.get_bit(201),
    };

    set.into_initializer()
}

struct ExtendedFacilityList([u64; 4]);

impl ExtendedFacilityList {
    fn new() -> Self {
        let mut result: [u64; 4] = [0; 4];
        // SAFETY: rust/llvm only support s390x version with the `stfle` instruction.
        unsafe {
            core::arch::asm!(
                // equivalently ".insn s, 0xb2b00000, 0({1})",
                "stfle 0({})",
                in(reg_addr) result.as_mut_ptr() ,
                inout("r0") result.len() as u64 - 1 => _,
                options(nostack)
            );
        }
        Self(result)
    }

    const fn get_bit(&self, n: usize) -> bool {
        // NOTE: bits are numbered from the left.
        self.0[n / 64] & (1 << (63 - (n % 64))) != 0
    }
}
