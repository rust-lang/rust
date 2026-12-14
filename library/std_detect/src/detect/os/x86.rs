//! x86 run-time feature detection is OS independent.

#[cfg(target_arch = "x86")]
use core::arch::x86::{__cpuid, __cpuid_count, _xgetbv, CpuidResult};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{__cpuid, __cpuid_count, _xgetbv, CpuidResult};
use core::mem;

use crate::detect::{FeatureSet, bit, cache};

/// Run-time feature detection on x86 works by using the CPUID instruction.
///
/// The [CPUID Wikipedia page][wiki_cpuid] contains
/// all the information about which flags to set to query which values, and in
/// which registers these are reported.
///
/// The definitive references are:
/// - [Intel 64 and IA-32 Architectures Software Developer's Manual Volume 2:
///   Instruction Set Reference, A-Z][intel64_ref].
/// - [AMD64 Architecture Programmer's Manual, Volume 3: General-Purpose and
///   System Instructions][amd64_ref].
///
/// [wiki_cpuid]: https://en.wikipedia.org/wiki/CPUID
/// [intel64_ref]: http://www.intel.de/content/dam/www/public/us/en/documents/manuals/64-ia-32-architectures-software-developer-instruction-set-reference-manual-325383.pdf
/// [amd64_ref]: http://support.amd.com/TechDocs/24594.pdf
#[allow(clippy::similar_names)]
pub(crate) fn detect_features() -> cache::Initializer {
    if cfg!(target_env = "sgx") {
        // doesn't support this because it is untrusted data
        return cache::Initializer::default();
    }

    // Calling `__cpuid`/`__cpuid_count` from here on is safe because the CPU
    // has `cpuid` support.

    // 0. EAX = 0: Basic Information:
    // - EAX returns the "Highest Function Parameter", that is, the maximum
    // leaf value for subsequent calls of `cpuinfo` in range [0,
    // 0x8000_0000]. - The vendor ID is stored in 12 u8 ascii chars,
    // returned in EBX, EDX, and   ECX (in that order):
    let (max_basic_leaf, vendor_id) = {
        let CpuidResult { eax: max_basic_leaf, ebx, ecx, edx } = __cpuid(0);
        let vendor_id: [[u8; 4]; 3] = [ebx.to_ne_bytes(), edx.to_ne_bytes(), ecx.to_ne_bytes()];
        let vendor_id: [u8; 12] = unsafe { mem::transmute(vendor_id) };
        (max_basic_leaf, vendor_id)
    };

    if max_basic_leaf < 1 {
        // Earlier Intel 486, CPUID not implemented
        return cache::Initializer::default();
    }

    let is_intel = vendor_id == *b"GenuineIntel";

    // As Hygon Dhyana originates from AMD technology and shares most of the architecture with
    // AMD's family 17h, but with different CPU Vendor ID("HygonGenuine")/Family series
    // number(Family 18h).
    //
    // For CPUID feature bits, Hygon Dhyana(family 18h) share the same definition with AMD
    // family 17h.
    //
    // Related AMD CPUID specification is https://www.amd.com/system/files/TechDocs/25481.pdf.
    // Related Hygon kernel patch can be found on
    // http://lkml.kernel.org/r/5ce86123a7b9dad925ac583d88d2f921040e859b.1538583282.git.puwen@hygon.cn
    let is_amd_or_hygon = vendor_id == *b"AuthenticAMD" || vendor_id == *b"HygonGenuine";

    // EAX = 1, ECX = 0: Queries "Processor Info and Feature Bits";
    // Contains information about most x86 features.
    let CpuidResult { ecx: proc_info_ecx, edx: proc_info_edx, .. } = __cpuid(0x0000_0001_u32);

    // EAX = 7: Queries "Extended Features";
    // Contains information about bmi,bmi2, and avx2 support.
    let (
        extended_features_ebx,
        extended_features_ecx,
        extended_features_edx,
        extended_features_eax_leaf_1,
        extended_features_edx_leaf_1,
    ) = if max_basic_leaf >= 7 {
        let CpuidResult { ebx, ecx, edx, .. } = __cpuid(0x0000_0007_u32);
        let CpuidResult { eax: eax_1, edx: edx_1, .. } =
            __cpuid_count(0x0000_0007_u32, 0x0000_0001_u32);
        (ebx, ecx, edx, eax_1, edx_1)
    } else {
        (0, 0, 0, 0, 0) // CPUID does not support "Extended Features"
    };

    // EAX = 0x8000_0000, ECX = 0: Get Highest Extended Function Supported
    // - EAX returns the max leaf value for extended information, that is,
    // `cpuid` calls in range [0x8000_0000; u32::MAX]:
    let CpuidResult { eax: extended_max_basic_leaf, .. } = __cpuid(0x8000_0000_u32);

    // EAX = 0x8000_0001, ECX=0: Queries "Extended Processor Info and Feature
    // Bits"
    let extended_proc_info_ecx = if extended_max_basic_leaf >= 0x8000_0001 {
        let CpuidResult { ecx, .. } = __cpuid(0x8000_0001_u32);
        ecx
    } else {
        0
    };

    // Detect if CPUID.19h available
    let kl_ebx = if bit::test32(extended_features_ecx, 23) {
        let CpuidResult { ebx, .. } = __cpuid(0x19);
        ebx
    } else {
        0
    };
    let kl = bit::test32(kl_ebx, 0);

    // `XSAVE` and `AVX` support:
    let cpu_xsave = bit::test32(proc_info_ecx, 26);

    // 1. Detect `OSXSAVE`, that is, whether the OS is AVX enabled and
    // supports saving the state of the AVX/AVX2 vector registers on
    // context-switches, see:
    //
    // - [intel: is avx enabled?][is_avx_enabled],
    // - [mozilla: sse.cpp][mozilla_sse_cpp].
    //
    // [is_avx_enabled]: https://software.intel.com/en-us/blogs/2011/04/14/is-avx-enabled
    // [mozilla_sse_cpp]: https://hg.mozilla.org/mozilla-central/file/64bab5cbb9b6/mozglue/build/SSE.cpp#l190
    let cpu_osxsave = cpu_xsave && bit::test32(proc_info_ecx, 27);

    // 2. The OS must have signaled the CPU that it supports saving and
    // restoring the:
    //
    // * SSE -> `XCR0.SSE[1]`
    // * AVX -> `XCR0.AVX[2]`
    // * AVX-512 -> `XCR0.AVX-512[7:5]`.
    // * AMX -> `XCR0.AMX[18:17]`
    // * APX -> `XCR0.APX[19]`
    //
    // by setting the corresponding bits of `XCR0` to `1`.
    let xcr0 = if cpu_osxsave {
        // SAFETY: Requires `xsave, which is checked by `osxsave`
        unsafe { _xgetbv(0) }
    } else {
        0
    };

    // Test `XCR0.SSE[1]` and `XCR0.AVX[2]` with the mask `0b110 == 6`:
    let os_avx_support = xcr0 & 6 == 6;
    // Test `XCR0.AVX-512[7:5]` with the mask `0b1110_0000 == 0xe0`:
    let os_avx512_support = xcr0 & 0xe0 == 0xe0;
    // Test `XCR0.AMX[18:17]` with the mask `0b110_0000_0000_0000_0000 == 0x60000`
    let os_amx_support = xcr0 & 0x60000 == 0x60000;
    // Test `XCR0.APX[19]` with the mask `0b1000_0000_0000_0000_0000 == 0x80000`
    let os_apx_support = xcr0 & 0x80000 == 0x80000;

    // For `xsaveopt`, `xsavec`, and `xsaves` we need to query:
    // Processor Extended State Enumeration Sub-leaf (EAX = 0DH,
    // ECX = 1):
    let proc_extended_state1_eax = if cpu_osxsave && max_basic_leaf >= 0x0d {
        let CpuidResult { eax: proc_extended_state1_eax, .. } = __cpuid_count(0x0d, 1);
        proc_extended_state1_eax
    } else {
        0
    };

    let amx_feature_flags_eax = if os_amx_support && max_basic_leaf >= 0x1e {
        let CpuidResult { eax: amx_feature_flags_eax, .. } = __cpuid_count(0x1e, 1);
        amx_feature_flags_eax
    } else {
        0
    };

    let avx = os_avx_support && bit::test32(proc_info_ecx, 28);
    let avx2 = os_avx_support && bit::test32(extended_features_ebx, 5);

    // FMA and F16C (use VEX encodings / AVX state):
    let fma = os_avx_support && bit::test32(proc_info_ecx, 12);
    let f16c = os_avx_support && bit::test32(proc_info_ecx, 29);

    // "Short" versions of AVX512 instructions
    let avxvnni = os_avx_support && bit::test32(extended_features_eax_leaf_1, 4);
    let avxifma = os_avx_support && bit::test32(extended_features_eax_leaf_1, 23);
    let avxvnniint8 = os_avx_support && bit::test32(extended_features_edx_leaf_1, 4);
    let avxneconvert = os_avx_support && bit::test32(extended_features_edx_leaf_1, 5);
    let avxvnniint16 = os_avx_support && bit::test32(extended_features_edx_leaf_1, 10);

    // For AVX-512 the OS also needs to support saving/restoring
    // the extended state, only then we enable AVX-512 support:
    // Also, Rust makes `avx512f` imply `fma` and `f16c`, because
    // otherwise the assembler is broken. But Intel doesn't guarantee
    // that `fma` and `f16c` are available with `avx512f`, so we
    // need to check for them separately.
    let avx512_f16c_fma = os_avx_support && os_avx512_support && f16c && fma;

    let avx10_1 = avx512_f16c_fma && bit::test32(extended_features_edx_leaf_1, 19);
    let avx10_version = if avx10_1 {
        let CpuidResult { ebx, .. } = __cpuid(0x24);
        Some(ebx & 0xff)
    } else {
        None
    };

    // Unfortunately, some Skylake chips erroneously report support for BMI1 and
    // BMI2 without actual support. These chips don't support AVX, and it seems
    // that all Intel chips with non-erroneous support BMI do (I didn't check
    // other vendors), so we can disable these flags for chips that don't also
    // report support for AVX.
    //
    // It's possible this will pessimize future chips that do support BMI and
    // not AVX, but this seems minor compared to a hard crash you get when
    // executing an unsupported instruction (to put it another way, it's safe
    // for us to under-report CPU features, but not to over-report them). Still,
    // to limit any impact this may have in the future, we only do this for
    // Intel chips, as it's a bug only present in their chips.
    //
    // This bug is documented as `SKL052` in the errata section of this document:
    // http://www.intel.com/content/dam/www/public/us/en/documents/specification-updates/desktop-6th-gen-core-family-spec-update.pdf
    let bmi_usable = !(is_intel && !avx);

    let set = FeatureSet {
        sse3: bit::test32(proc_info_ecx, 0),
        pclmulqdq: bit::test32(proc_info_ecx, 1),
        ssse3: bit::test32(proc_info_ecx, 9),
        cmpxchg16b: bit::test32(proc_info_ecx, 13),
        sse4_1: bit::test32(proc_info_ecx, 19),
        sse4_2: bit::test32(proc_info_ecx, 20),
        movbe: bit::test32(proc_info_ecx, 22),
        popcnt: bit::test32(proc_info_ecx, 23),
        aes: bit::test32(proc_info_ecx, 25),
        rdrand: bit::test32(proc_info_ecx, 30),
        rdseed: bit::test32(extended_features_ebx, 18),
        adx: bit::test32(extended_features_ebx, 19),
        rtm: bit::test32(extended_features_ebx, 11),
        tsc: bit::test32(proc_info_edx, 4),
        mmx: bit::test32(proc_info_edx, 23),
        fxsr: bit::test32(proc_info_edx, 24),
        sse: bit::test32(proc_info_edx, 25),
        sse2: bit::test32(proc_info_edx, 26),
        sha: bit::test32(extended_features_ebx, 29),

        gfni: bit::test32(extended_features_ecx, 8),
        movdiri: bit::test32(extended_features_ecx, 27),
        movdir64b: bit::test32(extended_features_ecx, 28),

        bmi1: bmi_usable && bit::test32(extended_features_ebx, 3),
        bmi2: bmi_usable && bit::test32(extended_features_ebx, 8),

        ermsb: bit::test32(extended_features_ebx, 9),

        clflushopt: bit::test32(extended_features_ebx, 23),

        movrs: bit::test32(extended_features_eax_leaf_1, 31),

        kl,
        widekl: kl && bit::test32(kl_ebx, 2),

        // This detects ABM on AMD CPUs and LZCNT on Intel CPUs.
        // On intel CPUs with popcnt, lzcnt implements the
        // "missing part" of ABM, so we map both to the same
        // internal feature.
        //
        // The `is_x86_feature_detected!("lzcnt")` macro then
        // internally maps to Feature::abm.
        lzcnt: bit::test32(extended_proc_info_ecx, 5),

        // These features are available on AMD arch CPUs:
        sse4a: is_amd_or_hygon && bit::test32(extended_proc_info_ecx, 6),
        tbm: is_amd_or_hygon && bit::test32(extended_proc_info_ecx, 21),

        // See "13.3 ENABLING THE XSAVE FEATURE SET AND XSAVE-ENABLED
        // FEATURES" in the "Intel® 64 and IA-32 Architectures Software
        // Developer's Manual, Volume 1: Basic Architecture":
        //
        // "Software enables the XSAVE feature set by setting
        // CR4.OSXSAVE[bit 18] to 1 (e.g., with the MOV to CR4
        // instruction). If this bit is 0, execution of any of XGETBV,
        // XRSTOR, XRSTORS, XSAVE, XSAVEC, XSAVEOPT, XSAVES, and XSETBV
        // causes an invalid-opcode exception (#UD)"
        xsave: cpu_osxsave && bit::test32(proc_info_ecx, 26),

        xsaveopt: bit::test32(proc_extended_state1_eax, 0),
        xsavec: bit::test32(proc_extended_state1_eax, 1),
        xsaves: bit::test32(proc_extended_state1_eax, 3),

        amx_tile: os_amx_support && bit::test32(extended_features_edx, 24),
        amx_int8: os_amx_support && bit::test32(extended_features_edx, 25),
        amx_bf16: os_amx_support && bit::test32(extended_features_edx, 22),
        amx_fp16: os_amx_support && bit::test32(extended_features_eax_leaf_1, 21),
        amx_complex: os_amx_support && bit::test32(extended_features_edx_leaf_1, 8),

        amx_fp8: bit::test32(amx_feature_flags_eax, 4),
        amx_avx512: bit::test32(amx_feature_flags_eax, 7),
        amx_movrs: bit::test32(amx_feature_flags_eax, 8),

        apxf: os_apx_support && bit::test32(extended_features_edx_leaf_1, 21),

        fma,
        f16c,

        // AVX/AVX2 and VEX/EVEX crypto extensions:
        avx,
        avx2,
        vaes: os_avx_support && bit::test32(extended_features_ecx, 9),
        vpclmulqdq: os_avx_support && bit::test32(extended_features_ecx, 10),

        xop: os_avx_support && is_amd_or_hygon && bit::test32(extended_proc_info_ecx, 11),

        avxvnni,
        avxifma,
        avxvnniint8,
        avxneconvert,
        avxvnniint16,

        sha512: os_avx_support && bit::test32(extended_features_eax_leaf_1, 0),
        sm3: os_avx_support && bit::test32(extended_features_eax_leaf_1, 1),
        sm4: os_avx_support && bit::test32(extended_features_eax_leaf_1, 2),

        avx512f: avx512_f16c_fma && bit::test32(extended_features_ebx, 16),
        avx512dq: avx512_f16c_fma && bit::test32(extended_features_ebx, 17),
        avx512ifma: avx512_f16c_fma && bit::test32(extended_features_ebx, 21),
        avx512pf: avx512_f16c_fma && bit::test32(extended_features_ebx, 26),
        avx512er: avx512_f16c_fma && bit::test32(extended_features_ebx, 27),
        avx512cd: avx512_f16c_fma && bit::test32(extended_features_ebx, 28),
        avx512bw: avx512_f16c_fma && bit::test32(extended_features_ebx, 30),
        avx512vl: avx512_f16c_fma && bit::test32(extended_features_ebx, 31),
        avx512vbmi: avx512_f16c_fma && bit::test32(extended_features_ecx, 1),
        avx512vbmi2: avx512_f16c_fma && bit::test32(extended_features_ecx, 6),
        avx512vnni: avx512_f16c_fma && bit::test32(extended_features_ecx, 11),
        avx512bitalg: avx512_f16c_fma && bit::test32(extended_features_ecx, 12),
        avx512vpopcntdq: avx512_f16c_fma && bit::test32(extended_features_ecx, 14),
        avx512vp2intersect: avx512_f16c_fma && bit::test32(extended_features_edx, 8),
        avx512fp16: avx512_f16c_fma && bit::test32(extended_features_edx, 23),
        avx512bf16: avx512_f16c_fma && bit::test32(extended_features_eax_leaf_1, 5),

        avx10_1,

        // AVX10.2 supports masked versions of dot-product instructions available in avxvnni etc,
        // so it doesn't make sense to have it without the unmasked versions
        avx10_2: avx10_version.is_some_and(|v| v >= 2) && avxvnni && avxvnniint8 && avxvnniint16,
    };

    set.into_initializer()
}
