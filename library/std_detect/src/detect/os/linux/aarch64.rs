//! Run-time feature detection for Aarch64 on Linux.

use super::auxvec;
use super::auxvec::AuxVec;
use crate::detect::{Feature, cache};

/* Defined in <https://github.com/torvalds/linux/blob/master/arch/arm64/include/uapi/asm/hwcap.h> */

const HWCAP_FP: usize = 1 << 0;
const HWCAP_ASIMD: usize = 1 << 1;
#[cfg(test)]
const HWCAP_EVTSTRM: usize = 1 << 2;
const HWCAP_AES: usize = 1 << 3;
const HWCAP_PMULL: usize = 1 << 4;
const HWCAP_SHA1: usize = 1 << 5;
const HWCAP_SHA2: usize = 1 << 6;
const HWCAP_CRC32: usize = 1 << 7;
const HWCAP_ATOMICS: usize = 1 << 8;
const HWCAP_FPHP: usize = 1 << 9;
const HWCAP_ASIMDHP: usize = 1 << 10;
#[cfg(test)]
const HWCAP_CPUID: usize = 1 << 11;
const HWCAP_ASIMDRDM: usize = 1 << 12;
const HWCAP_JSCVT: usize = 1 << 13;
const HWCAP_FCMA: usize = 1 << 14;
const HWCAP_LRCPC: usize = 1 << 15;
const HWCAP_DCPOP: usize = 1 << 16;
const HWCAP_SHA3: usize = 1 << 17;
const HWCAP_SM3: usize = 1 << 18;
const HWCAP_SM4: usize = 1 << 19;
const HWCAP_ASIMDDP: usize = 1 << 20;
const HWCAP_SHA512: usize = 1 << 21;
const HWCAP_SVE: usize = 1 << 22;
const HWCAP_ASIMDFHM: usize = 1 << 23;
const HWCAP_DIT: usize = 1 << 24;
const HWCAP_USCAT: usize = 1 << 25;
const HWCAP_ILRCPC: usize = 1 << 26;
const HWCAP_FLAGM: usize = 1 << 27;
const HWCAP_SSBS: usize = 1 << 28;
const HWCAP_SB: usize = 1 << 29;
const HWCAP_PACA: usize = 1 << 30;
const HWCAP_PACG: usize = 1 << 31;
// const HWCAP_GCS: usize = lp64_only_mask(32);
// const HWCAP_CMPBR: usize = lp64_only_mask(33);
// const HWCAP_FPRCVT: usize = lp64_only_mask(34);
// const HWCAP_F8MM8: usize = lp64_only_mask(35);
// const HWCAP_F8MM4: usize = lp64_only_mask(36);
// const HWCAP_SVE_F16MM: usize = lp64_only_mask(37);
// const HWCAP_SVE_ELTPERM: usize = lp64_only_mask(38);
// const HWCAP_SVE_AES2: usize = lp64_only_mask(39);
// const HWCAP_SVE_BFSCALE: usize = lp64_only_mask(40);
// const HWCAP_SVE2P2: usize = lp64_only_mask(41);
// const HWCAP_SME2P2: usize = lp64_only_mask(42);
// const HWCAP_SME_SBITPERM: usize = lp64_only_mask(43);
// const HWCAP_SME_AES: usize = lp64_only_mask(44);
// const HWCAP_SME_SFEXPA: usize = lp64_only_mask(45);
// const HWCAP_SME_STMOP: usize = lp64_only_mask(46);
// const HWCAP_SME_SMOP4: usize = lp64_only_mask(47);

const HWCAP2_DCPODP: usize = 1 << 0;
const HWCAP2_SVE2: usize = 1 << 1;
const HWCAP2_SVEAES: usize = 1 << 2;
const HWCAP2_SVEPMULL: usize = 1 << 3;
const HWCAP2_SVEBITPERM: usize = 1 << 4;
const HWCAP2_SVESHA3: usize = 1 << 5;
const HWCAP2_SVESM4: usize = 1 << 6;
const HWCAP2_FLAGM2: usize = 1 << 7;
const HWCAP2_FRINT: usize = 1 << 8;
// const HWCAP2_SVEI8MM: usize = 1 << 9;
const HWCAP2_SVEF32MM: usize = 1 << 10;
const HWCAP2_SVEF64MM: usize = 1 << 11;
// const HWCAP2_SVEBF16: usize = 1 << 12;
const HWCAP2_I8MM: usize = 1 << 13;
const HWCAP2_BF16: usize = 1 << 14;
// const HWCAP2_DGH: usize = 1 << 15;
const HWCAP2_RNG: usize = 1 << 16;
const HWCAP2_BTI: usize = 1 << 17;
const HWCAP2_MTE: usize = 1 << 18;
const HWCAP2_ECV: usize = 1 << 19;
// const HWCAP2_AFP: usize = 1 << 20;
// const HWCAP2_RPRES: usize = 1 << 21;
// const HWCAP2_MTE3: usize = 1 << 22;
const HWCAP2_SME: usize = 1 << 23;
const HWCAP2_SME_I16I64: usize = 1 << 24;
const HWCAP2_SME_F64F64: usize = 1 << 25;
// const HWCAP2_SME_I8I32: usize = 1 << 26;
// const HWCAP2_SME_F16F32: usize = 1 << 27;
// const HWCAP2_SME_B16F32: usize = 1 << 28;
// const HWCAP2_SME_F32F32: usize = 1 << 29;
const HWCAP2_SME_FA64: usize = 1 << 30;
const HWCAP2_WFXT: usize = 1 << 31;
// const HWCAP2_EBF16: usize = lp64_only_mask(32);
// const HWCAP2_SVE_EBF16: usize = lp64_only_mask(33);
const HWCAP2_CSSC: usize = lp64_only_mask(34);
// const HWCAP2_RPRFM: usize = lp64_only_mask(35);
const HWCAP2_SVE2P1: usize = lp64_only_mask(36);
const HWCAP2_SME2: usize = lp64_only_mask(37);
const HWCAP2_SME2P1: usize = lp64_only_mask(38);
// const HWCAP2_SME_I16I32: usize = lp64_only_mask(39);
// const HWCAP2_SME_BI32I32: usize = lp64_only_mask(40);
const HWCAP2_SME_B16B16: usize = lp64_only_mask(41);
const HWCAP2_SME_F16F16: usize = lp64_only_mask(42);
const HWCAP2_MOPS: usize = lp64_only_mask(43);
const HWCAP2_HBC: usize = lp64_only_mask(44);
const HWCAP2_SVE_B16B16: usize = lp64_only_mask(45);
const HWCAP2_LRCPC3: usize = lp64_only_mask(46);
const HWCAP2_LSE128: usize = lp64_only_mask(47);
const HWCAP2_FPMR: usize = lp64_only_mask(48);
const HWCAP2_LUT: usize = lp64_only_mask(49);
const HWCAP2_FAMINMAX: usize = lp64_only_mask(50);
const HWCAP2_F8CVT: usize = lp64_only_mask(51);
const HWCAP2_F8FMA: usize = lp64_only_mask(52);
const HWCAP2_F8DP4: usize = lp64_only_mask(53);
const HWCAP2_F8DP2: usize = lp64_only_mask(54);
// const HWCAP2_F8E4M3: usize = lp64_only_mask(55);
// const HWCAP2_F8E5M2: usize = lp64_only_mask(56);
const HWCAP2_SME_LUTV2: usize = lp64_only_mask(57);
const HWCAP2_SME_F8F16: usize = lp64_only_mask(58);
const HWCAP2_SME_F8F32: usize = lp64_only_mask(59);
const HWCAP2_SME_SF8FMA: usize = lp64_only_mask(60);
const HWCAP2_SME_SF8DP4: usize = lp64_only_mask(61);
const HWCAP2_SME_SF8DP2: usize = lp64_only_mask(62);
// const HWCAP2_POE: usize = lp64_only_mask(63);

// const HWCAP3_MTE_FAR: usize = 1 << 0;
// const HWCAP3_MTE_STORE_ONLY: usize = 1 << 1;
// const HWCAP3_LSFE: usize = 1 << 2;
// const HWCAP3_LS64: usize = 1 << 3;
// const HWCAP3_SVE_B16MM: usize = 1 << 4;
// const HWCAP3_SVE2P3: usize = 1 << 5;
// const HWCAP3_SME_LUT6: usize = 1 << 6;
// const HWCAP3_SME2P3: usize = 1 << 7;
// const HWCAP3_F16MM: usize = 1 << 8;
// const HWCAP3_F16F32DOT: usize = 1 << 9;
// const HWCAP3_F16F32MM: usize = 1 << 10;
// const HWCAP3_SVE_LUT6: usize = 1 << 11;

/// Try to read the features from the auxiliary vector.
pub(crate) fn detect_features() -> cache::Initializer {
    #[cfg(target_os = "android")]
    let is_exynos9810 = {
        // Samsung Exynos 9810 has a bug that big and little cores have different
        // ISAs. And on older Android (pre-9), the kernel incorrectly reports
        // that features available only on some cores are available on all cores.
        // https://reviews.llvm.org/D114523
        let mut arch = [0_u8; libc::PROP_VALUE_MAX as usize];
        let len = unsafe {
            libc::__system_property_get(c"ro.arch".as_ptr(), arch.as_mut_ptr() as *mut libc::c_char)
        };
        // On Exynos, ro.arch is not available on Android 12+, but it is fine
        // because Android 9+ includes the fix.
        len > 0 && arch.starts_with(b"exynos9810")
    };
    #[cfg(not(target_os = "android"))]
    let is_exynos9810 = false;

    let auxv = auxvec::auxv().unwrap_or_default();
    auxv_cache(auxv, is_exynos9810)
}

/// Initializes the cache from the feature -bits.
///
/// The feature dependencies here come directly from LLVM's feature definitions:
/// <https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AArch64/AArch64.td>
fn auxv_cache(auxv: AuxVec, is_exynos9810: bool) -> cache::Initializer {
    let mut value = cache::Initializer::default();
    let mut enable_feature = |f, enable| {
        if enable {
            value.set(f as u32);
        }
    };

    // AT_HWCAP
    let fp = auxv.hwcap & HWCAP_FP != 0;
    let asimd = auxv.hwcap & HWCAP_ASIMD != 0;
    let aes = auxv.hwcap & HWCAP_AES != 0;
    let pmull = auxv.hwcap & HWCAP_PMULL != 0;
    let sha1 = auxv.hwcap & HWCAP_SHA1 != 0;
    let sha2 = auxv.hwcap & HWCAP_SHA2 != 0;
    let crc32 = auxv.hwcap & HWCAP_CRC32 != 0;
    let atomics = auxv.hwcap & HWCAP_ATOMICS != 0;
    let fphp = auxv.hwcap & HWCAP_FPHP != 0;
    let asimdhp = auxv.hwcap & HWCAP_ASIMDHP != 0;
    let asimdrdm = auxv.hwcap & HWCAP_ASIMDRDM != 0;
    let jscvt = auxv.hwcap & HWCAP_JSCVT != 0;
    let fcma = auxv.hwcap & HWCAP_FCMA != 0;
    let lrcpc = auxv.hwcap & HWCAP_LRCPC != 0;
    let dcpop = auxv.hwcap & HWCAP_DCPOP != 0;
    let sha3 = auxv.hwcap & HWCAP_SHA3 != 0;
    let sm3 = auxv.hwcap & HWCAP_SM3 != 0;
    let sm4 = auxv.hwcap & HWCAP_SM4 != 0;
    let asimddp = auxv.hwcap & HWCAP_ASIMDDP != 0;
    let sha512 = auxv.hwcap & HWCAP_SHA512 != 0;
    let sve = auxv.hwcap & HWCAP_SVE != 0;
    let fhm = auxv.hwcap & HWCAP_ASIMDFHM != 0;
    let dit = auxv.hwcap & HWCAP_DIT != 0;
    let uscat = auxv.hwcap & HWCAP_USCAT != 0;
    let ilrcpc = auxv.hwcap & HWCAP_ILRCPC != 0;
    let flagm = auxv.hwcap & HWCAP_FLAGM != 0;
    let ssbs = auxv.hwcap & HWCAP_SSBS != 0;
    let sb = auxv.hwcap & HWCAP_SB != 0;
    let paca = auxv.hwcap & HWCAP_PACA != 0;
    let pacg = auxv.hwcap & HWCAP_PACG != 0;

    // AT_HWCAP2
    let dcpodp = auxv.hwcap2 & HWCAP2_DCPODP != 0;
    let sve2 = auxv.hwcap2 & HWCAP2_SVE2 != 0;
    let sveaes = auxv.hwcap2 & HWCAP2_SVEAES != 0;
    let svepmull = auxv.hwcap2 & HWCAP2_SVEPMULL != 0;
    let svebitperm = auxv.hwcap2 & HWCAP2_SVEBITPERM != 0;
    let svesha3 = auxv.hwcap2 & HWCAP2_SVESHA3 != 0;
    let svesm4 = auxv.hwcap2 & HWCAP2_SVESM4 != 0;
    let flagm2 = auxv.hwcap2 & HWCAP2_FLAGM2 != 0;
    let frint = auxv.hwcap2 & HWCAP2_FRINT != 0;
    let svef32mm = auxv.hwcap2 & HWCAP2_SVEF32MM != 0;
    let svef64mm = auxv.hwcap2 & HWCAP2_SVEF64MM != 0;
    let i8mm = auxv.hwcap2 & HWCAP2_I8MM != 0;
    let bf16 = auxv.hwcap2 & HWCAP2_BF16 != 0;
    let rng = auxv.hwcap2 & HWCAP2_RNG != 0;
    let bti = auxv.hwcap2 & HWCAP2_BTI != 0;
    let mte = auxv.hwcap2 & HWCAP2_MTE != 0;
    let ecv = auxv.hwcap2 & HWCAP2_ECV != 0;
    let sme = auxv.hwcap2 & HWCAP2_SME != 0;
    let smei16i64 = auxv.hwcap2 & HWCAP2_SME_I16I64 != 0;
    let smef64f64 = auxv.hwcap2 & HWCAP2_SME_F64F64 != 0;
    let smefa64 = auxv.hwcap2 & HWCAP2_SME_FA64 != 0;
    let wfxt = auxv.hwcap2 & HWCAP2_WFXT != 0;
    let cssc = auxv.hwcap2 & HWCAP2_CSSC != 0;
    let sve2p1 = auxv.hwcap2 & HWCAP2_SVE2P1 != 0;
    let sme2 = auxv.hwcap2 & HWCAP2_SME2 != 0;
    let sme2p1 = auxv.hwcap2 & HWCAP2_SME2P1 != 0;
    let smeb16b16 = auxv.hwcap2 & HWCAP2_SME_B16B16 != 0;
    let smef16f16 = auxv.hwcap2 & HWCAP2_SME_F16F16 != 0;
    let mops = auxv.hwcap2 & HWCAP2_MOPS != 0;
    let hbc = auxv.hwcap2 & HWCAP2_HBC != 0;
    let sveb16b16 = auxv.hwcap2 & HWCAP2_SVE_B16B16 != 0;
    let lrcpc3 = auxv.hwcap2 & HWCAP2_LRCPC3 != 0;
    let lse128 = auxv.hwcap2 & HWCAP2_LSE128 != 0;
    let fpmr = auxv.hwcap2 & HWCAP2_FPMR != 0;
    let lut = auxv.hwcap2 & HWCAP2_LUT != 0;
    let faminmax = auxv.hwcap2 & HWCAP2_FAMINMAX != 0;
    let f8cvt = auxv.hwcap2 & HWCAP2_F8CVT != 0;
    let f8fma = auxv.hwcap2 & HWCAP2_F8FMA != 0;
    let f8dp4 = auxv.hwcap2 & HWCAP2_F8DP4 != 0;
    let f8dp2 = auxv.hwcap2 & HWCAP2_F8DP2 != 0;
    let smelutv2 = auxv.hwcap2 & HWCAP2_SME_LUTV2 != 0;
    let smef8f16 = auxv.hwcap2 & HWCAP2_SME_F8F16 != 0;
    let smef8f32 = auxv.hwcap2 & HWCAP2_SME_F8F32 != 0;
    let smesf8fma = auxv.hwcap2 & HWCAP2_SME_SF8FMA != 0;
    let smesf8dp4 = auxv.hwcap2 & HWCAP2_SME_SF8DP4 != 0;
    let smesf8dp2 = auxv.hwcap2 & HWCAP2_SME_SF8DP2 != 0;

    // Samsung Exynos 9810 has a bug that big and little cores have different
    // ISAs. And on older Android (pre-9), the kernel incorrectly reports
    // that features available only on some cores are available on all cores.
    // So, only check features that are known to be available on exynos-m3:
    // $ rustc --print cfg --target aarch64-linux-android -C target-cpu=exynos-m3 | grep target_feature
    // See also <https://github.com/rust-lang/stdarch/pull/1378#discussion_r1103748342>.
    if is_exynos9810 {
        enable_feature(Feature::fp, fp);
        enable_feature(Feature::crc, crc32);
        // ASIMD support requires float support - if half-floats are
        // supported, it also requires half-float support:
        let asimd_enabled = fp && asimd && (!fphp | asimdhp);
        enable_feature(Feature::asimd, asimd_enabled);
        // Cryptographic extensions require ASIMD
        // AES also covers FEAT_PMULL
        enable_feature(Feature::aes, aes && pmull && asimd_enabled);
        enable_feature(Feature::sha2, sha1 && sha2 && asimd_enabled);
        return value;
    }

    enable_feature(Feature::fp, fp);
    // Half-float support requires float support
    enable_feature(Feature::fp16, fp && fphp);
    // FHM (fp16fml in LLVM) requires half float support
    enable_feature(Feature::fhm, fphp && fhm);
    enable_feature(Feature::pmull, pmull);
    enable_feature(Feature::crc, crc32);
    enable_feature(Feature::lse, atomics);
    enable_feature(Feature::lse2, uscat);
    enable_feature(Feature::lse128, lse128 && atomics);
    enable_feature(Feature::rcpc, lrcpc);
    // RCPC2 (rcpc-immo in LLVM) requires RCPC support
    let rcpc2_enabled = ilrcpc && lrcpc;
    enable_feature(Feature::rcpc2, rcpc2_enabled);
    enable_feature(Feature::rcpc3, lrcpc3 && rcpc2_enabled);
    enable_feature(Feature::dit, dit);
    enable_feature(Feature::flagm, flagm);
    enable_feature(Feature::flagm2, flagm2);
    enable_feature(Feature::ssbs, ssbs);
    enable_feature(Feature::sb, sb);
    enable_feature(Feature::paca, paca);
    enable_feature(Feature::pacg, pacg);
    // enable_feature(Feature::pauth_lr, pauthlr);
    enable_feature(Feature::dpb, dcpop);
    enable_feature(Feature::dpb2, dcpodp);
    enable_feature(Feature::rand, rng);
    enable_feature(Feature::bti, bti);
    enable_feature(Feature::mte, mte);
    // jsconv requires float support
    enable_feature(Feature::jsconv, jscvt && fp);
    enable_feature(Feature::rdm, asimdrdm);
    enable_feature(Feature::dotprod, asimddp);
    enable_feature(Feature::frintts, frint);

    // FEAT_I8MM & FEAT_BF16 also include optional SVE components which linux exposes
    // separately. We ignore that distinction here.
    enable_feature(Feature::i8mm, i8mm);
    enable_feature(Feature::bf16, bf16);

    // ASIMD support requires float support - if half-floats are
    // supported, it also requires half-float support:
    let asimd_enabled = fp && asimd && (!fphp | asimdhp);
    enable_feature(Feature::asimd, asimd_enabled);
    // ASIMD extensions require ASIMD support:
    enable_feature(Feature::fcma, fcma && asimd_enabled);
    enable_feature(Feature::sve, sve && asimd_enabled);

    // SVE extensions require SVE & ASIMD
    enable_feature(Feature::f32mm, svef32mm && sve && asimd_enabled);
    enable_feature(Feature::f64mm, svef64mm && sve && asimd_enabled);

    // Cryptographic extensions require ASIMD
    enable_feature(Feature::aes, aes && pmull && asimd_enabled);
    enable_feature(Feature::sha2, sha1 && sha2 && asimd_enabled);
    // SHA512/SHA3 require SHA1 & SHA256
    enable_feature(Feature::sha3, sha512 && sha3 && sha1 && sha2 && asimd_enabled);
    enable_feature(Feature::sm4, sm3 && sm4 && asimd_enabled);

    // SVE2 requires SVE
    let sve2_enabled = sve2 && sve && asimd_enabled;
    enable_feature(Feature::sve2, sve2_enabled);
    enable_feature(Feature::sve2p1, sve2p1 && sve2_enabled);
    // SVE2 extensions require SVE2 and crypto features
    enable_feature(Feature::sve2_aes, sveaes && svepmull && sve2_enabled && aes);
    enable_feature(Feature::sve2_sm4, svesm4 && sve2_enabled && sm3 && sm4);
    enable_feature(Feature::sve2_sha3, svesha3 && sve2_enabled && sha512 && sha3 && sha1 && sha2);
    enable_feature(Feature::sve2_bitperm, svebitperm && sve2);
    enable_feature(Feature::sve_b16b16, bf16 && sveb16b16);
    enable_feature(Feature::hbc, hbc);
    enable_feature(Feature::mops, mops);
    enable_feature(Feature::ecv, ecv);
    enable_feature(Feature::lut, lut);
    enable_feature(Feature::cssc, cssc);
    enable_feature(Feature::fpmr, fpmr);
    enable_feature(Feature::faminmax, faminmax);
    let fp8_enabled = f8cvt && asimd;
    enable_feature(Feature::fp8, fp8_enabled);
    let fp8fma_enabled = f8fma && fp8_enabled;
    enable_feature(Feature::fp8fma, fp8fma_enabled);
    let fp8dot4_enabled = f8dp4 && fp8fma_enabled;
    enable_feature(Feature::fp8dot4, fp8dot4_enabled);
    enable_feature(Feature::fp8dot2, f8dp2 && fp8dot4_enabled);
    enable_feature(Feature::wfxt, wfxt);
    let sme_enabled = sme && bf16;
    enable_feature(Feature::sme, sme_enabled);
    enable_feature(Feature::sme_i16i64, smei16i64 && sme_enabled);
    enable_feature(Feature::sme_f64f64, smef64f64 && sme_enabled);
    enable_feature(Feature::sme_fa64, smefa64 && sme_enabled && sve2_enabled);
    let sme2_enabled = sme2 && sme_enabled;
    enable_feature(Feature::sme2, sme2_enabled);
    enable_feature(Feature::sme2p1, sme2p1 && sme2_enabled);
    enable_feature(Feature::sme_b16b16, sme2_enabled && bf16 && sveb16b16 && smeb16b16);
    enable_feature(Feature::sme_f16f16, smef16f16 && sme2_enabled);
    enable_feature(Feature::sme_lutv2, smelutv2);
    let sme_f8f32_enabled = smef8f32 && sme2_enabled && fp8_enabled;
    enable_feature(Feature::sme_f8f32, sme_f8f32_enabled);
    enable_feature(Feature::sme_f8f16, smef8f16 && sme_f8f32_enabled);
    let ssve_fp8fma_enabled = smesf8fma && sme2_enabled && fp8_enabled;
    enable_feature(Feature::ssve_fp8fma, ssve_fp8fma_enabled);
    let ssve_fp8dot4_enabled = smesf8dp4 && ssve_fp8fma_enabled;
    enable_feature(Feature::ssve_fp8dot4, ssve_fp8dot4_enabled);
    enable_feature(Feature::ssve_fp8dot2, smesf8dp2 && ssve_fp8dot4_enabled);

    value
}

/// Hardware capabilities from bits 32 to 63 should only be tested on LP64 targets with 64 bits
/// `usize`. On ILP32 targets like `aarch64-unknown-linux-gnu_ilp32`, these hardware capabilities
/// will default to `false`. See <https://github.com/rust-lang/rust/issues/146230>.
const fn lp64_only_mask(n: u32) -> usize {
    cfg_select! {
        target_pointer_width = "64" => 1 << n,
        target_pointer_width = "32" => {
            let _ = n; // unused
            0
        }
    }
}

#[cfg(target_endian = "little")]
#[cfg(test)]
mod tests;
