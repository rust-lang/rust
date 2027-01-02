//! Run-time feature detection on MIPS.

features! {
    @TARGET: mips;
    @CFG: any(
        target_arch = "mips",
        target_arch = "mips32r6",
        target_arch = "mips64",
        target_arch = "mips64r6"
    );
    @MACRO_NAME: is_mips_feature_detected;
    @CACHED_MACRO_NAME: __is_mips_feature_detected;
    @MACRO_STABILITY: #[unstable(feature = "stdarch_mips_feature_detection", issue = "111188")]
    @PRE_TABLE_DOCS:
    @POST_TABLE_DOCS:
    @EXAMPLE_FEATURE: "msa";
    @SHOW_LINUX_COLUMN: false;
    @FEATURE: #[unstable(feature = "stdarch_mips_feature_detection", issue = "111188")] msa: "msa";
    /// MIPS SIMD Architecture (MSA)
}
