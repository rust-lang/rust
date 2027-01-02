//! Run-time feature detection on PowerPC.

features! {
    @TARGET: powerpc;
    @CFG: any(target_arch = "powerpc", target_arch = "powerpc64");
    @MACRO_NAME: is_powerpc_feature_detected;
    @CACHED_MACRO_NAME: __is_powerpc_feature_detected;
    @MACRO_STABILITY: #[unstable(feature = "stdarch_powerpc_feature_detection", issue = "111191")]
    @PRE_TABLE_DOCS:
    @POST_TABLE_DOCS:
    @EXAMPLE_FEATURE: "vsx";
    @SHOW_LINUX_COLUMN: false;
    @FEATURE: #[unstable(feature = "stdarch_powerpc_feature_detection", issue = "111191")] altivec: "altivec";
    /// Altivec
    @FEATURE: #[unstable(feature = "stdarch_powerpc_feature_detection", issue = "111191")] vsx: "vsx";
    /// VSX
    @FEATURE: #[unstable(feature = "stdarch_powerpc_feature_detection", issue = "111191")] power8: "power8";
    without cfg check: true;
    /// Power8
    @FEATURE: #[unstable(feature = "stdarch_powerpc_feature_detection", issue = "111191")] power8_altivec: "power8-altivec";
    /// Power8 altivec
    @FEATURE: #[unstable(feature = "stdarch_powerpc_feature_detection", issue = "111191")] power8_vector: "power8-vector";
    /// Power8 vector
    @FEATURE: #[unstable(feature = "stdarch_powerpc_feature_detection", issue = "111191")] power8_crypto: "power8-crypto";
    /// Power8 crypto
    @FEATURE: #[unstable(feature = "stdarch_powerpc_feature_detection", issue = "111191")] power9: "power9";
    without cfg check: true;
    /// Power9
    @FEATURE: #[unstable(feature = "stdarch_powerpc_feature_detection", issue = "111191")] power9_altivec: "power9-altivec";
    /// Power9 altivec
    @FEATURE: #[unstable(feature = "stdarch_powerpc_feature_detection", issue = "111191")] power9_vector: "power9-vector";
    /// Power9 vector
}
