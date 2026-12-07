//! Run-time feature detection on SPARC.

features! {
    @TARGET: sparc;
    @CFG: any(target_arch = "sparc", target_arch = "sparc64");
    @MACRO_NAME: is_sparc_feature_detected;
    @MACRO_STABILITY: #[unstable(feature = "stdarch_sparc_feature_detection", issue = "167169")]
    @PRE_TABLE_DOCS:
    @POST_TABLE_DOCS:
    @EXAMPLE_FEATURE: "vsx";
    @SHOW_LINUX_COLUMN: false;

    @FEATURE: #[unstable(feature = "stdarch_sparc_feature_detection", issue = "167169")] v9: "v9";
    /// SPARC V9
    @FEATURE: #[unstable(feature = "stdarch_sparc_feature_detection", issue = "167169")] v8plus: "v8plus";
    /// SPARC V9 features with 32-bit SPARC V8 ABI (for running 32-bit software on newer hardware)
    @FEATURE: #[unstable(feature = "stdarch_sparc_feature_detection", issue = "167169")] vis: "vis";
    without cfg check: true; // recognized by llvm but not rustc
    /// Visual Instruction Set (VIS)
    @FEATURE: #[unstable(feature = "stdarch_sparc_feature_detection", issue = "167169")] vis2: "vis2";
    without cfg check: true; // recognized by llvm but not rustc
    /// Visual Instruction Set (VIS) version 2.0
    @FEATURE: #[unstable(feature = "stdarch_sparc_feature_detection", issue = "167169")] vis3: "vis3";
    without cfg check: true; // recognized by llvm but not rustc
    /// Visual Instruction Set (VIS) version 3.0
    @FEATURE: #[unstable(feature = "stdarch_sparc_feature_detection", issue = "167169")] fsmuld: "fsmuld";
    without cfg check: true; // not yet known by LLVM
    /// Floating-point Multiply Single to Double
    @FEATURE: #[unstable(feature = "stdarch_sparc_feature_detection", issue = "167169")] fmaf: "fmaf";
    without cfg check: true; // not yet known by LLVM
    /// Fused multiply-add instructions
}
