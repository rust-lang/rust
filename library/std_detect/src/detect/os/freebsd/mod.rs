//! Run-time feature detection on FreeBSD

cfg_select! {
    target_arch = "aarch64" => {
        #[expect(dead_code, reason = "checked but unused")]
        mod auxvec;
        mod aarch64;
        pub(crate) use self::aarch64::detect_features;
    }
    target_arch = "arm" => {
        mod auxvec;
        mod arm;
        pub(crate) use self::arm::detect_features;
    }
    target_arch = "powerpc64" => {
        mod auxvec;
        mod powerpc;
        pub(crate) use self::powerpc::detect_features;
    }
    _ => {
        #[expect(dead_code, reason = "checked but unused")]
        mod auxvec;
        use crate::detect::cache;
        /// Performs run-time feature detection.
        pub(crate) fn detect_features() -> cache::Initializer {
            cache::Initializer::default()
        }
    }
}
