use crate::spec::{StdCrate, StdSupport, Target, TargetMetadata, TargetOptions};

pub(crate) fn target() -> Target {
    let mut base = super::x86_64_unknown_linux_gnu::target();

    base.metadata = TargetMetadata {
        description: Some("64-bit Vega OS (glibc 2.35)".into()),
        tier: Some(3),
        host_tools: Some(false),
        std: Some(true),
        standard_library_support: StdSupport::from_crate(StdCrate::Std),
    };

    base.options = TargetOptions { vendor: "vega".into(), only_cdylib: true, ..base.options };

    base
}
