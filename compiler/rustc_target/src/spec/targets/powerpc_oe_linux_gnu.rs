use crate::spec::{StdCrate, StdSupport, Target, TargetMetadata};

pub(crate) fn target() -> Target {
    let mut base = super::powerpc_unknown_linux_gnu::target();

    base.metadata = TargetMetadata {
        description: Some("PowerPC Linux (kernel 4.20, glibc 2.29) for yocto".into()),
        tier: Some(3),
        host_tools: Some(false),
        std: Some(true),
        standard_library_support: StdSupport::from_crate(StdCrate::Std),
    };

    base.llvm_target = "powerpc-oe-linux-gnu".into();
    base.options.linker = Some("powerpc-oe-linux-gcc".into());

    base
}
