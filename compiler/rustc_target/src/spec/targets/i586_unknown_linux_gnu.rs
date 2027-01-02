use crate::spec::{StdCrate, StdSupport, Target, TargetMetadata};

pub(crate) fn target() -> Target {
    let mut base = super::i686_unknown_linux_gnu::target();
    base.rustc_abi = None; // overwrite the SSE2 ABI set by the base target
    base.cpu = "pentium".into();
    base.llvm_target = "i586-unknown-linux-gnu".into();
    base.metadata = TargetMetadata {
        description: Some("x86-32 Linux without SSE (kernel 3.2, glibc 2.17+)".into()),
        tier: Some(3),
        host_tools: Some(false),
        std: Some(true),
        standard_library_support: StdSupport::from_crate(StdCrate::Std),
    };
    base
}
