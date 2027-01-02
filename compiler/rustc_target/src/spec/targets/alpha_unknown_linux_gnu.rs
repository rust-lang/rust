use std::borrow::Cow;

use rustc_abi::Endian;

use crate::spec::{
    Arch, Cc, LinkSelfContainedDefault, LinkerFlavor, Lld, PanicStrategy, StdCrate, StdSupport,
    Target, TargetMetadata, TargetOptions, base,
};

pub(crate) fn target() -> Target {
    let mut base = base::linux_gnu::opts();
    base.cpu = "ev56".into();
    base.max_atomic_width = Some(64);
    base.position_independent_executables = false;
    base.static_position_independent_executables = false;

    Target {
        llvm_target: "alpha-unknown-linux-gnu".into(),
        metadata: TargetMetadata {
            description: Some("DEC Alpha Linux (EV56 minimum, GCC backend)".into()),
            tier: Some(3),
            host_tools: Some(false),
            std: Some(false),
            standard_library_support: StdSupport {
                supported: Cow::Borrowed(&[StdCrate::Core]),
                default: Cow::Borrowed(&[StdCrate::Core]),
            },
        },
        pointer_width: 64,
        data_layout: "e-m:e-i64:64-i128:128-n32:64".into(),
        arch: Arch::Alpha,
        options: TargetOptions {
            endian: Endian::Little,
            mcount: "_mcount".into(),
            panic_strategy: PanicStrategy::Abort,
            disable_redzone: true,
            linker_flavor: LinkerFlavor::Gnu(Cc::Yes, Lld::No),
            link_self_contained: LinkSelfContainedDefault::False,
            default_codegen_backend: Some("gcc".into()),
            ..base
        },
    }
}
