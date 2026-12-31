use rustc_abi::Signedness;

use crate::spec::{
    Arch, CTypes, Cc, CfgAbi, LinkerFlavor, Lld, LlvmAbi, StackProbeType, StdCrate, StdSupport,
    Target, TargetMetadata, TargetOptions, base,
};

pub(crate) fn target() -> Target {
    let mut base = base::linux_musl::opts();
    base.cpu = "ppc64le".into();
    base.add_pre_link_args(LinkerFlavor::Gnu(Cc::Yes, Lld::No), &["-m64"]);
    base.max_atomic_width = Some(64);
    base.stack_probes = StackProbeType::Inline;
    // FIXME(compiler-team#422): musl targets should be dynamically linked by default.
    base.crt_static_default = true;
    base.cfg_abi = CfgAbi::ElfV2;
    base.llvm_abiname = LlvmAbi::ElfV2;
    base.c_types = CTypes::lp64(Signedness::Unsigned);

    Target {
        llvm_target: "powerpc64le-unknown-linux-musl".into(),
        metadata: TargetMetadata {
            description: Some("64-bit PowerPC Linux with musl 1.2.5, Little Endian".into()),
            tier: Some(2),
            host_tools: Some(true),
            std: Some(true),
            standard_library_support: StdSupport::from_crate(StdCrate::Std),
        },
        pointer_width: 64,
        data_layout: "e-m:e-Fn32-i64:64-i128:128-n32:64-S128-v256:256:256-v512:512:512".into(),
        arch: Arch::PowerPC64,
        options: TargetOptions { mcount: "_mcount".into(), ..base },
    }
}
