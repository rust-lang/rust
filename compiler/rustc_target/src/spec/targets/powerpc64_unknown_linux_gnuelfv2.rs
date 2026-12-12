use rustc_abi::{Endian, Signedness};

use crate::spec::{
    Arch, CTypes, Cc, CfgAbi, LinkerFlavor, Lld, LlvmAbi, StackProbeType, StdCrate, StdSupport,
    Target, TargetMetadata, TargetOptions, base,
};

pub(crate) fn target() -> Target {
    let mut base = base::linux_gnu::opts();
    base.cpu = "ppc64".into();
    base.add_pre_link_args(LinkerFlavor::Gnu(Cc::Yes, Lld::No), &["-m64"]);
    base.max_atomic_width = Some(64);
    base.stack_probes = StackProbeType::Inline;
    base.cfg_abi = CfgAbi::ElfV2;
    base.llvm_abiname = LlvmAbi::ElfV2;
    base.c_types = CTypes::lp64(Signedness::Unsigned);

    Target {
        llvm_target: "powerpc64-unknown-linux-gnu".into(),
        metadata: TargetMetadata {
            description: Some("PPC64 Linux (ELFv2 ABI, kernel 3.2, glibc 2.17)".into()),
            tier: Some(3),
            host_tools: Some(false),
            std: Some(true),
            standard_library_support: StdSupport::from_crate(StdCrate::Std),
        },
        pointer_width: 64,
        data_layout: "E-m:e-Fn32-i64:64-i128:128-n32:64-S128-v256:256:256-v512:512:512".into(),
        arch: Arch::PowerPC64,
        options: TargetOptions { endian: Endian::Big, mcount: "_mcount".into(), ..base },
    }
}
