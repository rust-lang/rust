use rustc_abi::Signedness;

use crate::spec::{
    Arch, CTypes, Cc, LinkerFlavor, Lld, StackProbeType, StdCrate, StdSupport, Target,
    TargetMetadata, TargetOptions, base,
};

pub(crate) fn target() -> Target {
    Target {
        llvm_target: "x86_64-unknown-linux-musl".into(),
        metadata: TargetMetadata {
            description: Some("64-bit Unikraft with musl 1.2.5".into()),
            tier: Some(3),
            host_tools: Some(false),
            std: Some(true),
            standard_library_support: StdSupport::from_crate(StdCrate::Std),
        },
        pointer_width: 64,
        arch: Arch::X86_64,
        data_layout:
            "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128".into(),
        options: TargetOptions {
            cpu: "x86-64".into(),
            c_types: CTypes::lp64(Signedness::Signed),
            plt_by_default: false,
            pre_link_args: TargetOptions::link_args(LinkerFlavor::Gnu(Cc::Yes, Lld::No), &["-m64"]),
            max_atomic_width: Some(64),
            stack_probes: StackProbeType::Inline,
            ..base::unikraft_linux_musl::opts()
        },
    }
}
