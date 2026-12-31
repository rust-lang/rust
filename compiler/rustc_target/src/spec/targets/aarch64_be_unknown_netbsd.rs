use rustc_abi::{Endian, Signedness};

use crate::spec::{
    Arch, CTypes, StackProbeType, StdCrate, StdSupport, Target, TargetMetadata, TargetOptions, base,
};

pub(crate) fn target() -> Target {
    Target {
        llvm_target: "aarch64_be-unknown-netbsd".into(),
        metadata: TargetMetadata {
            description: Some("ARM64 NetBSD (big-endian)".into()),
            tier: Some(3),
            host_tools: Some(true),
            std: Some(true),
            standard_library_support: StdSupport::from_crate(StdCrate::Std),
        },
        pointer_width: 64,
        data_layout: "E-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32".into(),
        arch: Arch::AArch64,
        options: TargetOptions {
            c_types: CTypes::lp64(Signedness::Unsigned),
            mcount: "__mcount".into(),
            max_atomic_width: Some(128),
            stack_probes: StackProbeType::Inline,
            endian: Endian::Big,
            ..base::netbsd::opts()
        },
    }
}
