use rustc_abi::{Endian, Signedness};

use crate::spec::{
    Arch, CTypes, StackProbeType, StdCrate, StdSupport, Target, TargetMetadata, TargetOptions, base,
};

pub(crate) fn target() -> Target {
    Target {
        llvm_target: "aarch64_be-unknown-hermit".into(),
        metadata: TargetMetadata {
            description: Some("ARM64 Hermit (big-endian)".into()),
            tier: Some(3),
            host_tools: Some(false),
            std: Some(true),
            standard_library_support: StdSupport::from_crate(StdCrate::Std),
        },
        pointer_width: 64,
        arch: Arch::AArch64,
        data_layout: "E-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32".into(),
        options: TargetOptions {
            c_types: CTypes::lp64(Signedness::Unsigned),
            features: "+v8a,+strict-align,+neon".into(),
            max_atomic_width: Some(128),
            stack_probes: StackProbeType::Inline,
            endian: Endian::Big,
            ..base::hermit::opts()
        },
    }
}
