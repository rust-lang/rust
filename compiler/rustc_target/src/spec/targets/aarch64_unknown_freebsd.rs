use rustc_abi::Signedness;

use crate::spec::{
    Arch, CTypes, SanitizerSet, StackProbeType, StdCrate, StdSupport, Target, TargetMetadata,
    TargetOptions, base,
};

pub(crate) fn target() -> Target {
    Target {
        llvm_target: "aarch64-unknown-freebsd".into(),
        metadata: TargetMetadata {
            description: Some("ARM64 FreeBSD".into()),
            tier: Some(2),
            host_tools: Some(true),
            std: Some(true),
            standard_library_support: StdSupport::from_crate(StdCrate::Std),
        },
        pointer_width: 64,
        data_layout: "e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32".into(),
        arch: Arch::AArch64,
        options: TargetOptions {
            c_types: CTypes::lp64(Signedness::Unsigned),
            features: "+v8a,+outline-atomics".into(),
            max_atomic_width: Some(128),
            stack_probes: StackProbeType::Inline,
            supported_sanitizers: SanitizerSet::ADDRESS
                | SanitizerSet::CFI
                | SanitizerSet::MEMORY
                | SanitizerSet::THREAD,
            ..base::freebsd::opts()
        },
    }
}
