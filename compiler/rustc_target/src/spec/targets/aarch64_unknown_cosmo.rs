// Generic aarch64 target for Cosmopolitan, assuming some OS

use crate::spec::base::cosmo;
use crate::spec::{Arch, StdCrate, StdSupport, Target, TargetMetadata, TargetOptions};

pub(crate) fn target() -> Target {
    let opts = TargetOptions {
        max_atomic_width: Some(128),
        linker: Some("aarch64-unknown-cosmo-cc".into()),
        features: "+v8a,+outline-atomics,+reserve-x18,+reserve-x28".into(),
        ..cosmo::opts()
    };

    Target {
        llvm_target: "aarch64-unknown-none".into(),
        metadata: TargetMetadata {
            description: Some("aarch64 Cosmopolitan libc".into()),
            tier: Some(3),
            host_tools: Some(false),
            std: Some(false),
            standard_library_support: StdSupport::from_crate(StdCrate::Alloc),
        },
        pointer_width: 64,
        data_layout: "e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32".into(),
        arch: Arch::AArch64,
        options: opts,
    }
}
