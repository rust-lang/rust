// Generic x86-64 target for Cosmopolitan, assuming some OS

use crate::spec::base::cosmo;
use crate::spec::{Arch, StdCrate, StdSupport, Target, TargetMetadata, TargetOptions};

pub(crate) fn target() -> Target {
    let opts = TargetOptions {
        // `.com` or `.exe` suffix required for linker to produce APEs
        exe_suffix: ".exe".into(),
        max_atomic_width: Some(64),
        linker: Some("x86_64-unknown-cosmo-cc".into()),
        cpu: "x86-64".into(),
        ..cosmo::opts()
    };

    Target {
        llvm_target: "x86_64-unknown-none-elf".into(),
        metadata: TargetMetadata {
            description: Some("x86_64 Cosmopolitan libc".into()),
            tier: Some(3),
            host_tools: Some(false),
            std: Some(false),
            standard_library_support: StdSupport::from_crate(StdCrate::Alloc),
        },
        pointer_width: 64,
        data_layout:
            "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128".into(),
        arch: Arch::X86_64,
        options: opts,
    }
}
