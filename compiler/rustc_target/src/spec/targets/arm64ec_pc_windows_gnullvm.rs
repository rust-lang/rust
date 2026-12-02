use crate::spec::{Arch, FramePointer, StdCrate, StdSupport, Target, TargetMetadata, base};

pub(crate) fn target() -> Target {
    let mut base = base::windows_gnullvm::opts();
    base.max_atomic_width = Some(128);
    base.features = "+v8a,+neon".into();
    base.frame_pointer = FramePointer::NonLeaf;
    base.linker = Some("arm64ec-w64-mingw32-clang".into());

    Target {
        llvm_target: "arm64ec-pc-windows-gnu".into(),
        metadata: TargetMetadata {
            description: Some("ARM64EC MinGW (Windows 11+)".into()),
            tier: Some(3),
            host_tools: Some(false),
            std: Some(true),
            standard_library_support: StdSupport::from_crate(StdCrate::Std),
        },
        pointer_width: 64,
        data_layout:
            "e-m:w-p270:32:32-p271:32:32-p272:64:64-p:64:64-i32:32-i64:64-i128:128-n32:64-S128-Fn32"
                .into(),
        arch: Arch::Arm64EC,
        options: base,
    }
}
