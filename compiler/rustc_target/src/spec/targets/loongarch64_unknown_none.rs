use rustc_abi::Signedness;

use crate::spec::{
    Arch, CTypes, Cc, CodeModel, LinkerFlavor, Lld, LlvmAbi, PanicStrategy, RelocModel, StdCrate,
    StdSupport, Target, TargetMetadata, TargetOptions,
};

pub(crate) fn target() -> Target {
    Target {
        llvm_target: "loongarch64-unknown-none".into(),
        metadata: TargetMetadata {
            description: Some("Freestanding/bare-metal LoongArch64".into()),
            tier: Some(2),
            host_tools: Some(false),
            std: Some(false),
            standard_library_support: StdSupport::from_crate(StdCrate::Alloc),
        },
        pointer_width: 64,
        data_layout: "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128".into(),
        arch: Arch::LoongArch64,
        options: TargetOptions {
            cpu: "generic".into(),
            c_types: CTypes::lp64(Signedness::Signed),
            features: "+f,+d,-lsx".into(),
            linker_flavor: LinkerFlavor::Gnu(Cc::No, Lld::Yes),
            linker: Some("rust-lld".into()),
            llvm_abiname: LlvmAbi::Lp64d,
            max_atomic_width: Some(64),
            mcount: "_mcount".into(),
            relocation_model: RelocModel::Static,
            panic_strategy: PanicStrategy::Abort,
            code_model: Some(CodeModel::Medium),
            ..
        },
    }
}
