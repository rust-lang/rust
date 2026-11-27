use rustc_abi::Signedness;

use crate::spec::{
    Arch, CTypes, Cc, CfgAbi, LinkerFlavor, Lld, LlvmAbi, PanicStrategy, RelocModel, StdCrate,
    StdSupport, Target, TargetMetadata, TargetOptions,
};

pub(crate) fn target() -> Target {
    Target {
        llvm_target: "loongarch32-unknown-none".into(),
        metadata: TargetMetadata {
            description: Some("Freestanding/bare-metal LoongArch32 softfloat".into()),
            tier: Some(2),
            host_tools: Some(false),
            std: Some(false),
            standard_library_support: StdSupport::from_crate(StdCrate::Alloc),
        },
        pointer_width: 32,
        data_layout: "e-m:e-p:32:32-i64:64-n32-S128".into(),
        arch: Arch::LoongArch32,
        options: TargetOptions {
            cpu: "generic".into(),
            c_types: CTypes::ilp32(Signedness::Signed),
            features: "-f,-d".into(),
            cfg_abi: CfgAbi::SoftFloat,
            linker_flavor: LinkerFlavor::Gnu(Cc::No, Lld::Yes),
            linker: Some("rust-lld".into()),
            llvm_abiname: LlvmAbi::Ilp32s,
            max_atomic_width: Some(32),
            mcount: "_mcount".into(),
            relocation_model: RelocModel::Static,
            panic_strategy: PanicStrategy::Abort,
            ..
        },
    }
}
