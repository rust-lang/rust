use rustc_abi::Signedness;

use crate::spec::{
    Arch, CTypes, Cc, CodeModel, LinkerFlavor, Lld, LlvmAbi, Os, PanicStrategy, RelocModel,
    SanitizerSet, StdCrate, StdSupport, Target, TargetMetadata, TargetOptions, cvs,
};

pub(crate) fn target() -> Target {
    Target {
        data_layout: "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128".into(),
        metadata: TargetMetadata {
            description: None,
            tier: Some(3),
            host_tools: None,
            std: Some(true),
            standard_library_support: StdSupport::from_crate(StdCrate::Std),
        },
        llvm_target: "riscv64".into(),
        pointer_width: 64,
        arch: Arch::RiscV64,

        options: TargetOptions {
            c_types: CTypes::lp64(Signedness::Unsigned),
            families: cvs!["unix"],
            os: Os::NuttX,
            linker_flavor: LinkerFlavor::Gnu(Cc::No, Lld::Yes),
            linker: Some("rust-lld".into()),
            llvm_abiname: LlvmAbi::Lp64d,
            cpu: "generic-rv64".into(),
            max_atomic_width: Some(64),
            features: "+m,+a,+f,+d,+c,+zicsr,+zifencei,+relax".into(),
            panic_strategy: PanicStrategy::Abort,
            relocation_model: RelocModel::Static,
            code_model: Some(CodeModel::Medium),
            emit_debug_gdb_scripts: false,
            eh_frame_header: false,
            supported_sanitizers: SanitizerSet::KERNELADDRESS,
            ..
        },
    }
}
