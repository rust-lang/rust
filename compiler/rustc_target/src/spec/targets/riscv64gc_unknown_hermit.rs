use rustc_abi::Signedness;

use crate::spec::{
    Arch, CTypes, CodeModel, LlvmAbi, RelocModel, StdCrate, StdSupport, Target, TargetMetadata,
    TargetOptions, TlsModel, base,
};

pub(crate) fn target() -> Target {
    Target {
        llvm_target: "riscv64-unknown-hermit".into(),
        metadata: TargetMetadata {
            description: Some("RISC-V Hermit".into()),
            tier: Some(3),
            host_tools: Some(false),
            std: Some(true),
            standard_library_support: StdSupport::from_crate(StdCrate::Std),
        },
        pointer_width: 64,
        arch: Arch::RiscV64,
        data_layout: "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128".into(),
        options: TargetOptions {
            cpu: "generic-rv64".into(),
            c_types: CTypes::lp64(Signedness::Unsigned),
            features: "+m,+a,+f,+d,+c,+zicsr,+zifencei,+relax".into(),
            relocation_model: RelocModel::Pic,
            code_model: Some(CodeModel::Medium),
            tls_model: TlsModel::LocalExec,
            max_atomic_width: Some(64),
            llvm_abiname: LlvmAbi::Lp64d,
            ..base::hermit::opts()
        },
    }
}
