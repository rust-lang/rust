use rustc_abi::Signedness;

use crate::spec::{
    Arch, CTypes, CodeModel, LlvmAbi, StdCrate, StdSupport, Target, TargetMetadata, base,
};

pub(crate) fn target() -> Target {
    let mut base = base::redox::opts();
    base.code_model = Some(CodeModel::Medium);
    base.cpu = "generic-rv64".into();
    base.features = "+m,+a,+f,+d,+c,+relax".into();
    base.llvm_abiname = LlvmAbi::Lp64d;
    base.c_types = CTypes::lp64(Signedness::Unsigned);
    base.plt_by_default = false;
    base.max_atomic_width = Some(64);

    Target {
        llvm_target: "riscv64-unknown-redox".into(),
        metadata: TargetMetadata {
            description: Some("Redox OS".into()),
            tier: Some(3),
            host_tools: Some(false),
            std: Some(true),
            standard_library_support: StdSupport::from_crate(StdCrate::Std),
        },
        pointer_width: 64,
        data_layout: "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128".into(),
        arch: Arch::RiscV64,
        options: base,
    }
}
