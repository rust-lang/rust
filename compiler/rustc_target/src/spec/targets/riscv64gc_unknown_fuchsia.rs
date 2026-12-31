use rustc_abi::Signedness;

use crate::spec::{
    Arch, CTypes, CodeModel, LlvmAbi, SanitizerSet, StackProbeType, StdCrate, StdSupport, Target,
    TargetMetadata, base,
};

pub(crate) fn target() -> Target {
    let mut base = base::fuchsia::opts();
    base.code_model = Some(CodeModel::Medium);
    base.cpu = "generic-rv64".into();
    base.features = "+m,+a,+f,+d,+c,+v,+zicsr,+zifencei,+relax".into();
    base.llvm_abiname = LlvmAbi::Lp64d;
    base.c_types = CTypes::lp64(Signedness::Unsigned);
    base.max_atomic_width = Some(64);
    base.stack_probes = StackProbeType::Inline;
    base.supported_sanitizers = SanitizerSet::ADDRESS
        | SanitizerSet::CFI
        | SanitizerSet::LEAK
        | SanitizerSet::SHADOWCALLSTACK;
    base.default_sanitizers = SanitizerSet::SHADOWCALLSTACK;
    base.supports_xray = true;

    Target {
        llvm_target: "riscv64-unknown-fuchsia".into(),
        metadata: TargetMetadata {
            description: Some("RISC-V Fuchsia".into()),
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
