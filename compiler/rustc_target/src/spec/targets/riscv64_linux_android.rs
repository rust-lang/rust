use std::borrow::Cow;

use rustc_abi::Signedness;

use crate::spec::{
    Arch, CTypes, CodeModel, LlvmAbi, SanitizerSet, SplitDebuginfo, StdCrate, StdSupport, Target,
    TargetMetadata, TargetOptions, base,
};

pub(crate) fn target() -> Target {
    Target {
        llvm_target: "riscv64-linux-android".into(),
        metadata: TargetMetadata {
            description: Some("RISC-V 64-bit Android".into()),
            tier: Some(3),
            host_tools: Some(false),
            std: Some(true),
            standard_library_support: StdSupport::from_crate(StdCrate::Std),
        },
        pointer_width: 64,
        data_layout: "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128".into(),
        arch: Arch::RiscV64,
        options: TargetOptions {
            c_types: CTypes::lp64(Signedness::Unsigned),
            code_model: Some(CodeModel::Medium),
            cpu: "generic-rv64".into(),
            features: "+m,+a,+f,+d,+c,+b,+v,+zicsr,+zifencei,+relax".into(),
            llvm_abiname: LlvmAbi::Lp64d,
            supported_sanitizers: SanitizerSet::ADDRESS,
            max_atomic_width: Some(64),
            supported_split_debuginfo: Cow::Borrowed(&[SplitDebuginfo::Off]),
            ..base::android::opts()
        },
    }
}
