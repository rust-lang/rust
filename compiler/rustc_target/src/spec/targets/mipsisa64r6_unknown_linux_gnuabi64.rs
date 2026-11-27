use rustc_abi::{Endian, Signedness};

use crate::spec::{
    Arch, CTypes, CfgAbi, LlvmAbi, StdCrate, StdSupport, Target, TargetMetadata, TargetOptions,
    base, cvs,
};

pub(crate) fn target() -> Target {
    Target {
        llvm_target: "mipsisa64r6-unknown-linux-gnuabi64".into(),
        metadata: TargetMetadata {
            description: Some("64-bit MIPS Release 6 Big Endian".into()),
            tier: Some(3),
            host_tools: Some(false),
            std: Some(true),
            standard_library_support: StdSupport::from_crate(StdCrate::Std),
        },
        pointer_width: 64,
        data_layout: "E-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128".into(),
        arch: Arch::Mips64r6,
        options: TargetOptions {
            cfg_abi: CfgAbi::Abi64,
            endian: Endian::Big,
            // NOTE(mips64r6) matches C toolchain
            cpu: "mips64r6".into(),
            c_types: CTypes::lp64(Signedness::Signed),
            features: "+mips64r6".into(),
            max_atomic_width: Some(64),
            mcount: "_mcount".into(),
            llvm_abiname: LlvmAbi::N64,
            llvm_args: cvs!["-mno-check-zero-division"],

            ..base::linux_gnu::opts()
        },
    }
}
