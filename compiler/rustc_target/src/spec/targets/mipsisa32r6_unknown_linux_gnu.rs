use rustc_abi::{Endian, Signedness};

use crate::spec::{
    Arch, CTypes, LlvmAbi, StdCrate, StdSupport, Target, TargetMetadata, TargetOptions, base, cvs,
};

pub(crate) fn target() -> Target {
    Target {
        llvm_target: "mipsisa32r6-unknown-linux-gnu".into(),
        metadata: TargetMetadata {
            description: Some("32-bit MIPS Release 6 Big Endian".into()),
            tier: Some(3),
            host_tools: Some(false),
            std: Some(true),
            standard_library_support: StdSupport::from_crate(StdCrate::Std),
        },
        pointer_width: 32,
        data_layout: "E-m:m-p:32:32-i8:8:32-i16:16:32-i64:64-n32-S64".into(),
        arch: Arch::Mips32r6,
        options: TargetOptions {
            endian: Endian::Big,
            cpu: "mips32r6".into(),
            c_types: CTypes::ilp32(Signedness::Signed),
            features: "+mips32r6".into(),
            llvm_abiname: LlvmAbi::O32,
            llvm_args: cvs!["-mno-check-zero-division"],
            max_atomic_width: Some(32),
            mcount: "_mcount".into(),

            ..base::linux_gnu::opts()
        },
    }
}
