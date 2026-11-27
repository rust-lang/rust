use rustc_abi::{Endian, Signedness};

use crate::spec::{
    Arch, CTypes, LlvmAbi, StdCrate, StdSupport, Target, TargetMetadata, TargetOptions, base, cvs,
};

pub(crate) fn target() -> Target {
    let mut base = base::netbsd::opts();
    base.max_atomic_width = Some(32);
    base.cpu = "mips32".into();

    Target {
        llvm_target: "mipsel-unknown-netbsd".into(),
        metadata: TargetMetadata {
            description: Some("32-bit MIPS (LE), requires mips32 cpu support".into()),
            tier: Some(3),
            host_tools: Some(true),
            std: Some(true),
            standard_library_support: StdSupport::from_crate(StdCrate::Std),
        },
        pointer_width: 32,
        data_layout: "e-m:m-p:32:32-i8:8:32-i16:16:32-i64:64-n32-S64".into(),
        arch: Arch::Mips,
        options: TargetOptions {
            c_types: CTypes::ilp32(Signedness::Signed),
            features: "+soft-float".into(),
            llvm_abiname: LlvmAbi::O32,
            llvm_args: cvs!["-mno-check-zero-division"],
            mcount: "__mcount".into(),
            endian: Endian::Little,
            ..base
        },
    }
}
