//! A target tuple for OpenWrt MIPS64 targets.

use rustc_abi::{Endian, Signedness};

use crate::spec::{
    Arch, CTypes, CfgAbi, LlvmAbi, StdCrate, StdSupport, Target, TargetMetadata, TargetOptions,
    base, cvs,
};

pub(crate) fn target() -> Target {
    let mut base = base::linux_musl::opts();
    base.cpu = "mips64r2".into();
    base.features = "+mips64r2,+soft-float".into();
    base.max_atomic_width = Some(64);

    Target {
        // LLVM doesn't recognize "muslabi64" yet.
        llvm_target: "mips64-unknown-linux-musl".into(),
        metadata: TargetMetadata {
            description: Some("MIPS64 for OpenWrt Linux musl 1.2.5".into()),
            tier: Some(3),
            host_tools: Some(false),
            std: Some(true),
            standard_library_support: StdSupport::from_crate(StdCrate::Std),
        },
        pointer_width: 64,
        data_layout: "E-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128".into(),
        arch: Arch::Mips64,
        options: TargetOptions {
            vendor: "openwrt".into(),
            cfg_abi: CfgAbi::Abi64,
            endian: Endian::Big,
            c_types: CTypes::lp64(Signedness::Signed),
            mcount: "_mcount".into(),
            llvm_abiname: LlvmAbi::N64,
            llvm_args: cvs!["-mno-check-zero-division"],
            ..base
        },
    }
}
