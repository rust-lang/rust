use rustc_abi::{Endian, Signedness};

use crate::spec::{
    Arch, CTypes, PanicStrategy, RelocModel, StdCrate, StdSupport, Target, TargetMetadata,
    TargetOptions,
};

pub(crate) fn target() -> Target {
    let options = TargetOptions {
        cpu: "M68010".into(),
        c_types: CTypes::ilp32(Signedness::Signed),
        max_atomic_width: None,
        endian: Endian::Big,
        // LLD currently does not have support for M68k
        linker: Some("m68k-linux-gnu-ld".into()),
        panic_strategy: PanicStrategy::Abort,
        code_model: None,
        has_rpath: false,
        // should be soft-float
        llvm_floatabi: None,
        relocation_model: RelocModel::Static,
        ..
    };

    Target {
        llvm_target: "m68k".into(),
        metadata: TargetMetadata {
            description: Some("Motorola 680x0".into()),
            tier: Some(3),
            host_tools: Some(false),
            std: Some(false),
            standard_library_support: StdSupport::from_crate(StdCrate::Alloc),
        },
        pointer_width: 32,
        data_layout: "E-m:e-p:32:16:32-i8:8:8-i16:16:16-i32:16:32-n8:16:32-a:0:16-S16".into(),
        arch: Arch::M68k,
        options,
    }
}
