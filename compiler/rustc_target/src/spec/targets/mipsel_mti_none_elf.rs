use rustc_abi::{Endian, Signedness};

use crate::spec::{
    Arch, CTypes, Cc, LinkerFlavor, Lld, LlvmAbi, PanicStrategy, RelocModel, StdSupport, Target,
    TargetMetadata, TargetOptions, cvs,
};

pub(crate) fn target() -> Target {
    Target {
        data_layout: "e-m:m-p:32:32-i8:8:32-i16:16:32-i64:64-n32-S64".into(),
        llvm_target: "mipsel".into(),
        metadata: TargetMetadata {
            description: Some("MIPS32r2 LE Baremetal Softfloat".into()),
            tier: Some(3),
            host_tools: Some(false),
            std: None,                                     // ?
            standard_library_support: StdSupport::empty(), // ?
        },
        pointer_width: 32,
        arch: Arch::Mips,

        options: TargetOptions {
            vendor: "mti".into(),
            c_types: CTypes::ilp32(Signedness::Signed),
            linker_flavor: LinkerFlavor::Gnu(Cc::No, Lld::Yes),
            linker: Some("rust-lld".into()),
            endian: Endian::Little,
            cpu: "mips32r2".into(),

            llvm_abiname: LlvmAbi::O32,
            llvm_args: cvs!["-mno-check-zero-division"],
            max_atomic_width: Some(32),

            features: "+mips32r2,+soft-float,+noabicalls".into(),
            executables: true,
            panic_strategy: PanicStrategy::Abort,
            relocation_model: RelocModel::Static,
            emit_debug_gdb_scripts: false,
            eh_frame_header: false,
            singlethread: true,
            ..
        },
    }
}
