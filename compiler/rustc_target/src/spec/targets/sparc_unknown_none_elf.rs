use rustc_abi::{Endian, Signedness};

use crate::spec::{
    Arch, CTypes, Cc, LinkerFlavor, Lld, PanicStrategy, RelocModel, StdCrate, StdSupport, Target,
    TargetMetadata, TargetOptions,
};

pub(crate) fn target() -> Target {
    let options = TargetOptions {
        c_types: CTypes::ilp32(Signedness::Signed),
        linker_flavor: LinkerFlavor::Gnu(Cc::Yes, Lld::No),
        linker: Some("sparc-elf-gcc".into()),
        endian: Endian::Big,
        cpu: "v7".into(),
        max_atomic_width: Some(32),
        atomic_cas: true,
        panic_strategy: PanicStrategy::Abort,
        relocation_model: RelocModel::Static,
        no_default_libraries: false,
        emit_debug_gdb_scripts: false,
        eh_frame_header: false,
        ..
    };
    Target {
        data_layout: "E-m:e-p:32:32-i64:64-i128:128-f128:64-n32-S64".into(),
        llvm_target: "sparc-unknown-none-elf".into(),
        metadata: TargetMetadata {
            description: Some("Bare 32-bit SPARC V7+".into()),
            tier: Some(3),
            host_tools: Some(false),
            std: Some(false),
            standard_library_support: StdSupport::from_crate(StdCrate::Alloc),
        },
        pointer_width: 32,
        arch: Arch::Sparc,
        options,
    }
}
