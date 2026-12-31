use rustc_abi::{Align, Endian, Signedness};

use crate::spec::{
    Arch, CTypes, Cc, CfgAbi, LinkerFlavor, Lld, PanicStrategy, RelocModel, RustcAbi, SanitizerSet,
    StackProbeType, StdCrate, StdSupport, Target, TargetMetadata, TargetOptions,
};

pub(crate) fn target() -> Target {
    let opts = TargetOptions {
        cfg_abi: CfgAbi::SoftFloat,
        cpu: "z10".into(),
        endian: Endian::Big,
        c_types: CTypes::lp64(Signedness::Unsigned),
        features: "+soft-float,-vector".into(),
        linker_flavor: LinkerFlavor::Gnu(Cc::No, Lld::Yes),
        linker: Some("rust-lld".into()),
        max_atomic_width: Some(128),
        min_global_align: Some(Align::from_bits(16).unwrap()),
        panic_strategy: PanicStrategy::Abort,
        relocation_model: RelocModel::Static,
        rustc_abi: Some(RustcAbi::Softfloat),
        stack_probes: StackProbeType::Inline,
        supported_sanitizers: SanitizerSet::KERNELADDRESS,
        supports_fentry: true,
        ..
    };

    Target {
        llvm_target: "s390x-unknown-linux-gnu".into(),
        metadata: TargetMetadata {
            description: Some("S390x Linux".into()),
            host_tools: Some(false),
            std: Some(false),
            tier: Some(2),
            standard_library_support: StdSupport::from_crate(StdCrate::Alloc),
        },
        arch: Arch::S390x,
        data_layout: "E-S64-m:e-i1:8:16-i8:8:16-i64:64-f128:64-v128:64-a:8:16-n32:64".into(),
        options: opts,
        pointer_width: 64,
    }
}
