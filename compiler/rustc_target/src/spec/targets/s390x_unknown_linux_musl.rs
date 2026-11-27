use rustc_abi::{Align, Endian, Signedness};

use crate::spec::{
    Arch, CTypes, SanitizerSet, StackProbeType, StdCrate, StdSupport, Target, TargetMetadata, base,
};

pub(crate) fn target() -> Target {
    let mut base = base::linux_musl::opts();
    base.endian = Endian::Big;
    // z10 is the oldest CPU supported by LLVM
    base.cpu = "z10".into();
    base.c_types = CTypes::lp64(Signedness::Unsigned);
    base.max_atomic_width = Some(128);
    base.min_global_align = Some(Align::from_bits(16).unwrap());
    base.static_position_independent_executables = true;
    base.stack_probes = StackProbeType::Inline;
    base.supported_sanitizers =
        SanitizerSet::ADDRESS | SanitizerSet::LEAK | SanitizerSet::MEMORY | SanitizerSet::THREAD;
    base.supports_fentry = true;

    Target {
        llvm_target: "s390x-unknown-linux-musl".into(),
        metadata: TargetMetadata {
            description: Some("S390x Linux (kernel 3.2, musl 1.2.5)".into()),
            tier: Some(3),
            host_tools: Some(false),
            std: Some(true),
            standard_library_support: StdSupport::from_crate(StdCrate::Std),
        },
        pointer_width: 64,
        data_layout: "E-S64-m:e-i1:8:16-i8:8:16-i64:64-f128:64-v128:64-a:8:16-n32:64".into(),
        arch: Arch::S390x,
        options: base,
    }
}
