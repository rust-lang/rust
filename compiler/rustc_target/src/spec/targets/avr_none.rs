use rustc_abi::{Float, Integer, Signedness};

use crate::spec::{
    Arch, Cc, LinkerFlavor, Lld, RelocModel, StdCrate, StdSupport, Target, TargetOptions,
};

pub(crate) fn target() -> Target {
    Target {
        arch: Arch::Avr,
        metadata: crate::spec::TargetMetadata {
            description: None,
            tier: Some(3),
            host_tools: Some(false),
            std: Some(false),
            standard_library_support: StdSupport::from_crate(StdCrate::Core),
        },
        data_layout: "e-P1-p:16:8-i8:8-i16:8-i32:8-i64:8-f32:8-f64:8-n8:16-a:8".into(),
        llvm_target: "avr-unknown-unknown".into(),
        pointer_width: 16,
        options: TargetOptions {
            c_int: Integer::I16,
            c_types: crate::spec::CTypes {
                c_char: Signedness::Signed,
                c_short: Integer::I16,
                c_int: Integer::I16,
                c_long: Integer::I32,
                c_longlong: Integer::I32,
                c_float: Float::F32,
                c_double: Float::F64,
            },
            cpu: "avr2".into(),
            exe_suffix: ".elf".into(),
            linker: Some("avr-gcc".into()),
            eh_frame_header: false,
            pre_link_args: TargetOptions::link_args(LinkerFlavor::Gnu(Cc::Yes, Lld::No), &[]),
            late_link_args: TargetOptions::link_args(
                LinkerFlavor::Gnu(Cc::Yes, Lld::No),
                &["-lgcc"],
            ),
            max_atomic_width: Some(16),
            atomic_cas: false,
            relocation_model: RelocModel::Static,
            need_explicit_cpu: true,
            // crates with different `target-cpu`s are not link-compatible for AVR
            requires_consistent_cpu: true,
            ..
        },
    }
}
