//QTEE target for aarch64

use rustc_abi::CCharTy;

use crate::spec::{CTypes, StaticCow, StdSupport, Target, TargetOptions, base, targets};

const LINKER_SCRIPT: &str = include_str!("./aarch64_unknown_qtee_linker_script.ld");

pub(crate) fn target() -> Target {
    Target {
        metadata: crate::spec::TargetMetadata {
            description: Some(StaticCow::Borrowed(
                "Trusted Applications running on QTEE for ARM64",
            )),
            tier: Some(3),
            host_tools: Some(false),
            std: None,
            standard_library_support: StdSupport::empty(),
        },
        options: TargetOptions {
            c_types: CTypes::lp64(CCharTy::U8),
            link_script: Some(LINKER_SCRIPT.into()),
            ..base::qtee::opts()
        },
        ..targets::aarch64_unknown_none::target()
    }
}
