// Targets the Cortex-M55/-M85 processors (Armv8.1-M Mainline architecture profile),
// without the Floating Point extension.

use crate::spec::{
    Arch, CfgAbi, FloatAbi, StdCrate, StdSupport, Target, TargetMetadata, TargetOptions, base,
};

pub(crate) fn target() -> Target {
    Target {
        llvm_target: "thumbv8.1m.main-none-eabi".into(),
        metadata: TargetMetadata {
            description: Some("Bare ARMv8.1-M Mainline with DSP and LOB".into()),
            tier: Some(3),
            host_tools: Some(false),
            std: Some(false),
            standard_library_support: StdSupport::from_crate(StdCrate::Alloc),
        },
        pointer_width: 32,
        data_layout: "e-m:e-p:32:32-Fi8-i64:64-v128:64:128-a:0:32-n32-S64".into(),
        arch: Arch::Arm,

        options: TargetOptions {
            cfg_abi: CfgAbi::Eabi,
            llvm_floatabi: Some(FloatAbi::Soft),
            // We assume you have the DSP and LOB extensions (which are technically optional).
            features: "+dsp,+lob".into(),
            max_atomic_width: Some(32),
            ..base::arm_none::opts()
        },
    }
}
