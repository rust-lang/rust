use crate::spec::{
    Cc, FramePointer, LinkerFlavor, Lld, Os, PanicStrategy, RelocModel, StackProbeType,
    TargetOptions, cvs,
};

pub(crate) fn opts() -> TargetOptions {
    TargetOptions {
        os: Os::Cosmopolitan,
        stack_probes: StackProbeType::Inline,
        linker_flavor: LinkerFlavor::Gnu(Cc::Yes, Lld::No),
        disable_redzone: true,
        frame_pointer: FramePointer::NonLeaf,
        panic_strategy: PanicStrategy::Abort,
        crt_static_default: true,
        families: cvs!["unix"],
        relocation_model: RelocModel::Static,
        ..
    }
}
