use rustc_abi::Signedness;

use crate::spec::{
    Arch, CTypes, LinkSelfContainedDefault, LinkerFlavor, MergeFunctions, Os, PanicStrategy,
    StdCrate, StdSupport, Target, TargetMetadata, TargetOptions, cvs,
};

pub(crate) fn target() -> Target {
    Target {
        arch: Arch::Nvptx64,
        data_layout: "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64".into(),
        llvm_target: "nvptx64-nvidia-cuda".into(),
        metadata: TargetMetadata {
            description: Some("--emit=asm generates PTX code that runs on NVIDIA GPUs".into()),
            tier: Some(2),
            host_tools: Some(false),
            std: Some(false),
            standard_library_support: StdSupport::from_crate(StdCrate::Core),
        },
        pointer_width: 64,

        options: TargetOptions {
            os: Os::Cuda,
            vendor: "nvidia".into(),
            c_types: CTypes::lp64(Signedness::Signed),
            linker_flavor: LinkerFlavor::Llbc,

            cpu: "sm_70".into(),

            // No longer supported architectures
            unsupported_cpus: cvs!(
                "sm_20", "sm_21", "sm_30", "sm_32", "sm_35", "sm_37", "sm_50", "sm_52", "sm_53",
                "sm_60", "sm_61", "sm_62"
            ),

            // crates with different `target-cpu`s are not link-compatible for NVPTX
            requires_consistent_cpu: true,

            // FIXME: create tests for the atomics.
            max_atomic_width: Some(64),

            // Unwinding on CUDA is neither feasible nor useful.
            panic_strategy: PanicStrategy::Abort,

            // Needed to use `dylib` and `bin` crate types and the linker.
            dynamic_linking: true,

            // Avoid using dylib because it contain metadata not supported
            // by LLVM NVPTX backend.
            only_cdylib: true,

            // Let the `ptx-linker` to handle LLVM lowering into MC / assembly.
            obj_is_bitcode: true,

            // Clearly a GPU
            is_like_gpu: true,

            // Convenient and predicable naming scheme.
            dll_prefix: "".into(),
            dll_suffix: ".ptx".into(),
            exe_suffix: ".ptx".into(),

            // Disable MergeFunctions LLVM optimisation pass because it can
            // produce kernel functions that call other kernel functions.
            // This behavior is not supported by PTX ISA.
            merge_functions: MergeFunctions::Disabled,

            // The LLVM backend does not support stack canaries for this target
            supports_stack_protector: false,

            // Support using `self-contained` linkers like the llvm-bitcode-linker
            link_self_contained: LinkSelfContainedDefault::True,

            // Static initializers must not have cycles on this target
            static_initializer_must_be_acyclic: true,

            ..
        },
    }
}
