use std::collections::BTreeMap;

use rustc_abi::Endian;

use crate::spec::{Cc, LinkArgs, LinkerFlavor, Lld, MergeFunctions, PanicStrategy, TargetOptions};

fn lld_args(args: &[&'static str]) -> LinkArgs {
    let args = args.iter().map(|&arg| arg.into()).collect();
    LinkArgs::from([(LinkerFlavor::Gnu(Cc::No, Lld::Yes), args)])
}

pub(crate) fn opts(endian: Endian) -> TargetOptions {
    TargetOptions {
        allow_asm: true,
        endian,
        // `bpf-linker` is the default. `-C linker-flavor=ld.lld` (or the
        // unstable `gnu-lld`) selects `ld.lld` instead; the link args below
        // only apply then. BPF support in `ld.lld` requires LLVM 24 or later.
        //
        // That path also forces fat LTO (see `Session::lto`). With `-r`,
        // `ld.lld` keeps every global symbol, so it cannot internalize or drop
        // unused code. Merging all crates into one module in rustc lets LLVM
        // do both, so the object and its `.BTF`/`.BTF.ext` only hold what the
        // program uses.
        linker_flavor: LinkerFlavor::Bpf,
        // libbpf loads relocatable objects. With `-r` there is no entry point,
        // so `--gc-sections` would discard every program section.
        pre_link_args: lld_args(&["-r"]),
        post_link_args: lld_args(&["--no-gc-sections"]),
        atomic_cas: false,
        dynamic_linking: true,
        no_builtins: true,
        panic_strategy: PanicStrategy::Abort,
        // `-pie` cannot be combined with `-r` on the `ld.lld` path.
        position_independent_executables: false,
        // Disable MergeFunctions since:
        // - older kernels don't support bpf-to-bpf calls
        // - on newer kernels, userspace still needs to relocate before calling
        //   BPF_PROG_LOAD and not all BPF libraries do that yet
        merge_functions: MergeFunctions::Disabled,
        obj_is_bitcode: true,
        // Atomic loads and stores up to 64 bits are supported from CPU v4.
        min_atomic_width: Some(8),
        max_atomic_width: Some(64),
        per_cpu_atomic_widths: BTreeMap::from([
            // CPU versions from v1 to v3 support only read-modify-write atomic
            // operations (atomicrmw, cmpxchg), they do not support atomic
            // loads and stores. Proof:
            // - src/llvm-project/llvm/test/CodeGen/BPF/atomic-load-store.ll
            //   works only on v4.
            // - All other atomic*.ll tests enabled on lower CPU versions don't
            //   perform loads and stores.
            // `Atomic*` types from `core::sync::atomic` require availability
            // of both kinds of operations, so they need to be disabled for
            // CPU versions lower than v4. BPF developers wanting to use r-m-w
            // operations on older kernels/CPUs can call intrinsics directly
            // instead of using `core::sync::atomic`.
            ("v1".into(), (8, 0)),
            ("v2".into(), (8, 0)),
            ("v3".into(), (8, 0)),
            ("generic".into(), (8, 0)), // generic == v3
        ]),
        ..
    }
}
