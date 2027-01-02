use std::borrow::Cow;
use std::collections::VecDeque;
use std::ffi::{CStr, CString};
use std::fmt::Write;
use std::path::Path;
use std::sync::Once;
use std::{ptr, slice, str};

use libc::c_int;
use rustc_abi::Endian;
use rustc_codegen_ssa::back::versioned_llvm_target;
use rustc_codegen_ssa::base::wants_wasm_eh;
use rustc_codegen_ssa::target_features::rust_target_features;
use rustc_codegen_ssa::{TargetConfig, target_features};
use rustc_data_structures::fx::FxHashSet;
use rustc_data_structures::small_c_str::SmallCStr;
use rustc_fs_util::path_to_c_string;
use rustc_session::config::{NATIVE_CPU, PrintKind, PrintRequest};
use rustc_session::{EarlySession, Session};
use rustc_span::{bug, sym};
use rustc_target::spec::{
    Arch, CfgAbi, Env, MergeFunctions, Os, PanicStrategy, SmallDataThresholdSupport, Target,
};
use smallvec::{SmallVec, smallvec};

use crate::back::owned_mc_subtarget_info::OwnedMCSubtargetInfo;
use crate::back::write::{create_informational_target_machine, llvm_err};
use crate::{diagnostics, llvm};

static INIT: Once = Once::new();

pub(crate) fn init(sess: &EarlySession) {
    unsafe {
        // Before we touch LLVM, make sure that multithreading is enabled.
        if !llvm::LLVMIsMultithreaded().is_true() {
            bug!("LLVM compiled without support for threads");
        }
        INIT.call_once(|| {
            configure_llvm(sess);
        });
    }
}

fn require_inited() {
    if !INIT.is_completed() {
        bug!("LLVM is not initialized");
    }
}

unsafe fn configure_llvm(sess: &EarlySession) {
    let n_args = sess.opts.cg.llvm_args.len() + sess.target.llvm_args.len();
    let mut llvm_c_strs = Vec::with_capacity(n_args + 1);
    let mut llvm_args = Vec::with_capacity(n_args + 1);

    let (llvm_major, llvm_minor, llvm_patch) = get_version();
    // Check to ensure we're running against the correct LLVM version.
    unsafe {
        let expected_version = llvm::LLVMRustVersionMajor();
        if llvm_major != expected_version {
            sess.dcx().emit_fatal(diagnostics::LlvmVersionMismatch {
                expected_version,
                llvm_major,
                llvm_minor,
                llvm_patch,
                dll_loc: &match rustc_session::filesearch::dll_path(llvm::LLVMGetVersion as *mut _)
                {
                    Ok(path) => format!(" at {}", path.display()),
                    Err(_) => String::new(),
                },
            })
        }
    }

    unsafe {
        llvm::LLVMRustInstallErrorHandlers();
    }
    // On Windows, an LLVM assertion will open an Abort/Retry/Ignore dialog
    // box for the purpose of launching a debugger. However, on CI this will
    // cause it to hang until it times out, which can take several hours.
    if std::env::var_os("CI").is_some() {
        unsafe {
            llvm::LLVMRustDisableSystemDialogsOnCrash();
        }
    }

    fn llvm_arg_to_arg_name(full_arg: &str) -> &str {
        full_arg.trim().split(|c: char| c == '=' || c.is_whitespace()).next().unwrap_or("")
    }

    let cg_opts = sess.opts.cg.llvm_args.iter().map(AsRef::as_ref);
    let tg_opts = sess.target.llvm_args.iter().map(AsRef::as_ref);
    // Target-spec args are passed to LLVM before user `-Cllvm-args`. LLVM's
    // `cl::opt` parser is last-wins, so this lets `-Cllvm-args=...` override
    // a value already set in the target spec (e.g. `-wasm-use-legacy-eh`).
    let sess_args = tg_opts.chain(cg_opts);

    let user_specified_args: FxHashSet<_> =
        sess_args.clone().map(llvm_arg_to_arg_name).filter(|s| !s.is_empty()).collect();

    {
        // This adds the given argument to LLVM. Unless `force` is true
        // user specified arguments are *not* overridden.
        let mut add = |arg: &str, force: bool| {
            if force || !user_specified_args.contains(llvm_arg_to_arg_name(arg)) {
                let s = CString::new(arg).unwrap();
                llvm_args.push(s.as_ptr());
                llvm_c_strs.push(s);
            }
        };
        // Set the llvm "program name" to make usage and invalid argument messages more clear.
        add("rustc -Cllvm-args=\"...\" with", true);
        if sess.opts.unstable_opts.time_llvm_passes {
            add("-time-passes", false);
        }
        if sess.opts.unstable_opts.print_llvm_passes {
            add("-debug-pass=Structure", false);
        }
        if sess.target.generate_arange_section
            && !sess.opts.unstable_opts.no_generate_arange_section
        {
            add("-generate-arange-section", false);
        }

        match sess.merge_functions() {
            MergeFunctions::Disabled | MergeFunctions::Trampolines => {}
            MergeFunctions::Aliases => {
                add("-mergefunc-use-aliases", false);
            }
        }

        if llvm_major < 24 && wants_wasm_eh(&sess.target) {
            add("-wasm-enable-eh", false);
        }
        if llvm_major >= 23 && sess.target.arch == Arch::Bpf {
            add("-bpf-allows-libcalls", false);
        }

        // HACK(eddyb) LLVM inserts `llvm.assume` calls to preserve align attributes
        // during inlining. Unfortunately these may block other optimizations.
        add("-preserve-alignment-assumptions-during-inlining=false", false);

        // Use non-zero `import-instr-limit` multiplier for cold callsites.
        add("-import-cold-multiplier=0.1", false);

        // LLVM has an "auto-upgrade" mechanism: newer LLVM versions can handle bitcode (needed for
        // LTO) produced by older LLVM versions. If debuginfo is present in the bitcode, the
        // debuginfo part of this mechanism (`UpgradeDebugInfo`) will run `verifyModule`, an
        // expensive check which (oddly enough) verifies all parts of the bitcode. On verification
        // failure, LLVM will warn in some cases and abort in others.
        //
        // The following flag tells LLVM to skip the debuginfo-triggered bitcode verification step.
        // This is ok for Rust because rlibs involved in Rust compilation will always be produced
        // by the same LLVM version. (Except possibly in very strange scenarios, such as mixing
        // rlibs from different builds of the same rustc version linked against different LLVMs,
        // and that would only cause problems if those different LLVMs used different debuginfo
        // formats.)
        //
        // This is a small compile-time win for (non-default) release + debuginfo configurations.
        // The protection against malformed bitcode is also eliminated in that configuration, but
        // since the bitcode verifier doesn't run in other, more common configurations, this hardly
        // matters.
        //
        // Note that Rust was a motivating example in the design of this flag. See
        // https://reviews.llvm.org/D143229.
        if get_version() >= (24, 0, 0) {
            add("-auto-upgrade-debug-info=false", false);
        } else {
            add("-disable-auto-upgrade-debug-info", false);
        }

        if sess.print_llvm_stats() || sess.print_llvm_stats_json().is_some() {
            add("-stats", false);
        }

        for arg in sess_args {
            add(arg, true);
        }

        // Set up the small-data optimization limit for architectures that use
        // an LLVM argument to control this.
        if let Some(threshold) = sess.opts.unstable_opts.small_data_threshold
            && let SmallDataThresholdSupport::LlvmArg(arg) =
                sess.target.small_data_threshold_support()
        {
            add(&format!("--{arg}={threshold}"), false);
        }
    }

    if sess.opts.unstable_opts.llvm_time_trace {
        unsafe { llvm::LLVMRustTimeTraceProfilerInitialize() };
    }

    rustc_llvm::initialize_available_targets();

    unsafe { llvm::LLVMRustSetLLVMOptions(llvm_args.len() as c_int, llvm_args.as_ptr()) };
}

pub(crate) fn time_trace_profiler_finish(file_name: &Path) {
    unsafe {
        let file_name = path_to_c_string(file_name);
        llvm::LLVMRustTimeTraceProfilerFinish(file_name.as_ptr());
    }
}

enum TargetFeatureFoldStrength<'a> {
    // The feature is only tied when enabling the feature, disabling
    // this feature shouldn't disable the tied feature.
    EnableOnly(&'a str),
    // The feature is tied for both enabling and disabling this feature.
    Both(&'a str),
}

impl<'a> TargetFeatureFoldStrength<'a> {
    fn as_str(&self) -> &'a str {
        match self {
            TargetFeatureFoldStrength::EnableOnly(feat) => feat,
            TargetFeatureFoldStrength::Both(feat) => feat,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub(crate) enum LlvmFeatureName<'a> {
    Regular(&'a str),
    Inverted(&'a str),
}

impl<'a> LlvmFeatureName<'a> {
    pub(crate) fn name(self) -> &'a str {
        match self {
            Self::Regular(name) => name,
            Self::Inverted(name) => name,
        }
    }

    pub(crate) fn enabled(self) -> String {
        format!("{}{}", self.enable_symbol(), self.name())
    }

    pub(crate) fn disabled(self) -> String {
        format!("{}{}", self.disable_symbol(), self.name())
    }

    pub(crate) fn enable_symbol(self) -> &'static str {
        match self {
            Self::Regular(_) => "+",
            Self::Inverted(_) => "-",
        }
    }

    pub(crate) fn disable_symbol(self) -> &'static str {
        match self {
            Self::Regular(_) => "-",
            Self::Inverted(_) => "+",
        }
    }
}

pub(crate) struct LLVMFeature<'a> {
    llvm_feature_name: LlvmFeatureName<'a>,
    dependencies: SmallVec<[TargetFeatureFoldStrength<'a>; 1]>,
}

impl<'a> LLVMFeature<'a> {
    fn new(llvm_feature_name: &'a str) -> Self {
        Self {
            llvm_feature_name: LlvmFeatureName::Regular(llvm_feature_name),
            dependencies: SmallVec::new(),
        }
    }

    fn with_dependencies(
        llvm_feature_name: &'a str,
        dependencies: SmallVec<[TargetFeatureFoldStrength<'a>; 1]>,
    ) -> Self {
        Self { llvm_feature_name: LlvmFeatureName::Regular(llvm_feature_name), dependencies }
    }

    fn inverted(llvm_feature_name: &'a str) -> Self {
        Self {
            llvm_feature_name: LlvmFeatureName::Inverted(llvm_feature_name),
            dependencies: SmallVec::new(),
        }
    }
}

impl<'a> IntoIterator for LLVMFeature<'a> {
    type Item = LlvmFeatureName<'a>;
    type IntoIter = impl Iterator<Item = LlvmFeatureName<'a>>;

    fn into_iter(self) -> Self::IntoIter {
        let dependencies =
            self.dependencies.into_iter().map(|feat| LlvmFeatureName::Regular(feat.as_str()));
        std::iter::once(self.llvm_feature_name).chain(dependencies)
    }
}

/// Convert a Rust feature name to an LLVM feature name. Returning `None` means the
/// feature should be skipped, usually because it is not supported by the current
/// LLVM version.
///
/// WARNING: the features after applying `to_llvm_features` must be known
/// to LLVM or the feature detection code will walk past the end of the feature
/// array, leading to crashes.
///
/// To find a list of LLVM's names, see llvm-project/llvm/lib/Target/{ARCH}/*.td
/// where `{ARCH}` is the architecture name. Look for instances of `SubtargetFeature`.
///
/// Check the current rustc fork of LLVM in the repo at
/// <https://github.com/rust-lang/llvm-project/>. The commit in use can be found via the
/// `llvm-project` submodule in <https://github.com/rust-lang/rust/tree/HEAD/src> Though note that
/// Rust can also be build with an external precompiled version of LLVM which might lead to failures
/// if the oldest tested / supported LLVM version doesn't yet support the relevant intrinsics.
pub(crate) fn to_llvm_features<'a>(target: &Target, s: &'a str) -> Option<LLVMFeature<'a>> {
    let (major, _, _) = get_version();
    match target.arch {
        Arch::AArch64 | Arch::Arm64EC => {
            match s {
                "rcpc2" => Some(LLVMFeature::new("rcpc-immo")),
                "dpb" => Some(LLVMFeature::new("ccpp")),
                "dpb2" => Some(LLVMFeature::new("ccdp")),
                "frintts" => Some(LLVMFeature::new("fptoint")),
                "fcma" => Some(LLVMFeature::new("complxnum")),
                "pmuv3" => Some(LLVMFeature::new("perfmon")),
                "paca" => Some(LLVMFeature::new("pauth")),
                "pacg" => Some(LLVMFeature::new("pauth")),
                "flagm2" => Some(LLVMFeature::new("altnzcv")),
                // Rust ties fp and neon together.
                "neon" => Some(LLVMFeature::with_dependencies(
                    "neon",
                    smallvec![TargetFeatureFoldStrength::Both("fp-armv8")],
                )),
                // In LLVM neon implicitly enables fp, but we manually enable
                // neon when a feature only implicitly enables fp
                "fhm" => Some(LLVMFeature::new("fp16fml")),
                "fp16" => Some(LLVMFeature::new("fullfp16")),
                // Filter out features that are not supported by the current LLVM version
                "fpmr" => None, // only existed in 18
                // Withdrawn by ARM; removed from LLVM in 22
                "tme" => None,
                s => Some(LLVMFeature::new(s)),
            }
        }
        Arch::Arm => match s {
            "fp16" => Some(LLVMFeature::new("fullfp16")),
            s => Some(LLVMFeature::new(s)),
        },
        Arch::Nvptx64 => match s {
            "ptx91" | "ptx92" | "ptx93" if major < 23 => None,
            "sm_101" if major >= 24 => Some(LLVMFeature::new("sm_110")),
            "sm_101a" if major >= 24 => Some(LLVMFeature::new("sm_110a")),
            "sm_101f" if major >= 24 => Some(LLVMFeature::new("sm_110f")),
            s => Some(LLVMFeature::new(s)),
        },
        // Filter out features that are not supported by the current LLVM version
        Arch::PowerPC | Arch::PowerPC64 => match s {
            "power8-crypto" => Some(LLVMFeature::new("crypto")),
            s => Some(LLVMFeature::new(s)),
        },
        Arch::RiscV32 | Arch::RiscV64 => match s {
            // Filter out Rust-specific *virtual* target feature
            "zkne_or_zknd" => None,
            "i" => Some(LLVMFeature::inverted("e")),
            s => Some(LLVMFeature::new(s)),
        },
        Arch::Sparc | Arch::Sparc64 => match s {
            "leoncasa" => Some(LLVMFeature::new("hasleoncasa")),
            s => Some(LLVMFeature::new(s)),
        },
        Arch::X86 | Arch::X86_64 => match s {
            "sse4.2" => Some(LLVMFeature::with_dependencies(
                "sse4.2",
                smallvec![TargetFeatureFoldStrength::EnableOnly("crc32")],
            )),
            "pclmulqdq" => Some(LLVMFeature::new("pclmul")),
            "rdrand" => Some(LLVMFeature::new("rdrnd")),
            "bmi1" => Some(LLVMFeature::new("bmi")),
            "cmpxchg16b" => Some(LLVMFeature::new("cx16")),
            "lahfsahf" => Some(LLVMFeature::new("sahf")),
            "apxf" => Some(LLVMFeature::with_dependencies(
                "egpr",
                smallvec![
                    TargetFeatureFoldStrength::Both("push2pop2"),
                    TargetFeatureFoldStrength::Both("ppx"),
                    TargetFeatureFoldStrength::Both("ndd"),
                    TargetFeatureFoldStrength::Both("ccmp"),
                    TargetFeatureFoldStrength::Both("cf"),
                    TargetFeatureFoldStrength::Both("nf"),
                    TargetFeatureFoldStrength::Both("zu"),
                ],
            )),
            s => Some(LLVMFeature::new(s)),
        },
        _ => Some(LLVMFeature::new(s)),
    }
}

/// Extends the given list of target features with the LLVM target features that correspond
/// to the given Rust target feature.
/// This is written in curried style (returning a closure) so that it can be easily used with
/// `target_spec_to_backend_features` and `flag_to_backend_features`.
pub(crate) fn extend_with_llvm_features_for_rust_feature(
    sess: &EarlySession,
    llvm_features: &mut Vec<String>,
) -> impl FnMut(/* rust_feature */ &str, /* enable */ bool) {
    |rust_feature, enable| {
        // We run through `to_llvm_features` when
        // passing requests down to LLVM. This means that all in-language
        // features also work on the command line instead of having two
        // different names when the LLVM name and the Rust name differ.
        let Some(llvm_feature) = to_llvm_features(&sess.target, rust_feature) else { return };

        // Add the feature itself.
        llvm_features.push(if enable {
            llvm_feature.llvm_feature_name.enabled()
        } else {
            llvm_feature.llvm_feature_name.disabled()
        });
        // Add its dependencies.
        let enable_disable = if enable { '+' } else { '-' };
        llvm_features.extend(llvm_feature.dependencies.into_iter().filter_map(move |feat| match (
            enable, feat,
        ) {
            (_, TargetFeatureFoldStrength::Both(f))
            | (true, TargetFeatureFoldStrength::EnableOnly(f)) => {
                Some(format!("{enable_disable}{f}"))
            }
            _ => None,
        }));
    }
}

/// Used to generate cfg variables and apply features.
/// Must express features in the way Rust understands them.
///
/// We do not have to worry about RUSTC_SPECIFIC_FEATURES here, those are handled outside codegen.
pub(crate) fn target_config(sess: &EarlySession, global_llvm_features: &[String]) -> TargetConfig {
    require_inited();

    let triple = SmallCStr::new(&llvm_target(sess));
    let cpu = SmallCStr::new(target_cpu(sess));
    let features = CString::new(global_llvm_features.join(",")).unwrap();
    let mc_subtarget_info = OwnedMCSubtargetInfo::new(&triple, &cpu, &features)
        .unwrap_or_else(|err| llvm_err(sess.dcx(), err));

    let rust_target_features = rust_target_features(
        sess,
        |feature| {
            to_llvm_features(&sess.target, feature)
                .map(|f| {
                    SmallVec::<[(&str, bool); 2]>::from_iter(
                        f.into_iter()
                            .map(|f| (f.name(), matches!(f, LlvmFeatureName::Inverted(_)))),
                    )
                })
                .unwrap_or_default()
        },
        |feature| {
            // Determine whether the target CPU has the feature according to LLVM. We do *not*
            // consider `-Ctarget-features` here, `rust_target_features` handles those itself.
            to_llvm_features(&sess.target, feature)
                .is_some_and(|feat| mc_subtarget_info.has_features(feat))
        },
    );

    let mut cfg = TargetConfig {
        rust_target_features,
        has_reliable_f16: true,
        has_reliable_f16_math: true,
        has_reliable_f16b: true,
        has_reliable_f128: true,
        has_reliable_f128_math: true,
    };

    update_target_reliable_float_cfg(&sess.target, &mut cfg);
    cfg
}

/// Determine whether or not experimental float types are reliable based on known bugs.
fn update_target_reliable_float_cfg(target: &Target, cfg: &mut TargetConfig) {
    let target_arch = &target.arch;
    let target_os = &target.options.os;
    let target_endian = &target.options.endian;
    let target_env = &target.options.env;
    let target_abi = &target.options.cfg_abi;
    let target_pointer_width = target.pointer_width;
    let version = get_version();
    let (major, _, _) = version;

    cfg.has_reliable_f16 = match (target_arch, target_os) {
        // MinGW ABI bugs <https://gcc.gnu.org/bugzilla/show_bug.cgi?id=115054> resolved in GCC 16
        // but our toolchain hasn't been updated.
        (Arch::X86_64, Os::Windows) if *target_env == Env::Gnu && *target_abi != CfgAbi::Llvm => {
            false
        }
        // `f16` support only requires that symbols converting to and from `f32` are available. We
        // provide these in `compiler-builtins`, so `f16` should be available on all platforms that
        // do not have other ABI issues or LLVM crashes.
        _ => true,
    };

    // The heuristic for evaluating to true is twofold, namely;
    //
    // 1. Can LLVM compile an IR snippet containing `fpext bfloat %<var> to float`
    // 2. Does the documentation indicate `bf16` support, can be seen in the
    //    tracking issue; <https://github.com/rust-lang/rust/issues/160630>
    cfg.has_reliable_f16b = match (target_arch, target_os) {
        // This is similar to <https://github.com/llvm/llvm-project/issues/94434>, however
        // does not work until LLVM 23 on Windows.
        (Arch::Arm64EC, _) => major >= 23,
        (Arch::AArch64 | Arch::Arm, _) => true,
        // FIXME(f16b) until <https://github.com/llvm/llvm-project/issues/97896>
        // is resolved the below do not have a reliable `f16b`, on a widening
        // path a call to `__truncsfbf2` is emitted. Or when using architectural
        // extensions a non-portable narrowing instruction is emitted.
        (Arch::X86_64 | Arch::RiscV64 | Arch::LoongArch64, _) => false,
        _ => false,
    };

    cfg.has_reliable_f128 = match (target_arch, target_os) {
        // Unsupported https://github.com/llvm/llvm-project/issues/121122
        (Arch::AmdGpu, _) => false,
        (Arch::Arm64EC, _) if major < 23 => false, // (fixed in llvm23)
        // Selection bug <https://github.com/llvm/llvm-project/issues/95471>. This issue is closed
        // but basic math still does not work.
        (Arch::Nvptx64, _) => false,
        // ABI/LLVM bugs:
        // - with +vsx <https://github.com/llvm/llvm-project/pull/216613>
        // - without +vsx <https://github.com/rust-lang/rust/issues/125109>
        (Arch::PowerPC, _) => false,
        // AIX does not support f128.
        (Arch::PowerPC64, Os::Aix) => false,
        // ABI bugs on BE without +vsx <https://github.com/rust-lang/rust/issues/125109>.
        (Arch::PowerPC64, _) => cfg.rust_target_features.contains(&sym::vsx),
        // MinGW ABI bugs <https://gcc.gnu.org/bugzilla/show_bug.cgi?id=115054> (fixed in llvm23)
        (Arch::X86_64, Os::Windows)
            if *target_env == Env::Gnu && *target_abi != CfgAbi::Llvm && major < 23 =>
        {
            false
        }
        // There are no known problems on other platforms, so the only requirement is that symbols
        // are available. `compiler-builtins` provides all symbols required for core `f128`
        // support, so this should work for everything else.
        _ => true,
    };

    // Assume that working `f16` means working `f16` math for most platforms, since
    // operations just go through `f32`.
    cfg.has_reliable_f16_math = cfg.has_reliable_f16;

    cfg.has_reliable_f128_math = match (target_arch, target_os) {
        // LLVM lowers `fp128` math to `long double` symbols even on platforms where
        // `long double` is not IEEE binary128. See
        // <https://github.com/llvm/llvm-project/issues/44744>.
        //
        // This rules out anything that doesn't have `long double` = `binary128`: <= 32 bits
        // (`long double` is `f64`) and anything other than Linux (Windows and MacOS use `f64`).
        // x86-64 would also be a problem, except there's a special fix for linux-gnu.
        // We have to reject musl anyway because it doesn't have the symbols for f128 math.
        _ if target_pointer_width <= 32 => false,
        _ if *target_os != Os::Linux => false,
        _ if *target_env != Env::Gnu => false,
        // On big-endian powerpc the symbol selection is correct, despite __ibmf128 being
        // long double on the target, but the f128 symbols are not defined.
        (Arch::PowerPC | Arch::PowerPC64, _) if *target_endian == Endian::Big => false,
        // After applying all these exceptions, the rest should work.
        _ => true,
    } && cfg.has_reliable_f128;
}

pub(crate) fn print_version() {
    let (major, minor, patch) = get_version();
    println!("LLVM version: {major}.{minor}.{patch}");
}

/// Returns the version of LLVM that we are actually linked to at runtime.
pub(crate) fn get_version() -> (u32, u32, u32) {
    let mut llvm_major = 0;
    let mut llvm_minor = 0;
    let mut llvm_patch = 0;
    llvm::LLVMGetVersion(&mut llvm_major, &mut llvm_minor, &mut llvm_patch);
    (llvm_major, llvm_minor, llvm_patch)
}

/// The LLVM target triple to use for the session's target.
///
/// The UEFI targets are lowered through LLVM's `*-unknown-uefi` targets with
/// LLVM 24 or later, and through the Windows targets with older LLVMs.
pub(crate) fn llvm_target(sess: &EarlySession) -> Cow<'_, str> {
    let triple = versioned_llvm_target(sess);
    if sess.target.os == Os::Uefi && get_version() < (24, 0, 0) {
        return triple.replace("-unknown-uefi", "-unknown-windows").into();
    }
    triple
}

pub(crate) fn print_passes() {
    // Can be called without initializing LLVM
    unsafe {
        llvm::LLVMRustPrintPasses();
    }
}

fn llvm_target_features(tm: &llvm::TargetMachine) -> Vec<(&str, &str)> {
    let len = unsafe { llvm::LLVMRustGetTargetFeaturesCount(tm) };
    let mut ret = Vec::with_capacity(len);
    for i in 0..len {
        unsafe {
            let mut feature = ptr::null();
            let mut desc = ptr::null();
            llvm::LLVMRustGetTargetFeature(tm, i, &mut feature, &mut desc);
            if feature.is_null() || desc.is_null() {
                bug!("LLVM returned a `null` target feature string");
            }
            let feature = CStr::from_ptr(feature).to_str().unwrap_or_else(|e| {
                bug!("LLVM returned a non-utf8 feature string: {}", e);
            });
            let desc = CStr::from_ptr(desc).to_str().unwrap_or_else(|e| {
                bug!("LLVM returned a non-utf8 feature string: {}", e);
            });
            ret.push((feature, desc));
        }
    }
    ret
}

pub(crate) fn print(req: &PrintRequest, out: &mut String, sess: &Session) {
    require_inited();
    let tm = create_informational_target_machine(sess);
    match req.kind {
        PrintKind::TargetCPUs => print_target_cpus(sess, tm.raw(), out),
        PrintKind::TargetFeatures => print_target_features(sess, tm.raw(), out),
        _ => bug!("rustc_codegen_llvm can't handle print request: {:?}", req),
    }
}

fn print_target_cpus(sess: &Session, tm: &llvm::TargetMachine, out: &mut String) {
    let cpu_names = llvm::build_string(|s| unsafe {
        llvm::LLVMRustPrintTargetCPUs(tm, s);
    })
    .unwrap();

    struct Cpu<'a> {
        cpu_name: &'a str,
        remark: String,
    }
    // Compare CPU against current target to label the default. Do not print it if
    // `need_explicit_cpu` is set, because in that case the concept of default makes less sense.
    let target_cpu = handle_native(&sess.target.cpu);
    let make_remark = |cpu_name| {
        if cpu_name == target_cpu && !sess.target.need_explicit_cpu {
            // FIXME(#132514): This prints the LLVM target string, which can be
            // different from the Rust target string. Is that intended?
            let target = &sess.target.llvm_target;
            format!(
                " - This is the default target CPU for the current build target (currently {target})."
            )
        } else {
            "".to_owned()
        }
    };
    let mut cpus = cpu_names
        .lines()
        .filter(|cpu_name| {
            !sess.target.unsupported_cpus.contains(&std::borrow::Cow::Borrowed(*cpu_name))
        })
        .map(|cpu_name| Cpu { cpu_name, remark: make_remark(cpu_name) })
        .collect::<VecDeque<_>>();

    // Only print the "native" entry when host and target are the same arch,
    // since otherwise it could be wrong or misleading.
    // Also do not print it if `requires_consistent_cpu` is set, because in this case
    // "native" would be rejected.
    if sess.host.arch == sess.target.arch && !sess.target.requires_consistent_cpu {
        let host = get_host_cpu_name();
        cpus.push_front(Cpu {
            cpu_name: NATIVE_CPU,
            remark: format!(" - Select the CPU of the current host (currently {host})."),
        });
    }

    let max_name_width = cpus.iter().map(|cpu| cpu.cpu_name.len()).max().unwrap_or(0);
    writeln!(out, "Available CPUs for this target:").unwrap();
    for Cpu { cpu_name, remark } in cpus {
        // Only pad the CPU name if there's a remark to print after it.
        let width = if remark.is_empty() { 0 } else { max_name_width };
        writeln!(out, "    {cpu_name:<width$}{remark}").unwrap();
    }
}

fn print_target_features(sess: &Session, tm: &llvm::TargetMachine, out: &mut String) {
    let mut llvm_target_features = llvm_target_features(tm);
    let mut known_llvm_target_features = FxHashSet::<&'static str>::default();
    let mut rustc_target_features = sess
        .target
        .existing_rust_target_features()
        .iter()
        .filter_map(|(feature, gate, _implied)| {
            if !gate.in_cfg() {
                // Only list (experimentally) supported features.
                return None;
            }
            // LLVM asserts that these are sorted. LLVM and Rust both use byte comparison for these
            // strings.
            let llvm_feature = to_llvm_features(&sess.target, feature)?.llvm_feature_name;
            let desc = match llvm_target_features
                .binary_search_by_key(&llvm_feature.name(), |(f, _d)| f)
                .ok()
            {
                Some(index) => {
                    known_llvm_target_features.insert(llvm_feature.name());
                    if let LlvmFeatureName::Regular(_) = llvm_feature {
                        llvm_target_features[index].1
                    } else {
                        // Don't use the LLVM description for inverted target features.
                        ""
                    }
                }
                None => "",
            };

            Some((*feature, desc))
        })
        .collect::<Vec<_>>();

    // Since we add this at the end ...
    rustc_target_features.extend_from_slice(&[(
        "crt-static",
        "Enables C Run-time Libraries to be statically linked",
    )]);
    // ... we need to sort the list again.
    rustc_target_features.sort();

    llvm_target_features.retain(|(f, _d)| !known_llvm_target_features.contains(f));

    let max_feature_len = llvm_target_features
        .iter()
        .chain(rustc_target_features.iter())
        .map(|(feature, _desc)| feature.len())
        .max()
        .unwrap_or(0);

    writeln!(out, "Features supported by rustc for this target:").unwrap();
    for (feature, desc) in &rustc_target_features {
        writeln!(out, "    {feature:max_feature_len$} - {desc}.").unwrap();
    }
    writeln!(out, "\nCode-generation features supported by LLVM for this target:").unwrap();
    for (feature, desc) in &llvm_target_features {
        writeln!(out, "    {feature:max_feature_len$} - {desc}.").unwrap();
    }
    if llvm_target_features.is_empty() {
        writeln!(out, "    Target features listing is not supported by this LLVM version.")
            .unwrap();
    }
    writeln!(out, "\nUse +feature to enable a feature, or -feature to disable it.").unwrap();
    writeln!(out, "For example, rustc -C target-cpu=mycpu -C target-feature=+feature1,-feature2\n")
        .unwrap();
    writeln!(out, "Code-generation features cannot be used in cfg or #[target_feature],").unwrap();
    writeln!(out, "and may be renamed or removed in a future version of LLVM or rustc.\n").unwrap();
}

/// Returns the host CPU name, according to LLVM.
fn get_host_cpu_name() -> &'static str {
    let mut len = 0;
    // SAFETY: The underlying C++ global function returns a `StringRef` that
    // isn't tied to any particular backing buffer, so it must be 'static.
    let slice: &'static [u8] = unsafe {
        let ptr = llvm::LLVMRustGetHostCPUName(&mut len);
        assert!(!ptr.is_null());
        slice::from_raw_parts(ptr, len)
    };
    str::from_utf8(slice).expect("host CPU name should be UTF-8")
}

/// If the given string is `"native"`, returns the host CPU name according to
/// LLVM. Otherwise, the string is returned as-is.
fn handle_native(cpu_name: &str) -> &str {
    match cpu_name {
        NATIVE_CPU => get_host_cpu_name(),
        _ => cpu_name,
    }
}

pub(crate) fn target_cpu(sess: &EarlySession) -> &str {
    let cpu_name = sess.opts.cg.target_cpu.as_deref().unwrap_or_else(|| &sess.target.cpu);
    handle_native(cpu_name)
}

/// The target features for compiler flags other than `-Ctarget-features`.
fn llvm_features_by_flags(sess: &EarlySession, features: &mut Vec<String>) {
    if wants_wasm_eh(&sess.target) && sess.panic_strategy() == PanicStrategy::Unwind {
        features.push("+exception-handling".into());
    }

    target_features::retpoline_features_by_flags(sess, features);
    target_features::sanitizer_features_by_flags(sess, features);

    // -Zfixed-x18
    if sess.opts.unstable_opts.fixed_x18 {
        if sess.target.arch != Arch::AArch64 {
            sess.dcx()
                .emit_fatal(diagnostics::FixedX18InvalidArch { arch: sess.target.arch.desc() });
        } else {
            features.push("+reserve-x18".into());
        }
    }
}

/// The list of LLVM features computed from the target itself as well as from `-Ctarget-cpu` and
/// `-Zllvm-target-feature` and from `-C` flags that under the hood are mapped to target features in
/// LLVM. Does NOT include the features in `-Ctarget-feature`!
pub(crate) fn base_llvm_features(sess: &EarlySession) -> Vec<String> {
    // Features that come earlier are overridden by conflicting features later in the string.
    // Typically we'll want more explicit settings to override the implicit ones, so we process
    // features in the following order:
    //
    // * Features from -Ctarget-cpu=*; are overridden by [^1]
    // * Features implied by --target; are overridden by
    // * Features from -Zllvm-target-feature; are overridden by
    // [this function is done here, the rest happens elsewhere]
    // * Features from -Ctarget-feature; are overridden by
    // * function specific features
    //
    // [^1]: target-cpu=native is handled here, other target-cpu values are handled implicitly
    // through LLVM TargetMachine implementation.
    //
    // The reason this function stops before -Ctarget-feature is because for -Ctarget-feature we do
    // *not* want backend-side implications to apply, only implications that we explicitly configure
    // for Rust target features. The Rust session (for `cfg(target_feature)`) and the backend
    // therefore start with the target features computed here, and then add -Ctarget-feature and
    // function-specific features themselves. To ensure both are consistent in terms of which
    // features end up being enabled, it is therefore necessary to do those two after everything
    // else. (It is worth mentioning that the target features implied by --target are also Rust
    // target features but for those, we *do* let the backend add its own implications before
    // computing `cfg(target_feature)`).
    //
    // FIXME(nagisa): it isn't clear what's the best interaction between features implied by
    // `-Ctarget-cpu` and `--target` are. On one hand, you'd expect CLI arguments to always
    // override anything that's implicit, so e.g. when there's no `--target` flag, features implied
    // the host target are overridden by `-Ctarget-cpu=*`. On the other hand, what about when both
    // `--target` and `-Ctarget-cpu=*` are specified? Both then imply some target features and both
    // flags are specified by the user on the CLI. It isn't as clear-cut which order of precedence
    // should be taken in cases like these.
    let mut features = vec![];

    // -Ctarget-cpu=native
    match sess.opts.cg.target_cpu {
        Some(ref s) if s == NATIVE_CPU => {
            // We have already figured out the actual CPU name with `LLVMRustGetHostCPUName` and set
            // that for LLVM, so the features implied by that CPU name will be available everywhere.
            // However, that is not sufficient: e.g. `skylake` alone is not sufficient to tell if
            // some of the instructions are available or not. So we have to also explicitly ask for
            // the exact set of features available on the host, and enable all of them.
            let features_string = unsafe {
                let ptr = llvm::LLVMGetHostCPUFeatures();
                let features_string = if !ptr.is_null() {
                    CStr::from_ptr(ptr)
                        .to_str()
                        .unwrap_or_else(|e| {
                            bug!("LLVM returned a non-utf8 features string: {}", e);
                        })
                        .to_owned()
                } else {
                    bug!("could not allocate host CPU features, LLVM returned a `null` string");
                };

                llvm::LLVMDisposeMessage(ptr);

                features_string
            };
            if !features_string.is_empty() {
                features.extend(features_string.split(',').map(String::from));
            }
        }
        Some(_) | None => {}
    };

    // Features implied by an implicit or explicit `--target`.
    target_features::target_spec_to_backend_features(
        sess,
        extend_with_llvm_features_for_rust_feature(sess, &mut features),
    );

    // `-C` flags that map to LLVM target features.
    // We need to include them even with `only_base_features` as this is used to populate
    // `sess.rust_target_features` where we very much want them to be present (e.g. the inline
    // asm logic uses that to check which registers may be used).
    llvm_features_by_flags(sess, &mut features);

    // `-Zllvm-target-feature`, all the way at the end to overwrite everything.
    // Should be picked up by `cfg` (e.g. if someone enables AVX this way).
    for feature in sess.opts.unstable_opts.llvm_target_feature.split(',') {
        if feature.is_empty() {
            continue;
        }
        if feature.starts_with('+') || feature.starts_with('-') {
            features.push(feature.to_owned());
        } else {
            // LLVM seems to silently ignore entries without leading `+`/`-`. Let's emit a warning
            // to avoid confusion.
            sess.dcx().emit_warn(diagnostics::UnknownLlvmTargetFeaturePrefix { feature });
        }
    }

    features
}

pub(crate) fn tune_cpu(sess: &Session) -> Option<&str> {
    let name = sess.opts.unstable_opts.tune_cpu.as_ref()?;
    Some(handle_native(name))
}

pub(crate) fn target_has_mnemonic(sess: &Session, mnemonic: &str) -> bool {
    require_inited();
    let tm = create_informational_target_machine(sess);
    let cstr = SmallCStr::new(mnemonic);
    unsafe { llvm::LLVMRustTargetHasMnemonic(tm.raw(), cstr.as_ptr()) }
}
