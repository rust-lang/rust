use std::borrow::Cow;
use std::collections::HashSet;
use std::env;

use gccjit::{Context, Version};
use rustc_codegen_ssa::target_features;
use rustc_data_structures::smallvec::{SmallVec, smallvec};
use rustc_session::config::NATIVE_CPU;
use rustc_session::{EarlySession, Session};
use rustc_target::spec::{
    Arch, MergeFunctions, RelocModel, StackProbeType, StackProtector, Target,
};

fn gcc_features_by_flags(sess: &EarlySession, features: &mut Vec<String>) {
    target_features::retpoline_features_by_flags(sess, features);
    // FIXME: LLVM also sets +reserve-x18 here under some conditions.
}

/// The list of GCC features computed from the target itself as well as from `-Ctarget-cpu` and from
/// `-C` flags that under the hood are mapped to target features in GCC. Does NOT include the
/// features in `-Ctarget-feature`!
pub(crate) fn base_gcc_features(sess: &EarlySession) -> Vec<String> {
    // Features that come earlier are overridden by conflicting features later in the string.
    // Typically we'll want more explicit settings to override the implicit ones, so:
    //
    // * Features from -Ctarget-cpu=*; are overridden by [^1]
    // * Features implied by --target; are overridden by
    // * Features from -Ctarget-feature; are overridden by
    // * function specific features.
    //
    // [^1]: target-cpu=native is handled here, other target-cpu values are handled implicitly
    // through GCC march implementation.
    //
    // FIXME(nagisa): it isn't clear what's the best interaction between features implied by
    // `-Ctarget-cpu` and `--target` are. On one hand, you'd expect CLI arguments to always
    // override anything that's implicit, so e.g. when there's no `--target` flag, features implied
    // the host target are overridden by `-Ctarget-cpu=*`. On the other hand, what about when both
    // `--target` and `-Ctarget-cpu=*` are specified? Both then imply some target features and both
    // flags are specified by the user on the CLI. It isn't as clear-cut which order of precedence
    // should be taken in cases like these.
    let mut features = vec![];

    // Features implied by an implicit or explicit `--target`.
    target_features::target_spec_to_backend_features(
        sess,
        extend_with_gcc_features_for_rust_feature(sess, &mut features),
    );

    gcc_features_by_flags(sess, &mut features);

    features
}

// To find a list of GCC's names, check https://gcc.gnu.org/onlinedocs/gcc/Function-Attributes.html
pub fn to_gcc_features<'a>(target: &Target, s: &'a str) -> SmallVec<[&'a str; 2]> {
    match (&target.arch, s) {
        // FIXME: seems like x87 does not exist?
        (&Arch::X86 | &Arch::X86_64, "x87") => smallvec![],
        (&Arch::X86 | &Arch::X86_64, "sse4.2") => smallvec!["sse4.2", "crc32"],
        (&Arch::X86 | &Arch::X86_64, "pclmulqdq") => smallvec!["pclmul"],
        (&Arch::X86 | &Arch::X86_64, "rdrand") => smallvec!["rdrnd"],
        (&Arch::X86 | &Arch::X86_64, "bmi1") => smallvec!["bmi"],
        (&Arch::X86 | &Arch::X86_64, "cmpxchg16b") => smallvec!["cx16"],
        (&Arch::X86 | &Arch::X86_64, "lahfsahf") => smallvec!["sahf"],
        (&Arch::X86 | &Arch::X86_64, "avx512vaes") => smallvec!["vaes"],
        (&Arch::X86 | &Arch::X86_64, "avx512gfni") => smallvec!["gfni"],
        (&Arch::X86 | &Arch::X86_64, "avx512vpclmulqdq") => smallvec!["vpclmulqdq"],
        // NOTE: seems like GCC requires 'avx512bw' for 'avx512vbmi2'.
        (&Arch::X86 | &Arch::X86_64, "avx512vbmi2") => {
            smallvec!["avx512vbmi2", "avx512bw"]
        }
        // NOTE: seems like GCC requires 'avx512bw' for 'avx512bitalg'.
        (&Arch::X86 | &Arch::X86_64, "avx512bitalg") => {
            smallvec!["avx512bitalg", "avx512bw"]
        }
        (&Arch::AArch64, "rcpc2") => smallvec!["rcpc-immo"],
        (&Arch::AArch64, "dpb") => smallvec!["ccpp"],
        (&Arch::AArch64, "dpb2") => smallvec!["ccdp"],
        (&Arch::AArch64, "frintts") => smallvec!["fptoint"],
        (&Arch::AArch64, "fcma") => smallvec!["complxnum"],
        (&Arch::AArch64, "pmuv3") => smallvec!["perfmon"],
        (&Arch::AArch64, "paca") => smallvec!["pauth"],
        (&Arch::AArch64, "pacg") => smallvec!["pauth"],
        // Rust ties fp and neon together. In GCC neon implicitly enables fp,
        // but we manually enable neon when a feature only implicitly enables fp
        (&Arch::AArch64, "f32mm") => smallvec!["f32mm", "neon"],
        (&Arch::AArch64, "f64mm") => smallvec!["f64mm", "neon"],
        (&Arch::AArch64, "fhm") => smallvec!["fp16fml", "neon"],
        (&Arch::AArch64, "fp16") => smallvec!["fullfp16", "neon"],
        (&Arch::AArch64, "jsconv") => smallvec!["jsconv", "neon"],
        (&Arch::AArch64, "sve") => smallvec!["sve", "neon"],
        (&Arch::AArch64, "sve2") => smallvec!["sve2", "neon"],
        (&Arch::AArch64, "sve2-aes") => smallvec!["sve2-aes", "neon"],
        (&Arch::AArch64, "sve2-sm4") => smallvec!["sve2-sm4", "neon"],
        (&Arch::AArch64, "sve2-sha3") => smallvec!["sve2-sha3", "neon"],
        (&Arch::AArch64, "sve2-bitperm") => smallvec!["sve2-bitperm", "neon"],
        (_, s) => smallvec![s],
    }
}

/// Extends the given list of target features with the GCC target features that correspond
/// to the given Rust target feature.
/// This is written in curried style (returning a closure) so that it can be easily used with
/// `target_spec_to_backend_features` and `flag_to_backend_features`.
pub(crate) fn extend_with_gcc_features_for_rust_feature(
    sess: &EarlySession,
    gcc_features: &mut Vec<String>,
) -> impl FnMut(/* rust_feature */ &str, /* enable */ bool) {
    |rust_feature, enable| {
        // We run through `to_gcc_features` when
        // passing requests down to GCC. This means that all in-language
        // features also work on the command line instead of having two
        // different names when the GCC name and the Rust name differ.
        gcc_features.extend(
            to_gcc_features(&sess.target, rust_feature)
                .iter()
                .flat_map(|feat| to_gcc_features(&sess.target, feat).into_iter())
                .map(|feature| if !enable { format!("-{}", feature) } else { feature.to_string() }),
        );
    }
}

/// Translate a Rust AArch64 feature name to the GCC extension enabled by `target("+name")`.
/// GCC rejects unknown extensions, so features without one return `None`.
#[cfg(feature = "master")]
pub fn to_gcc_aarch64_extension(feature: &str) -> Option<&'static str> {
    let extension = match feature {
        "neon" => "simd",
        "rdm" => "rdma",
        "fhm" => "fp16fml",
        "jsconv" => "jscvt",
        "mte" => "memtag",
        "rand" => "rng",
        "spe" => "profile",
        "paca" | "pacg" => "pauth",
        "aes" => "aes",
        "bf16" => "bf16",
        "crc" => "crc",
        "cssc" => "cssc",
        "dotprod" => "dotprod",
        "f32mm" => "f32mm",
        "f64mm" => "f64mm",
        "faminmax" => "faminmax",
        "fcma" => "fcma",
        "flagm" => "flagm",
        "flagm2" => "flagm2",
        "fp8" => "fp8",
        "fp8dot2" => "fp8dot2",
        "fp8dot4" => "fp8dot4",
        "fp8fma" => "fp8fma",
        "fp16" => "fp16",
        "frintts" => "frintts",
        "i8mm" => "i8mm",
        "lse" => "lse",
        "lse128" => "lse128",
        "lut" => "lut",
        "mops" => "mops",
        "rcpc" => "rcpc",
        "rcpc2" => "rcpc2",
        "rcpc3" => "rcpc3",
        "sb" => "sb",
        "sha2" => "sha2",
        "sha3" => "sha3",
        "sm4" => "sm4",
        "sme" => "sme",
        "sme-b16b16" => "sme-b16b16",
        "sme-f8f16" => "sme-f8f16",
        "sme-f8f32" => "sme-f8f32",
        "sme-f16f16" => "sme-f16f16",
        "sme-f64f64" => "sme-f64f64",
        "sme-i16i64" => "sme-i16i64",
        "sme-lutv2" => "sme-lutv2",
        "sme2" => "sme2",
        "sme2p1" => "sme2p1",
        "ssbs" => "ssbs",
        "ssve-fp8dot2" => "ssve-fp8dot2",
        "ssve-fp8dot4" => "ssve-fp8dot4",
        "ssve-fp8fma" => "ssve-fp8fma",
        "sve" => "sve",
        "sve-b16b16" => "sve-b16b16",
        "sve2" => "sve2",
        "sve2-aes" => "sve2-aes",
        "sve2-bitperm" => "sve2-bitperm",
        "sve2-sha3" => "sve2-sha3",
        "sve2-sm4" => "sve2-sm4",
        "sve2p1" => "sve2p1",
        "tme" => "tme",
        "wfxt" => "wfxt",
        _ => return None,
    };
    Some(extension)
}

/// Translate a Rust feature name to the name libgccjit reports in its target
/// info (see gcc/config/aarch64/aarch64-jit.cc and aarch64-option-extensions.def).
pub fn to_gcc_target_info_feature<'a>(sess: &EarlySession, feature: &'a str) -> &'a str {
    match (&sess.target.arch, feature) {
        (&Arch::AArch64, "neon") => "asimd",
        (_, feature) => feature,
    }
}

fn arch_to_gcc(name: &str) -> &str {
    match name {
        "M68000" => "68000",
        "M68010" => "68010",
        "M68020" => "68020",
        "M68030" => "68030",
        "M68040" => "68040",
        "M68060" => "68060",
        _ => name,
    }
}

fn handle_native(name: &str) -> Cow<'_, str> {
    if name != NATIVE_CPU {
        return arch_to_gcc(name).into();
    }

    #[cfg(feature = "master")]
    {
        // Get the native arch.
        let context = Context::default();
        Cow::Owned(context.get_target_info().arch().to_str().unwrap().to_string())
    }
    #[cfg(not(feature = "master"))]
    unimplemented!();
}

pub(crate) fn target_cpu_option(sess: &EarlySession) -> Option<String> {
    let cpu = target_cpu(sess);
    if cpu == "generic" {
        return None;
    }

    // Alpha GCC rejects `-march=ev56` and uses `-mcpu=ev56` to select the instruction set
    // and scheduling model for that processor.
    // FIXME: Use Arch::Alpha once the pinned rustc includes the Alpha target.
    let option = if sess.target.arch.desc() == "alpha" { "-mcpu" } else { "-march" };
    Some(format!("{option}={cpu}"))
}

pub fn target_cpu(sess: &EarlySession) -> Cow<'_, str> {
    match sess.opts.cg.target_cpu {
        Some(ref name) => handle_native(name),
        None => handle_native(sess.target.cpu.as_ref()),
    }
}

pub(crate) fn default_target_options(arch: &Arch) -> &'static [&'static str] {
    match *arch {
        Arch::X86 | Arch::X86_64 => &["-masm=intel"],
        // FIXME: Use Arch::Alpha once the pinned rustc includes the Alpha target.
        _ if arch.desc() == "alpha" => &["-mieee"],
        _ => &[],
    }
}

pub fn new_context<'gcc>(sess: &Session) -> Context<'gcc> {
    let context = Context::default();
    for &option in default_target_options(&sess.target.arch) {
        context.add_command_line_option(option);
    }
    #[cfg(feature = "master")]
    {
        context.set_special_chars_allowed_in_func_names("$.*");
        let version = Version::get();
        let version = format!("{}.{}.{}", version.major, version.minor, version.patch);
        context.set_output_ident(&format!(
            "rustc version {} with libgccjit {}",
            rustc_interface::util::rustc_version_str().unwrap_or("unknown version"),
            version,
        ));
    }
    if !sess.must_emit_unwind_tables() {
        context.add_command_line_option("-fno-asynchronous-unwind-tables");
    }

    if sess.panic_strategy().unwinds() {
        context.add_command_line_option("-fexceptions");
        context.add_driver_option("-fexceptions");
    }

    let disabled_features: HashSet<_> = sess
        .opts
        .cg
        .target_feature
        .split(',')
        .filter(|feature| feature.starts_with('-'))
        .map(|string| &string[1..])
        .collect();

    if !disabled_features.contains("avx") && sess.target.arch == Arch::X86_64 {
        // NOTE: we always enable AVX because the equivalent of llvm.x86.sse2.cmp.pd in GCC for
        // SSE2 is multiple builtins, so we use the AVX __builtin_ia32_cmppd instead.
        // FIXME(antoyo): use the proper builtins for llvm.x86.sse2.cmp.pd and similar.
        context.add_command_line_option("-mavx");
    }

    add_feature_options(&context, &sess.target.arch, &sess.backend_target_features);

    for arg in &sess.opts.cg.llvm_args {
        context.add_command_line_option(arg);
    }
    // NOTE: This is needed to compile the file src/intrinsic/archs.rs during a bootstrap of rustc.
    context.add_command_line_option("-fno-var-tracking-assignments");
    // NOTE: an optimization (https://github.com/rust-lang/rustc_codegen_gcc/issues/53).
    context.add_command_line_option("-fno-semantic-interposition");
    // NOTE: Rust relies on LLVM not doing TBAA (https://github.com/rust-lang/unsafe-code-guidelines/issues/292).
    context.add_command_line_option("-fno-strict-aliasing");
    // NOTE: Rust relies on LLVM doing wrapping on overflow.
    context.add_command_line_option("-fwrapv");
    // NOTE: match C/C++'s flag_complex_method, which GCC 16's LTO inliner requires to be equal.
    if Version::get().major >= 16 {
        context.add_command_line_option("-fcx-method=stdc");
    }
    // NOTE: This is needed to hide a warning caused by the alignment fix on byval arguments.
    context.add_command_line_option("-Wno-psabi");

    if let Some(model) = sess.code_model() {
        use rustc_target::spec::CodeModel;

        context.add_command_line_option(match model {
            CodeModel::Tiny => "-mcmodel=tiny",
            CodeModel::Small => "-mcmodel=small",
            CodeModel::Kernel => "-mcmodel=kernel",
            CodeModel::Medium => "-mcmodel=medium",
            CodeModel::Large => "-mcmodel=large",
        });
    }

    match sess.stack_protector() {
        StackProtector::All => context.add_command_line_option("-fstack-protector-all"),
        StackProtector::Strong => context.add_command_line_option("-fstack-protector-strong"),
        StackProtector::None => (),
    }

    match sess.merge_functions() {
        MergeFunctions::Disabled => {
            context.add_command_line_option("-fno-ipa-icf-functions");
        }
        // GCC always merges functions with trampolines rather than aliases, so we don't
        // need to differentiate MergeFunctions::Trampolines and MergeFunctions::Aliases
        // as trampolines are allowed either way.
        MergeFunctions::Trampolines | MergeFunctions::Aliases => {}
    }

    match sess.target.stack_probes {
        StackProbeType::None => (),
        StackProbeType::Inline | StackProbeType::InlineOrCall { .. } => {
            context.add_command_line_option("-fstack-clash-protection");
            // GCC assumes a 64 KiB guard on AArch64, so frames up to 63 KiB would skip the
            // single-page guard of Rust threads.
            if sess.target.arch == Arch::AArch64 {
                context.add_command_line_option("--param=stack-clash-protection-guard-size=12");
            }
        }
        // FIXME(antoyo): We should define the stack probe symbol to be __rust_probestack, but it seems GCC cannot do that.
        StackProbeType::Call => (),
    };

    add_pic_option(&context, sess.relocation_model());

    if let Some(option) = target_cpu_option(sess) {
        context.add_command_line_option(&option);
        // NOTE: we use both add_command_line_option and add_driver_option because the former
        // only reaches the compiler, while the driver is what runs the assembler: without
        // the CPU option there, it assembles for the CPU GCC was configured for (e.g. 68020 for
        // m68k-linux) and can emit instructions the target CPU lacks (e.g. bra.l on a 68000).
        context.add_driver_option(&option);
    }

    if sess.opts.unstable_opts.function_sections.unwrap_or(sess.target.function_sections) {
        context.add_command_line_option("-ffunction-sections");
        context.add_command_line_option("-fdata-sections");
    }

    if env::var("CG_GCCJIT_DUMP_RTL").as_deref() == Ok("1") {
        context.add_command_line_option("-fdump-rtl-vregs");
    }
    if env::var("CG_GCCJIT_DUMP_RTL_ALL").as_deref() == Ok("1") {
        context.add_command_line_option("-fdump-rtl-all");
    }
    if env::var("CG_GCCJIT_DUMP_TREE_ALL").as_deref() == Ok("1") {
        context.add_command_line_option("-fdump-tree-all-eh");
    }
    if env::var("CG_GCCJIT_DUMP_IPA_ALL").as_deref() == Ok("1") {
        context.add_command_line_option("-fdump-ipa-all-eh");
    }
    if env::var("CG_GCCJIT_DUMP_CODE").as_deref() == Ok("1") {
        context.set_dump_code_on_compile(true);
    }
    if env::var("CG_GCCJIT_DUMP_GIMPLE").as_deref() == Ok("1") {
        context.set_dump_initial_gimple(true);
    }
    if env::var("CG_GCCJIT_DUMP_EVERYTHING").as_deref() == Ok("1") {
        context.set_dump_everything(true);
    }
    if env::var("CG_GCCJIT_KEEP_INTERMEDIATES").as_deref() == Ok("1") {
        context.set_keep_intermediates(true);
    }
    if env::var("CG_GCCJIT_VERBOSE").as_deref() == Ok("1") {
        context.add_driver_option("-v");
    }

    context
}

/// Add the options for the global `features` that are not applied with function attributes.
fn add_feature_options(context: &Context<'_>, arch: &Arch, features: &[String]) {
    if *arch == Arch::AArch64 {
        // Unlike LLVM, GCC enables outline atomics by default, but their libgcc helpers are
        // missing on targets without this feature, like the Linux kernel. Only AArch64 has it.
        let outline_atomics =
            feature_setting(features, "outline-atomics") == FeatureSetting::Enabled;
        context.add_command_line_option(if outline_atomics {
            "-moutline-atomics"
        } else {
            "-mno-outline-atomics"
        });

        // Rust's `neon` covers both FP and SIMD, so without it (e.g. on softfloat targets like the
        // Linux kernel) GCC must not touch those registers at all.
        if feature_setting(features, "neon") == FeatureSetting::Disabled {
            context.add_command_line_option("-mgeneral-regs-only");
        }
    }
}

/// Configure the target info `context` with the global `features`, like codegen does.
#[cfg(feature = "master")]
pub fn add_target_info_feature_options(context: &Context<'_>, arch: &Arch, features: &[String]) {
    add_feature_options(context, arch, features);
    // Codegen applies these as function attributes, which the target info does not see. Of the
    // arches using these attributes, libgccjit only has target info for x86, not PowerPC.
    if matches!(arch, Arch::X86 | Arch::X86_64) {
        for feature in
            features.iter().filter_map(|feature| to_gcc_target_attribute_feature(feature))
        {
            context.add_command_line_option(format!("-m{}", feature));
        }
    }
}

/// The spelling of a global `feature` in a GCC `target` attribute, e.g. `no-sse` for `-sse`.
pub fn to_gcc_target_attribute_feature(feature: &str) -> Option<String> {
    // FIXME(antoyo): support soft-float.
    if feature.contains("soft-float") {
        return None;
    }

    if feature.starts_with('-') {
        Some(format!("no{}", feature))
    } else if let Some(stripped) = feature.strip_prefix('+') {
        Some(stripped.to_string())
    } else {
        Some(feature.to_string())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FeatureSetting {
    Enabled,
    Disabled,
    /// No global feature mentions it.
    Unspecified,
}

/// The last setting of `feature` in `features`.
fn feature_setting(features: &[String], feature: &str) -> FeatureSetting {
    features
        .iter()
        .rev()
        .find_map(|global_feature| match global_feature.strip_prefix('-') {
            Some(disabled) if disabled == feature => Some(FeatureSetting::Disabled),
            Some(_) => None,
            None => (global_feature.strip_prefix('+').unwrap_or(global_feature) == feature)
                .then_some(FeatureSetting::Enabled),
        })
        .unwrap_or(FeatureSetting::Unspecified)
}

pub fn add_pic_option<'gcc>(context: &Context<'gcc>, relocation_model: RelocModel) {
    match relocation_model {
        rustc_target::spec::RelocModel::Static => {
            context.add_command_line_option("-fno-pie");
            context.add_driver_option("-fno-pie");
        }
        rustc_target::spec::RelocModel::Pic => {
            context.add_command_line_option("-fPIC");
            // NOTE: we use both add_command_line_option and add_driver_option because the usage in
            // base (compile_codegen_unit) requires add_command_line_option while the usage
            // in the back::write module (codegen) requires add_driver_option.
            context.add_driver_option("-fPIC");
        }
        rustc_target::spec::RelocModel::Pie => {
            context.add_command_line_option("-fPIE");
            context.add_driver_option("-fPIE");
        }
        model => eprintln!("Unsupported relocation model: {:?}", model),
    }
}
