//! Compilation of native dependencies like LLVM.
//!
//! Native projects like LLVM unfortunately aren't suited just yet for
//! compilation in build scripts that Cargo has. This is because the
//! compilation takes a *very* long time but also because we don't want to
//! compile LLVM 3 times as part of a normal bootstrap (we want it cached).
//!
//! LLVM and compiler-rt are essentially just wired up to everything else to
//! ensure that they're always in place if needed.

use std::env::consts::EXE_EXTENSION;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::{env, fs};

use build_helper::git::PathFreshness;

use crate::core::build_steps::llvm;
use crate::core::builder::{
    Builder, CommandLineStep, Kind, RunConfig, ShouldRun, Step, StepMetadata,
};
use crate::core::config::{Config, LlvmCiMode, LlvmPgoGenerationMode, TargetSelection};
use crate::core::session::CLang;
use crate::trace;
use crate::utils::build_stamp::{BuildStamp, generate_smart_stamp_hash};
use crate::utils::exec::command;
use crate::utils::helpers::{
    self, exe, get_clang_cl_resource_dir, libdir, t, unhashed_basename, up_to_date,
};
/// Path where a file containing the link type (dynamic or static) is stored in the LLVM CI tarball.
pub const LLVM_CI_LINK_TYPE_PATH: &str = "link-type.txt";

#[derive(Copy, Clone, PartialEq, Eq)]
pub enum LlvmKind {
    /// The LLVM was built from in-tree sources
    BuiltLocally,
    /// The LLVM was downloaded from the `rust-dev` CI artifact.
    DownloadedFromCi,
    /// The LLVM was provided externally through a `llvm-config` file.
    External,
}

/// Result of building or downloading LLVM artifacts.
#[derive(Clone)]
pub struct LlvmOutput {
    llvm_config: PathBuf,
    link_shared: bool,
    llvm_root_dir: PathBuf,
    kind: LlvmKind,
}

impl LlvmOutput {
    /// Directory containing the built LLVM artifacts.
    /// Contains `bin`/`lib` directories.
    pub fn root_dir(&self) -> &Path {
        &self.llvm_root_dir
    }

    /// Path to LLVM cmake directory.
    pub fn cmake_dir(&self) -> PathBuf {
        self.llvm_root_dir.join("lib").join("cmake").join("llvm")
    }

    /// Should we link dynamically to the built LLVM?
    pub fn link_shared(&self) -> bool {
        self.link_shared
    }

    /// How was the LLVM produced?
    pub fn kind(&self) -> LlvmKind {
        self.kind
    }

    /// Path to the `llvm-config` binary.
    ///
    /// Note that this binary might not be executable on the current host, if LLVM was built for a
    /// different target.
    pub fn llvm_config(&self) -> &Path {
        &self.llvm_config
    }
}

pub struct LlvmBuildInfo {
    stamp: BuildStamp,
    output: LlvmOutput,
}

pub enum LlvmBuildStatus {
    AlreadyBuilt(LlvmOutput),
    ShouldBuild(LlvmBuildInfo),
}

impl LlvmBuildStatus {
    pub fn llvm_output(&self) -> &LlvmOutput {
        match self {
            LlvmBuildStatus::AlreadyBuilt(res) => res,
            LlvmBuildStatus::ShouldBuild(meta) => &meta.output,
        }
    }
}

/// Allows each step to add C/Cxx flags which are only used for a specific cmake invocation.
#[derive(Debug, Clone, Default)]
struct CcFlags {
    /// Additional values for CMAKE_CC_FLAGS, to be added before all other values.
    cflags: OsString,
    /// Additional values for CMAKE_CXX_FLAGS, to be added before all other values.
    cxxflags: OsString,
}

impl CcFlags {
    fn push_all(&mut self, s: impl AsRef<OsStr>) {
        let s = s.as_ref();
        self.cflags.push(" ");
        self.cflags.push(s);
        self.cxxflags.push(" ");
        self.cxxflags.push(s);
    }
}

/// Linker flags to pass to LLVM's CMake invocation.
#[derive(Debug, Clone, Default)]
struct LdFlags {
    /// CMAKE_EXE_LINKER_FLAGS
    exe: OsString,
    /// CMAKE_SHARED_LINKER_FLAGS
    shared: OsString,
    /// CMAKE_MODULE_LINKER_FLAGS
    module: OsString,
}

impl LdFlags {
    fn push_all(&mut self, s: impl AsRef<OsStr>) {
        let s = s.as_ref();
        self.exe.push(" ");
        self.exe.push(s);
        self.shared.push(" ");
        self.shared.push(s);
        self.module.push(" ");
        self.module.push(s);
    }
}

/// Attempt to return prebuilt LLVM output information, either downloaded from CI or through an
/// externally provided LLVM.
///
/// It's used e.g. to avoid busting caches during x.py check -- if we've already built
/// LLVM, it's fine for us to not try to avoid doing so.
///
/// Calling this function should never attempt to checkout the LLVM submodule.
pub fn prebuilt_llvm_output(builder: &Builder<'_>, target: TargetSelection) -> Option<LlvmOutput> {
    // Use an externally provided LLVM, if available
    if let Some(config) = builder.config.target_config.get(&target)
        && let Some(ref s) = config.llvm_config
    {
        // We execute the llvm-config, and we can only do that on the host target
        if target == builder.host_target {
            check_llvm_version(builder, s);
        }
        let llvm_config = s.to_path_buf();
        let mut llvm_root_dir = llvm_config.clone();
        llvm_root_dir.pop();
        llvm_root_dir.pop();

        return Some(LlvmOutput {
            llvm_config,
            link_shared: llvm_link_shared(&builder.config),
            llvm_root_dir,
            kind: LlvmKind::External,
        });
    }

    // If external LLVM is not configured, try to download LLVM from CI, if possible
    let llvm_ci = builder.ensure(LlvmFromCi { target });
    if let Some(llvm) = llvm_ci {
        return Some(llvm.output);
    }

    // If LLVM is not available from CI nor externally, it is still possible that it was already
    // built locally before. In that case we still treat it as prebuilt config.
    match get_locally_built_llvm_build_status(builder, target) {
        LlvmBuildStatus::AlreadyBuilt(output) => Some(output),
        LlvmBuildStatus::ShouldBuild(_) => None,
    }
}

/// This returns whether we've already previously built LLVM.
///
/// This will return the llvm-config if it can get it (but it will not build it
/// if not).
///
/// Note that calling this function *might* checkout the LLVM submodule!
pub fn get_llvm_build_status(builder: &Builder<'_>, target: TargetSelection) -> LlvmBuildStatus {
    if let Some(prebuilt_output) = prebuilt_llvm_output(builder, target) {
        return LlvmBuildStatus::AlreadyBuilt(prebuilt_output);
    }

    // In remaining cases, build it locally
    // If submodules are disabled, this does nothing.
    builder.config.update_submodule("src/llvm-project");

    get_locally_built_llvm_build_status(builder, target)
}

/// Return build status of LLVM, considering only the (possibly) locally built LLVM.
///
/// Calling this function should never attempt to checkout the LLVM submodule.
fn get_locally_built_llvm_build_status(
    builder: &Builder<'_>,
    target: TargetSelection,
) -> LlvmBuildStatus {
    let out_dir = llvm_output_dir(builder, target);

    let res = LlvmOutput {
        llvm_config: out_dir.join("bin").join(exe("llvm-config", target)),
        link_shared: llvm_link_shared(&builder.config),
        llvm_root_dir: out_dir.clone(),
        kind: LlvmKind::BuiltLocally,
    };

    static STAMP_HASH_MEMO: OnceLock<String> = OnceLock::new();
    let smart_stamp_hash = STAMP_HASH_MEMO.get_or_init(|| {
        generate_smart_stamp_hash(
            builder,
            &builder.config.src.join("src/llvm-project"),
            builder.in_tree_llvm_info.sha().unwrap_or_default(),
        )
    });

    let stamp = BuildStamp::new(&out_dir).with_prefix("llvm").add_stamp(smart_stamp_hash);

    if stamp.is_up_to_date() {
        if stamp.stamp().is_empty() {
            builder.info(
                "Could not determine the LLVM submodule commit hash. \
                     Assuming that an LLVM rebuild is not necessary.",
            );
            builder.info(&format!(
                "To force LLVM to rebuild, remove the file `{}`",
                stamp.path().display()
            ));
        }
        return LlvmBuildStatus::AlreadyBuilt(res);
    }

    LlvmBuildStatus::ShouldBuild(LlvmBuildInfo { stamp, output: res })
}

/// Output directory of *locally built* LLVM for the given `target`.
/// Should only be used within this module, when building LLVM (or related tools).
/// Otherwise, you should ensure the `Llvm` step and read its root directory.
fn llvm_output_dir(builder: &Builder<'_>, target: TargetSelection) -> PathBuf {
    builder.config.out.join(target).join("llvm")
}

fn try_download_ci_llvm(builder: &Builder<'_>, target: TargetSelection) -> Option<DownloadedLlvm> {
    match builder.config.llvm_ci_mode {
        LlvmCiMode::BuildLocally => return None,
        LlvmCiMode::Download => {}
        LlvmCiMode::DownloadIfUnchanged => {
            builder.config.update_submodule("src/llvm-project");

            // Check for untracked changes in `src/llvm-project` and other important places.
            let has_changes = builder.config.has_changes_from_upstream(LLVM_INVALIDATION_PATHS);
            if has_changes {
                builder.info("Warning: LLVM will not be downloaded because of local changes");
                return None;
            }
        }
    }

    if !is_ci_llvm_available_for_target(&target, builder.config.llvm_assertions) {
        builder.info(&format!(
            "Warning: LLVM not available on CI for target={target} and assertions={}",
            builder.config.llvm_assertions
        ));
        return None;
    }

    let ci_llvm = builder.config.maybe_download_ci_llvm(target)?;
    let link_shared = if !builder.config.dry_run() {
        let link_type = t!(
            std::fs::read_to_string(ci_llvm.join(LLVM_CI_LINK_TYPE_PATH)),
            format!("LLVM downloaded from CI is missing the following file: {}", ci_llvm.display())
        );
        link_type == "dynamic"
    } else {
        false
    };

    Some(DownloadedLlvm {
        output: LlvmOutput {
            llvm_config: ci_llvm.join("bin").join(exe("llvm-config", target)),
            link_shared,
            llvm_root_dir: ci_llvm,
            kind: LlvmKind::DownloadedFromCi,
        },
    })
}

/// Determine whether llvm should be linked dynamically.
/// **NOTE**: This only contains the value from the config.
/// If you need to figure out the correct value for a specific LLVM instance, use
/// `prebuilt_llvm_config` instead.
///
/// This function is not a method on Config to discourage calling it from outside this module.
fn llvm_link_shared(config: &Config) -> bool {
    // unclear how thought-through this default is, but it maintains compatibility with
    // previous behavior
    config.llvm_link_shared.unwrap_or(false)
}

/// Paths whose changes invalidate LLVM downloads.
pub const LLVM_INVALIDATION_PATHS: &[&str] = &[
    "src/llvm-project",
    "src/bootstrap/download-ci-llvm-stamp",
    // the LLVM shared object file is named `LLVM-<LLVM-version>-rust-{version}-nightly`
    "src/version",
];

/// Detect whether LLVM sources have been modified locally or not.
pub(crate) fn detect_llvm_freshness(config: &Config, is_git: bool) -> PathFreshness {
    assert!(cfg!(not(test)), "unit tests shouldn't care about LLVM freshness");

    if is_git {
        config.check_path_modifications(LLVM_INVALIDATION_PATHS)
    } else if let Some(info) = crate::utils::channel::read_commit_info_file(&config.src) {
        PathFreshness::LastModifiedUpstream { upstream: info.sha.trim().to_owned() }
    } else {
        PathFreshness::MissingUpstream
    }
}

/// Returns whether the CI-found LLVM is currently usable.
///
/// This checks the build triple platform to confirm we're usable at all, and if LLVM
/// with/without assertions is available.
pub(crate) fn is_ci_llvm_available_for_target(
    host_target: &TargetSelection,
    asserts: bool,
) -> bool {
    // This is currently all tier 1 targets and tier 2 targets with host tools
    // (since others may not have CI artifacts)
    // https://doc.rust-lang.org/rustc/platform-support.html#tier-1
    let supported_platforms = [
        // tier 1
        ("aarch64-unknown-linux-gnu", false),
        ("aarch64-apple-darwin", false),
        ("aarch64-pc-windows-msvc", false),
        ("i686-pc-windows-msvc", false),
        ("i686-unknown-linux-gnu", false),
        ("x86_64-unknown-linux-gnu", true),
        ("x86_64-apple-darwin", true),
        ("x86_64-pc-windows-gnu", false),
        ("x86_64-pc-windows-msvc", true),
        // tier 2 with host tools
        ("aarch64-unknown-linux-musl", false),
        ("aarch64-pc-windows-gnullvm", false),
        ("arm-unknown-linux-gnueabi", false),
        ("arm-unknown-linux-gnueabihf", false),
        ("armv7-unknown-linux-gnueabihf", false),
        ("i686-pc-windows-gnu", false),
        ("loongarch64-unknown-linux-gnu", false),
        ("loongarch64-unknown-linux-musl", false),
        ("powerpc-unknown-linux-gnu", false),
        ("powerpc64-unknown-linux-gnu", false),
        ("powerpc64-unknown-linux-musl", false),
        ("powerpc64le-unknown-linux-gnu", false),
        ("powerpc64le-unknown-linux-musl", false),
        ("riscv64gc-unknown-linux-gnu", false),
        ("riscv64gc-unknown-linux-musl", false),
        ("s390x-unknown-linux-gnu", false),
        ("x86_64-pc-windows-gnullvm", false),
        ("x86_64-unknown-freebsd", false),
        ("x86_64-unknown-illumos", false),
        ("x86_64-unknown-linux-musl", false),
        ("x86_64-unknown-netbsd", false),
    ];

    // Check if the host target is available with the requested assertions (true/false),
    supported_platforms.contains(&(&*host_target.triple, asserts))
        // if it is not available for the given `asserts`, check if it is available with assertions (superset).
        || supported_platforms.contains(&(&*host_target.triple, true))
}

#[derive(Clone)]
pub struct DownloadedLlvm {
    pub output: LlvmOutput,
}

/// This step explicitly represents the output of *downloaded* LLVM.
/// The step will provide an output only if all the following is true:
/// - `llvm.download-ci-llvm` is `true` or `if-unchanged`
/// - If the previous value is `if-unchanged`, the local LLVM inputs are not modified
/// - Artifacts for LLVM for the given target (and debug assertions) are available on CI
///
/// There are some places in bootstrap that explicitly want to do something special about the
/// downloaded LLVM, this step serves for them to do it in an explicit way.
/// For all other use-cases, the normal `Llvm` step should be used.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct LlvmFromCi {
    pub target: TargetSelection,
}

impl Step for LlvmFromCi {
    type Output = Option<DownloadedLlvm>;

    fn run(self, builder: &Builder<'_>) -> Self::Output {
        let llvm_ci = try_download_ci_llvm(builder, self.target)?;

        // Sanity check (we execute the llvm-config, so we can only do it on the host target).
        if builder.host_target == self.target {
            check_llvm_version(builder, llvm_ci.output.llvm_config());
        }

        Some(llvm_ci)
    }
}

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct Llvm {
    pub target: TargetSelection,
}

impl CommandLineStep for Llvm {
    type Output = LlvmOutput;

    const IS_HOST: bool = true;

    fn should_run(run: ShouldRun<'_>) -> ShouldRun<'_> {
        run.path("src/llvm-project").path("src/llvm-project/llvm")
    }

    fn make_run(run: RunConfig<'_>) {
        run.builder.ensure(Llvm { target: run.target });
    }

    /// Compile LLVM for `target`.
    fn run(self, builder: &Builder<'_>) -> LlvmOutput {
        let target = self.target;
        let target_native = if self.target.starts_with("riscv") {
            // RISC-V target triples in Rust is not named the same as C compiler target triples.
            // This converts Rust RISC-V target triples to C compiler triples.
            let idx = target.triple.find('-').unwrap();

            format!("riscv{}{}", &target.triple[5..7], &target.triple[idx..])
        } else if self.target.starts_with("powerpc") && self.target.ends_with("freebsd") {
            // FreeBSD 13 had incompatible ABI changes on all PowerPC platforms.
            // Set the version suffix to 13.0 so the correct target details are used.
            format!("{}{}", self.target, "13.0")
        } else {
            target.to_string()
        };

        // If LLVM has already been built or been downloaded through download-ci-llvm, we avoid building it again.
        let LlvmBuildInfo { stamp, output } = match get_llvm_build_status(builder, target) {
            LlvmBuildStatus::AlreadyBuilt(p) => return p,
            LlvmBuildStatus::ShouldBuild(m) => m,
        };

        let link_shared = llvm_link_shared(&builder.config);

        if link_shared && target.is_windows() && !target.is_windows_gnullvm() {
            panic!("shared linking to LLVM is not currently supported on {}", target.triple);
        }

        let _guard = builder.msg_unstaged(Kind::Build, "LLVM", target);
        t!(stamp.remove());
        let _time = helpers::timeit(builder);
        t!(fs::create_dir_all(output.root_dir()));

        // https://llvm.org/docs/CMake.html
        let mut cfg = cmake::Config::new(builder.src.join("src/llvm-project/llvm"));
        let mut ldflags = LdFlags::default();

        let profile = get_llvm_profile(&builder.config);

        // NOTE: remember to also update `bootstrap.example.toml` when changing the
        // defaults!
        let llvm_targets = match &builder.config.llvm_targets {
            Some(s) => s,
            None => {
                "AArch64;AMDGPU;ARM;BPF;Hexagon;LoongArch;MSP430;Mips;NVPTX;PowerPC;RISCV;\
                     Sparc;SystemZ;WebAssembly;X86"
            }
        };

        let llvm_exp_targets = match builder.config.llvm_experimental_targets {
            Some(ref s) => s,
            None => "AVR;M68k;CSKY;Xtensa",
        };

        let assertions = if builder.config.llvm_assertions { "ON" } else { "OFF" };
        let plugins = if builder.config.llvm_plugins { "ON" } else { "OFF" };
        let enable_tests = if builder.config.llvm_tests { "ON" } else { "OFF" };
        let enable_warnings = if builder.config.llvm_enable_warnings { "ON" } else { "OFF" };

        cfg.out_dir(output.root_dir())
            .profile(profile)
            .define("LLVM_ENABLE_ASSERTIONS", assertions)
            .define("LLVM_UNREACHABLE_OPTIMIZE", "OFF")
            .define("LLVM_ENABLE_PLUGINS", plugins)
            .define("LLVM_TARGETS_TO_BUILD", llvm_targets)
            .define("LLVM_EXPERIMENTAL_TARGETS_TO_BUILD", llvm_exp_targets)
            .define("LLVM_INCLUDE_EXAMPLES", "OFF")
            .define("LLVM_INCLUDE_DOCS", "OFF")
            .define("LLVM_INCLUDE_BENCHMARKS", "OFF")
            .define("LLVM_INCLUDE_TESTS", enable_tests)
            .define("LLVM_ENABLE_LIBEDIT", "OFF")
            .define("LLVM_ENABLE_BINDINGS", "OFF")
            .define("LLVM_ENABLE_Z3_SOLVER", "OFF")
            .define("LLVM_PARALLEL_COMPILE_JOBS", builder.jobs().to_string())
            .define("LLVM_TARGET_ARCH", target_native.split('-').next().unwrap())
            .define("LLVM_DEFAULT_TARGET_TRIPLE", target_native)
            .define("LLVM_ENABLE_WARNINGS", enable_warnings);

        // Parts of our test suite rely on the `FileCheck` tool, which is built by default in
        // `build/$TARGET/llvm/build/bin` is but *not* then installed to `build/$TARGET/llvm/bin`.
        // This flag makes sure `FileCheck` is copied in the final binaries directory.
        cfg.define("LLVM_INSTALL_UTILS", "ON");

        if let Some(mode) = builder.config.llvm_pgo.generate_profile.as_ref() {
            cfg.define("LLVM_BUILD_INSTRUMENTED", "IR");
            match mode {
                LlvmPgoGenerationMode::Implicit => {}
                LlvmPgoGenerationMode::Directory(llvm_profile_dir) => {
                    cfg.define("LLVM_PROFILE_DATA_DIR", llvm_profile_dir);
                }
            }
            cfg.define("LLVM_BUILD_RUNTIME", "No");
        }
        if let Some(path) = builder.config.llvm_pgo.use_profile.as_ref() {
            cfg.define("LLVM_PROFDATA_FILE", path);
        }

        // Libraries for ELF section compression and profraw files merging.
        if !target.is_msvc() {
            cfg.define("LLVM_ENABLE_ZLIB", "ON");
        } else {
            cfg.define("LLVM_ENABLE_ZLIB", "OFF");
        }

        // Are we compiling for iOS/tvOS/watchOS/visionOS?
        if target.contains("apple-ios")
            || target.contains("apple-tvos")
            || target.contains("apple-watchos")
            || target.contains("apple-visionos")
        {
            // Prevent cmake from adding -bundle to CFLAGS automatically, which leads to a compiler error because "-bitcode_bundle" also gets added.
            cfg.define("LLVM_ENABLE_PLUGINS", "OFF");
            // Zlib fails to link properly, leading to a compiler error.
            cfg.define("LLVM_ENABLE_ZLIB", "OFF");
        }

        // This setting makes the LLVM tools link to the dynamic LLVM library,
        // which saves both memory during parallel links and overall disk space
        // for the tools. We don't do this on every platform as it doesn't work
        // equally well everywhere.
        //
        // Under normal circumstances, the dylib LINK and BUILD vars below should
        // be set to the same value. See #160597
        let llvm_dylib = if link_shared { "ON" } else { "OFF" };
        cfg.define("LLVM_LINK_LLVM_DYLIB", llvm_dylib);
        cfg.define("LLVM_BUILD_LLVM_DYLIB", llvm_dylib);
        // Keep the pre-LLVM23 behavior for now.
        cfg.define("LLVM_VERSIONED_DYLIB_NAME_ON_DARWIN", "OFF");

        if link_shared {
            // We inform LLVM tools where they can find the LLVM library
            // by adding an rpath entry to the expected parent `lib` directory,
            // e.g. `rust-objcopy` is shipped in `lib/rustlib/<host>/bin`.
            if let Some(rpath) = llvm_lib_rpath(builder, target) {
                ldflags.exe.push(" ");
                ldflags.exe.push(rpath);
            }
        }

        if (target.starts_with("csky")
            || target.starts_with("riscv")
            || target.starts_with("sparc-"))
            && !target.contains("freebsd")
            && !target.contains("openbsd")
            && !target.contains("netbsd")
        {
            // CSKY and RISC-V GCC erroneously requires linking against
            // `libatomic` when using 1-byte and 2-byte C++
            // atomics but the LLVM build system check cannot
            // detect this. Therefore it is set manually here.
            // Some BSD uses Clang as its system compiler and
            // provides no libatomic in its base system so does
            // not want this. 32-bit SPARC requires linking against
            // libatomic as well.
            ldflags.exe.push(" -latomic");
            ldflags.shared.push(" -latomic");
        }

        if target.starts_with("mips") && target.contains("netbsd") {
            // LLVM wants 64-bit atomics, while mipsel is 32-bit only, so needs -latomic
            ldflags.exe.push(" -latomic");
            ldflags.shared.push(" -latomic");
        }

        if target.starts_with("arm64ec") {
            // MSVC linker requires the -machine:arm64ec flag to be passed to
            // know it's linking as Arm64EC (vs Arm64X).
            ldflags.exe.push(" -machine:arm64ec");
            ldflags.shared.push(" -machine:arm64ec");
        }

        // cc-rs deprecated `static_flag`, which used to supply `-static` for musl
        // targets, so pass it here instead.
        if target.contains("musl") && builder.crt_static(target).unwrap_or(true) {
            ldflags.exe.push(" -static");
        }

        if target.is_msvc() {
            cfg.define("CMAKE_MSVC_RUNTIME_LIBRARY", "MultiThreaded");
            cfg.static_crt(true);
        }

        if target.starts_with("i686") {
            cfg.define("LLVM_BUILD_32_BITS", "ON");
        }

        if target.starts_with("x86_64") && target.contains("ohos") {
            cfg.define("LLVM_TOOL_LLVM_RTDYLD_BUILD", "OFF");
        }

        let mut enabled_llvm_projects = Vec::new();

        if helpers::forcing_clang_based_tests() {
            enabled_llvm_projects.push("clang");
        }

        if builder.config.llvm_polly {
            enabled_llvm_projects.push("polly");
        }

        if builder.config.llvm_clang {
            enabled_llvm_projects.push("clang");
        }

        // We want libxml to be disabled.
        // See https://github.com/rust-lang/rust/pull/50104
        cfg.define("LLVM_ENABLE_LIBXML2", "OFF");

        let mut enabled_llvm_runtimes = Vec::new();

        if helpers::forcing_clang_based_tests() {
            enabled_llvm_runtimes.push("compiler-rt");
        }

        if !enabled_llvm_projects.is_empty() {
            enabled_llvm_projects.sort();
            enabled_llvm_projects.dedup();
            cfg.define("LLVM_ENABLE_PROJECTS", enabled_llvm_projects.join(";"));
        }

        if !enabled_llvm_runtimes.is_empty() {
            enabled_llvm_runtimes.sort();
            enabled_llvm_runtimes.dedup();
            cfg.define("LLVM_ENABLE_RUNTIMES", enabled_llvm_runtimes.join(";"));
        }

        if let Some(num_linkers) = builder.config.llvm_link_jobs
            && num_linkers > 0
        {
            cfg.define("LLVM_PARALLEL_LINK_JOBS", num_linkers.to_string());
        }

        // https://llvm.org/docs/HowToCrossCompileLLVM.html
        if !builder.config.is_host_target(target) {
            let llvm_host = builder.ensure(Llvm { target: builder.config.host_target });
            if !builder.config.dry_run() {
                let llvm_bindir = command(llvm_host.llvm_config())
                    .arg("--bindir")
                    .cached()
                    .run_capture_stdout(builder)
                    .stdout();
                let host_bin = Path::new(llvm_bindir.trim());
                cfg.define(
                    "LLVM_TABLEGEN",
                    host_bin.join("llvm-tblgen").with_extension(EXE_EXTENSION),
                );
                // LLVM_NM is required for cross compiling using MSVC
                cfg.define("LLVM_NM", host_bin.join("llvm-nm").with_extension(EXE_EXTENSION));
            }
            cfg.define("LLVM_CONFIG_PATH", llvm_host.llvm_config());
            if builder.config.llvm_clang {
                let build_bin = llvm_host.root_dir().join("bin");
                let clang_tblgen = build_bin.join("clang-tblgen").with_extension(EXE_EXTENSION);
                if !builder.config.dry_run() && !clang_tblgen.exists() {
                    panic!("unable to find {}", clang_tblgen.display());
                }
                cfg.define("CLANG_TABLEGEN", clang_tblgen);
            }
        }

        let llvm_version_suffix = if let Some(ref suffix) = builder.config.llvm_version_suffix {
            // Allow version-suffix="" to not define a version suffix at all.
            if !suffix.is_empty() { Some(suffix.to_string()) } else { None }
        } else if builder.config.channel == "dev" {
            // Changes to a version suffix require a complete rebuild of the LLVM.
            // To avoid rebuilds during a time of version bump, don't include rustc
            // release number on the dev channel.
            Some("-rust-dev".to_string())
        } else {
            Some(format!("-rust-{}-{}", builder.version, builder.config.channel))
        };
        if let Some(ref suffix) = llvm_version_suffix {
            cfg.define("LLVM_VERSION_SUFFIX", suffix);
        }

        configure_cmake(builder, target, &mut cfg, true, ldflags, CcFlags::default(), &[]);
        configure_llvm(builder, target, &mut cfg);

        if builder.config.dry_run() {
            return output;
        }

        cfg.build();

        // Helper to find the name of LLVM's shared library on darwin and linux.
        let find_llvm_lib_name = |extension| {
            let llvm_config = if target == builder.host_target {
                output.llvm_config().to_path_buf()
            } else {
                builder.ensure(Llvm { target: builder.host_target }).llvm_config().to_path_buf()
            };

            let major = get_llvm_version_major(builder, &llvm_config);
            match &llvm_version_suffix {
                Some(version_suffix) => format!("libLLVM-{major}{version_suffix}.{extension}"),
                None => format!("libLLVM-{major}.{extension}"),
            }
        };

        // When building LLVM with LLVM_LINK_LLVM_DYLIB for macOS, an unversioned
        // libLLVM.dylib will be built. However, llvm-config will still look
        // for a versioned path like libLLVM-14.dylib. Manually create a symbolic
        // link to make llvm-config happy.
        if link_shared && target.contains("apple-darwin") {
            let lib_name = find_llvm_lib_name("dylib");
            let lib_llvm = output.root_dir().join("build").join("lib").join(lib_name);
            if !lib_llvm.exists() {
                t!(builder.symlink_file("libLLVM.dylib", &lib_llvm));
            }
        }

        // When building LLVM as a shared library on linux, it can contain unexpected debuginfo:
        // some can come from the C++ standard library. Unless we're explicitly requesting LLVM to
        // be built with debuginfo, strip it away after the fact, to make dist artifacts smaller.
        if link_shared && builder.config.llvm_optimize && !builder.config.llvm_release_debuginfo {
            // Find the name of the LLVM shared library that we just built.
            let lib_name = find_llvm_lib_name("so");

            // If the shared library exists in LLVM's `/build/lib/` or `/lib/` folders, strip its
            // debuginfo.
            crate::core::build_steps::compile::strip_debug(
                builder,
                target,
                &output.root_dir().join("lib").join(&lib_name),
            );
            crate::core::build_steps::compile::strip_debug(
                builder,
                target,
                &output.root_dir().join("build").join("lib").join(&lib_name),
            );
        }

        t!(stamp.write());

        output
    }

    fn metadata(&self) -> Option<StepMetadata> {
        Some(StepMetadata::build("llvm", self.target))
    }
}

/// This has to be called with the **host** llvm-config!
pub fn get_llvm_version(builder: &Builder<'_>, llvm_config: &Path) -> String {
    command(llvm_config)
        .arg("--version")
        .cached()
        .run_capture_stdout(builder)
        .stdout()
        .trim()
        .to_owned()
}

/// This has to be called with the **host** llvm-config!
pub fn get_llvm_version_major(builder: &Builder<'_>, llvm_config: &Path) -> u8 {
    let version = get_llvm_version(builder, llvm_config);
    let major_str = version.split_once('.').expect("Failed to parse LLVM version").0;
    major_str.parse().unwrap()
}

fn get_llvm_profile(config: &Config) -> &'static str {
    match (config.llvm_optimize, config.llvm_release_debuginfo) {
        (false, _) => "Debug",
        (true, false) => "Release",
        (true, true) => "RelWithDebInfo",
    }
}

fn check_llvm_version(builder: &Builder<'_>, llvm_config: &Path) {
    if builder.config.dry_run() {
        return;
    }

    let version = get_llvm_version(builder, llvm_config);
    let mut parts = version.split('.').take(2).filter_map(|s| s.parse::<u32>().ok());
    if let (Some(major), Some(_minor)) = (parts.next(), parts.next())
        && major >= 22
    {
        return;
    }
    panic!("\n\nbad LLVM version: {version}, need >=22\n\n")
}

/// C/C++ debug info remap flags for LLVM build.
///
/// The remap is observable when LLVM is compiled with debug info,
/// for example, with `llvm.release-debuginfo = true`.
fn debuginfo_map_cflags(builder: &Builder<'_>, target: TargetSelection) -> Vec<String> {
    if !builder.config.rust_remap_debuginfo {
        return Vec::new();
    }

    let mut flags = Vec::new();
    let map = format!("{}=/rustc/llvm", builder.src.display());
    let cc = builder.cc_tool(target);
    if cc.is_like_clang() || cc.is_like_gnu() {
        flags.push(format!("-fdebug-prefix-map={map}"));
    } else if cc.is_like_clang_cl() {
        flags.push("-Xclang".into());
        flags.push(format!("-fdebug-prefix-map={map}"));
    }
    flags
}

/// Tries to reuse a locally built LLD as a linker.
/// If it is not available, uses a global LLD from PATH.
fn try_link_with_in_tree_lld(
    builder: &Builder<'_>,
    target: TargetSelection,
    llvm_output: &LlvmOutput,
    cfg: &mut cmake::Config,
    ldflags: &mut LdFlags,
) {
    // Apple has its own ld64 linker, so don't use LLD on Darwin.
    if target.contains("apple") {
        return;
    }

    if builder.config.llvm_use_linker.is_some() || !builder.config.lld_enabled || target.is_msvc() {
        // Logic derived from `configure_llvm`
        // ThinLTO is only available when building with LLVM, enabling LLD is required.
        if builder.config.llvm_thin_lto {
            ldflags.push_all("-fuse-ld=lld");
        }
        return;
    }

    let lld_bin = builder.ensure(Lld { target }).join("bin");
    // Quote the path to LLD to prevent it from splitting if it contains a space
    ldflags.push_all(format!("'-B{}' -fuse-ld=lld", lld_bin.display()));

    if llvm_output.link_shared() {
        // LLD in this case needs the LLVM lib, so tell where to look for it.
        let mut dylib_path = helpers::dylib_path();
        dylib_path.insert(0, llvm_output.root_dir().join("lib"));
        cfg.env(helpers::dylib_path_var(), t!(env::join_paths(&dylib_path)));
    }
}

fn configure_cmake(
    builder: &Builder<'_>,
    target: TargetSelection,
    cfg: &mut cmake::Config,
    use_compiler_launcher: bool,
    mut ldflags: LdFlags,
    ccflags: CcFlags,
    suppressed_compiler_flag_prefixes: &[&str],
) {
    // Do not print installation messages for up-to-date files.
    // LLVM and LLD builds can produce a lot of those and hit CI limits on log size.
    cfg.define("CMAKE_INSTALL_MESSAGE", "LAZY");

    if builder.config.quiet {
        // Only log errors and warnings from `cmake`.
        cfg.define("CMAKE_MESSAGE_LOG_LEVEL", "WARNING");

        // If we're configuring llvm to build with `ninja`, we can suppress output from it with
        // `--quiet`. Otherwise don't add anything since we don't know which build system is going
        // to use.
        if builder.ninja() {
            cfg.build_arg("--quiet");
        }
    }

    // Do not allow the user's value of DESTDIR to influence where
    // LLVM will install itself. LLVM must always be installed in our
    // own build directories.
    cfg.env("DESTDIR", "");

    if builder.ninja() {
        cfg.generator("Ninja");
    }
    cfg.target(&target.triple).host(&builder.config.host_target.triple);

    if !builder.config.is_host_target(target) {
        cfg.define("CMAKE_CROSSCOMPILING", "True");

        // NOTE: Ideally, we wouldn't have to do this, and `cmake-rs` would just handle it for us.
        // But it currently determines this based on the `CARGO_CFG_TARGET_OS` environment variable,
        // which isn't set when compiling outside `build.rs` (like bootstrap is).
        //
        // So for now, we define `CMAKE_SYSTEM_NAME` ourselves, to panicking in `cmake-rs`.
        if target.contains("netbsd") {
            cfg.define("CMAKE_SYSTEM_NAME", "NetBSD");
        } else if target.contains("dragonfly") {
            cfg.define("CMAKE_SYSTEM_NAME", "DragonFly");
        } else if target.contains("openbsd") {
            cfg.define("CMAKE_SYSTEM_NAME", "OpenBSD");
        } else if target.contains("freebsd") {
            cfg.define("CMAKE_SYSTEM_NAME", "FreeBSD");
        } else if target.is_windows() {
            cfg.define("CMAKE_SYSTEM_NAME", "Windows");
        } else if target.contains("haiku") {
            cfg.define("CMAKE_SYSTEM_NAME", "Haiku");
        } else if target.contains("solaris") || target.contains("illumos") {
            cfg.define("CMAKE_SYSTEM_NAME", "SunOS");
        } else if target.contains("linux") {
            cfg.define("CMAKE_SYSTEM_NAME", "Linux");
        } else if target.contains("darwin") {
            // macOS
            cfg.define("CMAKE_SYSTEM_NAME", "Darwin");
        } else if target.contains("ios") {
            cfg.define("CMAKE_SYSTEM_NAME", "iOS");
        } else if target.contains("tvos") {
            cfg.define("CMAKE_SYSTEM_NAME", "tvOS");
        } else if target.contains("visionos") {
            cfg.define("CMAKE_SYSTEM_NAME", "visionOS");
        } else if target.contains("watchos") {
            cfg.define("CMAKE_SYSTEM_NAME", "watchOS");
        } else if target.contains("none") {
            // "none" should be the last branch
            cfg.define("CMAKE_SYSTEM_NAME", "Generic");
        } else {
            builder.info(&format!(
                "could not determine CMAKE_SYSTEM_NAME from the target `{target}`, build may fail",
            ));
            // Fallback, set `CMAKE_SYSTEM_NAME` anyhow to avoid the logic `cmake-rs` tries, and
            // to avoid CMAKE_SYSTEM_NAME being inferred from the host.
            cfg.define("CMAKE_SYSTEM_NAME", "Generic");
        }

        // When cross-compiling we should also set CMAKE_SYSTEM_VERSION, but in
        // that case like CMake we cannot easily determine system version either.
        //
        // Since, the LLVM itself makes rather limited use of version checks in
        // CMakeFiles (and then only in tests), and so far no issues have been
        // reported, the system version is currently left unset.

        if target.contains("apple") {
            if !target.contains("darwin") {
                // FIXME(madsmtm): compiler-rt's CMake setup is kinda weird, it seems like they do
                // version testing etc. for macOS (i.e. Darwin), even while building for iOS?
                //
                // So for now we set it to "Darwin" on all Apple platforms.
                cfg.define("CMAKE_SYSTEM_NAME", "Darwin");

                // These two defines prevent CMake from automatically trying to add a MacOSX sysroot, which leads to a compiler error.
                cfg.define("CMAKE_OSX_SYSROOT", "/");
                cfg.define("CMAKE_OSX_DEPLOYMENT_TARGET", "");
            }

            // Make sure that CMake does not build universal binaries on macOS.
            // Explicitly specify the one single target architecture.
            if target.starts_with("aarch64") {
                // macOS uses a different name for building arm64
                cfg.define("CMAKE_OSX_ARCHITECTURES", "arm64");
            } else if target.starts_with("i686") {
                // macOS uses a different name for building i386
                cfg.define("CMAKE_OSX_ARCHITECTURES", "i386");
            } else {
                cfg.define("CMAKE_OSX_ARCHITECTURES", target.triple.split('-').next().unwrap());
            }
        }
    }

    let sanitize_cc = |cc: &Path| {
        if target.is_msvc() {
            OsString::from(cc.to_str().unwrap().replace('\\', "/"))
        } else {
            cc.as_os_str().to_owned()
        }
    };

    // MSVC with CMake uses msbuild by default which doesn't respect these
    // vars that we'd otherwise configure. In that case we just skip this
    // entirely.
    if target.is_msvc() && !builder.ninja() {
        return;
    }

    let (cc, cxx) = match builder.config.llvm_clang_cl {
        Some(ref cl) => (cl.into(), cl.into()),
        None => (builder.cc(target), builder.cxx(target).unwrap()),
    };

    // If ccache is configured we inform the build a little differently how
    // to invoke ccache while also invoking our compilers.
    if use_compiler_launcher && let Some(ref ccache) = builder.config.ccache {
        cfg.define("CMAKE_C_COMPILER_LAUNCHER", ccache)
            .define("CMAKE_CXX_COMPILER_LAUNCHER", ccache);
        // LLVM started using PreCompiledHeaders (PCH) to improve build times. In the default
        // configuration, ccache won't cache pch, which makes it a lot less effective. We follow
        // the ccache docs and LLVM's default to allow using pch and ccache together.
        if builder.cxx_tool(target).is_like_clang() && env::var_os("CCACHE_SLOPPINESS").is_none() {
            cfg.env("CCACHE_SLOPPINESS", "pch_defines,time_macros");
        }
        // FIXME(LLVM 24): Once our LLVM submodule version is 24, we can consider using
        // `LLVM_CCACHE_BUILD` instead of tuning ccache ourselves.
        if env::var_os("CCACHE_DEPEND").is_none() && env::var_os("CCACHE_NODEPEND").is_none() {
            cfg.env("CCACHE_DEPEND", "1");
        }
    }
    cfg.define("CMAKE_C_COMPILER", sanitize_cc(&cc))
        .define("CMAKE_CXX_COMPILER", sanitize_cc(&cxx))
        .define("CMAKE_ASM_COMPILER", sanitize_cc(&cc));

    // If we are running under a FIFO jobserver, we should not pass -j to CMake; otherwise it
    // overrides the jobserver settings and can lead to oversubscription.
    let has_modern_jobserver = env::var("MAKEFLAGS")
        .map(|flags| flags.contains("--jobserver-auth=fifo:"))
        .unwrap_or(false);

    if !has_modern_jobserver {
        cfg.build_arg("-j").build_arg(builder.jobs().to_string());
    }
    let mut cflags = ccflags.cflags.clone();
    // FIXME(madsmtm): Allow `cmake-rs` to select flags by itself by passing
    // our flags via `.cflag`/`.cxxflag` instead.
    //
    // Needs `suppressed_compiler_flag_prefixes` to be gone, and hence
    // https://github.com/llvm/llvm-project/issues/88780 to be fixed.
    for flag in builder
        .cc_handled_cflags(target, CLang::C)
        .into_iter()
        .chain(builder.cc_unhandled_cflags(target, CLang::C))
        .chain(debuginfo_map_cflags(builder, target))
        .filter(|flag| !suppressed_compiler_flag_prefixes.iter().any(|p| flag.starts_with(p)))
    {
        cflags.push(" ");
        cflags.push(flag);
    }
    if let Some(ref s) = builder.config.llvm_cflags {
        cflags.push(" ");
        cflags.push(s);
    }
    if target.contains("ohos") {
        cflags.push(" -D_LINUX_SYSINFO_H");
    }
    if builder.config.llvm_clang_cl.is_some() {
        cflags.push(format!(" --target={target}"));
    }
    cfg.define("CMAKE_C_FLAGS", cflags);
    let mut cxxflags = ccflags.cxxflags.clone();
    for flag in builder
        .cc_handled_cflags(target, CLang::Cxx)
        .into_iter()
        .chain(builder.cc_unhandled_cflags(target, CLang::Cxx))
        .chain(debuginfo_map_cflags(builder, target))
        .filter(|flag| {
            !suppressed_compiler_flag_prefixes
                .iter()
                .any(|suppressed_prefix| flag.starts_with(suppressed_prefix))
        })
    {
        cxxflags.push(" ");
        cxxflags.push(flag);
    }
    if let Some(ref s) = builder.config.llvm_cxxflags {
        cxxflags.push(" ");
        cxxflags.push(s);
    }
    if target.contains("ohos") {
        cxxflags.push(" -D_LINUX_SYSINFO_H");
    }
    if builder.config.llvm_clang_cl.is_some() {
        cxxflags.push(format!(" --target={target}"));
    }

    cfg.define("CMAKE_CXX_FLAGS", cxxflags);
    if let Some(ar) = builder.ar(target)
        && ar.is_absolute()
    {
        // LLVM build breaks if `CMAKE_AR` is a relative path, for some reason it
        // tries to resolve this path in the LLVM build directory.
        cfg.define("CMAKE_AR", sanitize_cc(&ar));
    }

    if let Some(ranlib) = builder.ranlib(target)
        && ranlib.is_absolute()
    {
        // LLVM build breaks if `CMAKE_RANLIB` is a relative path, for some reason it
        // tries to resolve this path in the LLVM build directory.
        cfg.define("CMAKE_RANLIB", sanitize_cc(&ranlib));
    }

    if let Some(ref flags) = builder.config.llvm_ldflags {
        ldflags.push_all(flags);
    }

    if let Some(flags) = get_var("LDFLAGS", &builder.config.host_target.triple, &target.triple) {
        ldflags.push_all(&flags);
    }

    // For distribution we want the LLVM tools to be *statically* linked to libstdc++.
    // We also do this if the user explicitly requested static libstdc++.
    if builder.config.llvm_static_stdcpp
        && !target.is_msvc()
        && !target.contains("netbsd")
        && !target.contains("solaris")
    {
        if target.contains("apple") || target.is_windows() {
            ldflags.push_all("-static-libstdc++");
        } else {
            ldflags.push_all("-Wl,-Bsymbolic -static-libstdc++");
        }
    }

    cfg.define("CMAKE_SHARED_LINKER_FLAGS", &ldflags.shared);
    cfg.define("CMAKE_MODULE_LINKER_FLAGS", &ldflags.module);
    cfg.define("CMAKE_EXE_LINKER_FLAGS", &ldflags.exe);

    if env::var_os("SCCACHE_ERROR_LOG").is_some() {
        cfg.env("RUSTC_LOG", "sccache=warn");
    }
}

fn configure_llvm(builder: &Builder<'_>, target: TargetSelection, cfg: &mut cmake::Config) {
    // ThinLTO is only available when building with LLVM, enabling LLD is required.
    // Apple's linker ld64 supports ThinLTO out of the box though, so don't use LLD on Darwin.
    if builder.config.llvm_thin_lto {
        cfg.define("LLVM_ENABLE_LTO", "Thin");
        if !target.contains("apple") {
            cfg.define("LLVM_ENABLE_LLD", "ON");
        }
    }

    // Libraries for ELF section compression.
    if builder.config.llvm_libzstd {
        cfg.define("LLVM_ENABLE_ZSTD", "FORCE_ON");
        cfg.define("LLVM_USE_STATIC_ZSTD", "TRUE");
    } else {
        cfg.define("LLVM_ENABLE_ZSTD", "OFF");
    }

    if let Some(ref linker) = builder.config.llvm_use_linker {
        cfg.define("LLVM_USE_LINKER", linker);
    }

    if builder.config.llvm_allow_old_toolchain {
        cfg.define("LLVM_TEMPORARILY_ALLOW_OLD_TOOLCHAIN", "YES");
    }

    for (key, val) in &builder.config.llvm_build_config {
        cfg.define(key, val);
    }
}

// Adapted from https://github.com/alexcrichton/cc-rs/blob/fba7feded71ee4f63cfe885673ead6d7b4f2f454/src/lib.rs#L2347-L2365
fn get_var(var_base: &str, host: &str, target: &str) -> Option<OsString> {
    let kind = if host == target { "HOST" } else { "TARGET" };
    let target_u = target.replace('-', "_");
    env::var_os(format!("{var_base}_{target}"))
        .or_else(|| env::var_os(format!("{var_base}_{target_u}")))
        .or_else(|| env::var_os(format!("{kind}_{var_base}")))
        .or_else(|| env::var_os(var_base))
}

/// Generate a RPATH entry for a binary that will link to LLVM (libLLVM.so) dynamically.
/// This will make it possible to execute the binary outside Rustup, so that it can still find the libLLVM.so file.
fn llvm_lib_rpath(builder: &Builder<'_>, target: TargetSelection) -> Option<&'static str> {
    if builder.config.rpath_enabled(target) && helpers::use_host_linker(target) {
        // Be careful when changing this path, we need to ensure it's quoted or escaped:
        // `$ORIGIN` would otherwise be expanded when the `LdFlags` are passed verbatim to
        // cmake.
        if target.contains("linux") {
            return Some("-Wl,-rpath,'$ORIGIN/../../../'");
        }
        if target.contains("apple-darwin") {
            return Some("-Wl,-rpath,'@loader_path/../../../'");
        }
    }
    None
}

#[derive(Clone)]
pub struct BuiltRustOffload {
    /// Path to the rust offload dylib
    offload: PathBuf,
}

impl BuiltRustOffload {
    pub fn rust_offload_path(&self) -> PathBuf {
        self.offload.clone()
    }

    pub fn rust_offload_filename(&self) -> String {
        self.offload.file_name().unwrap().to_str().unwrap().to_owned()
    }
}

#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq)]
pub struct RustOffload {
    pub target: TargetSelection,
}

impl CommandLineStep for RustOffload {
    type Output = BuiltRustOffload;
    const IS_HOST: bool = true;

    fn should_run(run: ShouldRun<'_>) -> ShouldRun<'_> {
        run.alias("rust-offload")
    }

    fn make_run(run: RunConfig<'_>) {
        run.builder.ensure(RustOffload { target: run.target });
    }

    fn run(self, builder: &Builder<'_>) -> Self::Output {
        if builder.config.dry_run() {
            return BuiltRustOffload {
                offload: builder.config.tempdir().join("rust-offload-dry-run"),
            };
        }

        let target = self.target;
        if !target.contains("linux") {
            builder.info(&format!("WARNING: host target {target} not supported by Offload"));
        }

        let llvm_output = builder.ensure(Llvm { target });

        let out_dir = builder.out.join(self.target.triple).join("rust-offload");

        let llvm_version_major = get_llvm_version_major(builder, &builder.host_llvm_config());
        let lib_ext = std::env::consts::DLL_EXTENSION;
        let lib_rust_offload = format!("libRustOffload-{llvm_version_major}");
        let build_dir = out_dir.join(libdir(target));
        let dylib = build_dir.join(&lib_rust_offload).with_extension(lib_ext);

        let mut cfg =
            cmake::Config::new(builder.src.join("compiler/rustc_llvm/llvm-wrapper/offload/"));

        let mut ldflags = LdFlags::default();
        try_link_with_in_tree_lld(builder, target, &llvm_output, &mut cfg, &mut ldflags);

        configure_cmake(builder, target, &mut cfg, true, ldflags, CcFlags::default(), &[]);

        let profile = get_llvm_profile(&builder.config);

        cfg.out_dir(&out_dir).profile(profile).define("LLVM_DIR", llvm_output.cmake_dir());

        cfg.build();

        if !dylib.exists() {
            eprintln!(
                "`{lib_rust_offload}` not found in `{}`. Either the build has failed or RustOffload was built with a wrong version of LLVM",
                build_dir.display()
            );
            helpers::exit_process(1);
        }

        BuiltRustOffload { offload: dylib }
    }
}

#[derive(Clone)]
pub struct BuiltOmpOffload {
    /// Path to the omp and offload dylibs.
    offload: Vec<PathBuf>,
    /// Directory the dylibs were installed into.
    lib_dir: PathBuf,
}

impl BuiltOmpOffload {
    pub fn lib_dir(&self) -> &Path {
        &self.lib_dir
    }

    pub fn artifact_paths_with_symlink_targets(&self) -> Vec<PathBuf> {
        let mut paths = self.offload.clone();

        for path in &self.offload {
            let mut current = path.clone();

            while t!(fs::symlink_metadata(&current)).file_type().is_symlink() {
                let target = t!(fs::read_link(&current));
                current = current.parent().unwrap().join(target);

                if paths.contains(&current) {
                    break;
                }

                paths.push(current.clone());
            }
        }

        paths
    }
}

// FIXME(offload): In an ideal world, we would just enable the offload runtime in our previous LLVM
// build step. For now, we still depend on the openmp runtime since we use some of it's API, so we
// build both. However, when building those runtimes as part of the LLVM step, then LLVM's cmake
// implicitly assumes that Clang has also been build and will try to use it. In the Rust CI, we
// don't always build clang (due to compile times), but instead use a slightly older external clang.
// LLVM tries to remove this build dependency of offload/openmp on Clang for LLVM-22, so in the
// future we might be able to integrate this step into the LLVM step. For now, we instead introduce
// a Clang_DIR bootstrap option, which allows us tell CMake to use an external clang for these two
// runtimes. This external clang will try to use it's own (older) include dirs when building our
// in-tree LLVM submodule, which will cause build failures. To prevent those, we now also
// explicitly set our include dirs.
#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq)]
pub struct OmpOffload {
    pub target: TargetSelection,
}

impl CommandLineStep for OmpOffload {
    type Output = BuiltOmpOffload;
    const IS_HOST: bool = true;

    fn should_run(run: ShouldRun<'_>) -> ShouldRun<'_> {
        run.path("src/llvm-project/offload")
    }

    fn make_run(run: RunConfig<'_>) {
        run.builder.ensure(OmpOffload { target: run.target });
    }

    /// Compile OpenMP offload runtimes for `target`.
    #[allow(unused)]
    fn run(self, builder: &Builder<'_>) -> Self::Output {
        if builder.config.dry_run() {
            let dry_run = builder.config.tempdir().join("llvm-offload-dry-run");
            return BuiltOmpOffload { offload: vec![dry_run.clone()], lib_dir: dry_run };
        }
        let target = self.target;

        let llvm_output = builder.ensure(Llvm { target });

        let out_dir = builder.out.join(self.target.triple).join("offload");

        let lib_ext = std::env::consts::DLL_EXTENSION;
        let files = vec![
            out_dir.join("lib").join("libLLVMOffload").with_extension(lib_ext),
            out_dir.join("lib").join("libomp").with_extension(lib_ext),
            out_dir.join("lib").join("libomptarget").with_extension(lib_ext),
        ];

        // Offload/OpenMP are just subfolders of LLVM, so we can use the LLVM sha.
        static STAMP_HASH_MEMO: OnceLock<String> = OnceLock::new();
        let smart_stamp_hash = STAMP_HASH_MEMO.get_or_init(|| {
            generate_smart_stamp_hash(
                builder,
                &builder.config.src.join("src/llvm-project/offload"),
                builder.in_tree_llvm_info.sha().unwrap_or_default(),
            )
        });
        let stamp = BuildStamp::new(&out_dir).with_prefix("offload").add_stamp(smart_stamp_hash);

        trace!("checking build stamp to see if we need to rebuild offload/openmp artifacts");
        if stamp.is_up_to_date() {
            trace!(?out_dir, "offload/openmp build artifacts are up to date");
            if stamp.stamp().is_empty() {
                builder.info(
                    "Could not determine the Offload submodule commit hash. \
                     Assuming that an Offload rebuild is not necessary.",
                );
                builder.info(&format!(
                    "To force Offload/OpenMP to rebuild, remove the file `{}`",
                    stamp.path().display()
                ));
            }
            return BuiltOmpOffload { offload: files, lib_dir: out_dir.join("lib") };
        }

        trace!(?target, "(re)building offload/openmp artifacts");
        builder.info(&format!("Building OpenMP/Offload for {target}"));
        t!(stamp.remove());
        let _time = helpers::timeit(builder);
        t!(fs::create_dir_all(&out_dir));

        builder.config.update_submodule("src/llvm-project");

        let offload_clang_dir = if !builder.config.llvm_clang {
            // We must have an external clang to use.
            builder.sess.config.offload_clang_dir.clone()
        } else {
            // No need to specify it, since we use the in-tree clang
            None
        };

        // We currently build libompdevice by accident. It includes bitcode for our amd/nvptx
        // targets, and only the latest clang compiler can build those. We could stop building those
        // to fix this requirement, but we plan on instead building libc-for-gpu very soon, which
        // will have the same clang requirement, so we wouldn't save much. There are two ways in
        // which we can find a suitable clang. Either a user enabled the llvm.clang, in which case
        // we built our own clang based on the llvm submodule first, this always works. The
        // alternative is that the user sets the offload_clang_dir path, in which case they hopefully point
        // to a suitable clang, otherwise the build will fail.
        let clang_bin_dir = offload_clang_bin_dir(builder, target, &llvm_output);
        let clang = clang_bin_dir.join(exe("clang", target));
        let clangxx = clang_bin_dir.join(exe("clang++", target));

        // This was encountered when using gcc 13 to build the llvm submodule on a server, where no
        // clang was available. We first built clang along with llvm, and then switched over to use
        // the newly built clang to build the offload runtimes. Since we switched compiler, we have
        // to make sure that we're still using the same libstdc++ we used before. Without this
        // change, clang picked up a system libstdc++ from a different gcc and failed.
        let cxx_lib_dir = builder.cxx(target).ok().and_then(|cxx| {
            let stdout = command(&cxx)
                .arg("-print-file-name=libstdc++.so")
                .cached()
                .run_capture_stdout(builder)
                .stdout();
            let libstdcxx = PathBuf::from(stdout.trim());
            if !libstdcxx.is_absolute() {
                return None;
            }
            libstdcxx.parent().map(Path::to_path_buf)
        });

        let mut cfg = cmake::Config::new(builder.src.join("src/llvm-project/runtimes/"));

        // If we use an external clang as opposed to building our own llvm_clang, than that clang will
        // come with it's own set of default include directories, which are based on a potentially older
        // LLVM. This can cause issues, so we overwrite it to include headers based on our
        // `src/llvm-project` submodule instead.
        let mut cflags = CcFlags::default();
        if !builder.config.llvm_clang {
            let base = llvm_output.root_dir().join("include");
            let inc_dir = base.display();
            cflags.push_all(format!(" -I {inc_dir}"));
        }

        let mut ldflags = LdFlags::default();
        try_link_with_in_tree_lld(builder, target, &llvm_output, &mut cfg, &mut ldflags);

        if let Some(dir) = &cxx_lib_dir {
            ldflags.push_all(format!("-L{}", dir.display()));
        }

        if llvm_output.link_shared() {
            // We inform libomptarget.so where it can find LLVM's libraries
            // by adding an rpath entry to the expected parent `lib` directory.
            if let Some(rpath) = llvm_lib_rpath(builder, target) {
                ldflags.push_all(rpath);
            }
        }

        configure_cmake(builder, target, &mut cfg, true, ldflags, cflags, &[]);

        cfg.define("CMAKE_C_COMPILER", &clang)
            .define("CMAKE_CXX_COMPILER", &clangxx)
            .define("CMAKE_ASM_COMPILER", &clang);

        // Re-use the same flags as llvm to control the level of debug information
        // generated for offload.
        let profile = get_llvm_profile(&builder.config);
        trace!(?profile);

        // FIXME(offload): Once we move from OMP to Offload (Ol) APIs, we should drop the openmp
        // runtime to simplify our build. So far, these are still under development.
        cfg.out_dir(&out_dir)
            .profile(profile)
            .define("LLVM_ENABLE_ASSERTIONS", "ON")
            .define("LLVM_INCLUDE_TESTS", "OFF")
            .define("OFFLOAD_INCLUDE_TESTS", "OFF")
            .define("LLVM_ROOT", llvm_output.root_dir().join("build"))
            .define("LLVM_DIR", llvm_output.cmake_dir())
            .define("LLVM_DEFAULT_TARGET_TRIPLE", &*target.triple);
        if let Some(p) = offload_clang_dir {
            cfg.define("Clang_DIR", p);
        }

        // The offload library provides functionality which only makes sense on the host.
        cfg.define("LLVM_ENABLE_RUNTIMES", "openmp;offload");

        cfg.build();

        t!(stamp.write());

        for p in &files {
            // At this point, `out_dir` should contain the built <offload-filename>.<dylib-ext>
            // files.
            if !p.exists() {
                eprintln!(
                    "`{p:?}` not found in `{}`. Either the build has failed or Offload was built with a wrong version of LLVM",
                    out_dir.display()
                );
                helpers::exit_process(1);
            }
        }
        BuiltOmpOffload { offload: files, lib_dir: out_dir.join("lib") }
    }
}

fn offload_clang_cmake_dir(builder: &Builder<'_>) -> Option<PathBuf> {
    if !builder.config.llvm_clang {
        // We must have an external clang to use.
        builder.config.offload_clang_dir.clone()
    } else {
        // No need to specify it, since we use the in-tree clang
        None
    }
}

fn offload_clang_bin_dir(
    builder: &Builder<'_>,
    target: TargetSelection,
    llvm_output: &LlvmOutput,
) -> PathBuf {
    let clang_bin_dir = if builder.config.llvm_clang {
        llvm_output.llvm_config().parent().map(Path::to_path_buf)
    } else {
        // We expect the following (default) structure of the offload_clang_dir:
        // <prefix>/lib/cmake/clang, with a ClangConfig.cmake inside.
        // The clang binary is located in <prefix>/bin, so we go up three levels to find it.
        // This hardcodes the ClangConfig.cmake logic, which isn't great, so we filter for the
        // binary and error if we can't find it (presumably because LLVM build layout changed?).
        builder
            .config
            .offload_clang_dir
            .as_deref()
            .and_then(|dir| dir.ancestors().nth(3))
            .map(|prefix| prefix.join("bin"))
    }
    .filter(|dir| dir.join(exe("clang", target)).exists());

    let Some(clang_bin_dir) = clang_bin_dir else {
        eprintln!(
            "Building Offload requires a clang binary. Please either set `llvm.offload-clang-dir` or enable `llvm.clang` to build it."
        );
        helpers::exit_process(1);
    };
    clang_bin_dir
}

// FIXME(offload): add intel-spirv target once there is a rustc target for it.
pub const GPU_TARGETS: &[&str] = &["amdgcn-amd-amdhsa", "nvptx64-nvidia-cuda"];

#[derive(Clone)]
pub struct BuiltGpuLibc {
    libs: Vec<PathBuf>,
}

impl BuiltGpuLibc {
    pub fn paths(&self) -> &[PathBuf] {
        &self.libs
    }
}

/// LLVM's libc for GPU support should allow us to run more std code on GPUs. We currently only
/// build and distribute it to allow experimenting, but have not wired it up by default yet.
/// Building it is slightly tricky: it produces bitcode during bootstrap, which we will then use
/// when compiling user crates. Therefore our Clang/LLVM major version used during bootstrap must
/// not be newer than the major version of the LLVM used by rustc or we might fail compilation due
/// to unrecognized bitcode. This works out for CI and generally most cases where we build from
/// source, but it means it could fail with an external Clang.
///
/// It produces 3 files per GPU target: libc.a, libm.a and crt1.o. These are installed into the
/// `lib` subdirectory of the output. Our current targets are NVIDIA and AMD, we expect to add
/// Intel later.
#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq)]
pub struct GpuLibc {
    pub target: TargetSelection,
    pub gpu_target: &'static str,
}

impl CommandLineStep for GpuLibc {
    type Output = BuiltGpuLibc;
    const IS_HOST: bool = true;

    fn should_run(run: ShouldRun<'_>) -> ShouldRun<'_> {
        run.alias("gpu-libc")
    }

    fn make_run(run: RunConfig<'_>) {
        for &gpu_target in GPU_TARGETS {
            run.builder.ensure(GpuLibc { target: run.target, gpu_target });
        }
    }

    fn run(self, builder: &Builder<'_>) -> Self::Output {
        let target = self.target;
        let gpu_target = self.gpu_target;

        let out_dir = builder.offload_out(target).join(gpu_target);
        let lib_dir = out_dir.join("lib");
        let files = vec![lib_dir.join("libc.a"), lib_dir.join("libm.a"), lib_dir.join("crt1.o")];

        if builder.config.dry_run() {
            return BuiltGpuLibc { libs: files };
        }

        let llvm_output = builder.ensure(Llvm { target });

        static STAMP_HASH_MEMO: OnceLock<String> = OnceLock::new();
        let smart_stamp_hash = STAMP_HASH_MEMO.get_or_init(|| {
            generate_smart_stamp_hash(
                builder,
                &builder.config.src.join("src/llvm-project/libc"),
                builder.in_tree_llvm_info.sha().unwrap_or_default(),
            )
        });
        let stamp = BuildStamp::new(&out_dir).with_prefix("gpu-libc").add_stamp(smart_stamp_hash);

        trace!("checking build stamp to see if we need to rebuild the gpu libc");
        if stamp.is_up_to_date() {
            trace!(?out_dir, "gpu libc build artifacts are up to date");
            return BuiltGpuLibc { libs: files };
        }

        trace!(?target, ?gpu_target, "(re)building the gpu libc");
        let _guard = builder.msg_unstaged(Kind::Build, "gpu-libc", target);
        t!(stamp.remove());
        let _time = helpers::timeit(builder);
        t!(fs::create_dir_all(&out_dir));

        builder.config.update_submodule("src/llvm-project");

        let clang_bin_dir = offload_clang_bin_dir(builder, target, &llvm_output);
        let clang = clang_bin_dir.join(exe("clang", target));
        let clangxx = clang_bin_dir.join(exe("clang++", target));

        let mut program_dirs = vec![clang_bin_dir.clone()];
        if !clang_bin_dir.join(exe("ld.lld", target)).exists() {
            program_dirs.push(builder.ensure(Lld { target }).join("bin"));
        }
        let program_flags =
            program_dirs.iter().map(|d| format!("-B{}", d.display())).collect::<Vec<_>>().join(" ");

        let mut cfg = cmake::Config::new(builder.src.join("src/llvm-project/runtimes/"));

        configure_cmake(
            builder,
            target,
            &mut cfg,
            true,
            LdFlags::default(),
            CcFlags::default(),
            &[],
        );

        let profile = get_llvm_profile(&builder.config);
        trace!(?profile);

        let llvm_version_major = get_llvm_version_major(builder, llvm_output.llvm_config());

        if llvm_output.link_shared() {
            let mut dylib_path = vec![llvm_output.root_dir().join("lib")];
            dylib_path.extend(helpers::dylib_path());
            cfg.env(helpers::dylib_path_var(), t!(env::join_paths(dylib_path)));
        }

        cfg.out_dir(&out_dir)
            .profile(profile)
            .define("LLVM_ENABLE_RUNTIMES", "libc")
            .define("LLVM_LIBC_FULL_BUILD", "ON")
            .define("LLVM_DEFAULT_TARGET_TRIPLE", gpu_target)
            .define("LLVM_RUNTIMES_TARGET", gpu_target)
            .define("LLVM_ENABLE_ASSERTIONS", "ON")
            .define("LLVM_INCLUDE_TESTS", "OFF")
            .define("LLVM_ROOT", llvm_output.root_dir().join("build"))
            .define("LLVM_DIR", llvm_output.cmake_dir())
            // FIXME(LLVM24): libc generates an invalid namespace name from the Rust version number.
            // Reported in https://github.com/llvm/llvm-project/issues/253566,
            // with a fix in LLVM 24, so we should remove the next line after updating.
            .define("LIBC_NAMESPACE", format!("__llvm_libc_{llvm_version_major}"))
            .define("CMAKE_C_COMPILER", &clang)
            .define("CMAKE_CXX_COMPILER", &clangxx)
            // We already require a suitable clang to build this step. Every working toolchain
            // should build ar/ranlib along with clang, so we just directly specify them, to avoid
            // relying on a (potentially incompatible) host ar/ranlib.
            .define("CMAKE_AR", clang_bin_dir.join(exe("llvm-ar", target)))
            .define("CMAKE_RANLIB", clang_bin_dir.join(exe("llvm-ranlib", target)))
            .define("CMAKE_C_COMPILER_TARGET", gpu_target)
            .define("CMAKE_CXX_COMPILER_TARGET", gpu_target)
            .define("CMAKE_C_COMPILER_WORKS", "ON")
            .define("CMAKE_CXX_COMPILER_WORKS", "ON")
            .define("CMAKE_ASM_COMPILER_WORKS", "ON")
            .define("CMAKE_C_FLAGS", &program_flags)
            .define("CMAKE_CXX_FLAGS", &program_flags);

        if let Some(p) = offload_clang_cmake_dir(builder) {
            cfg.define("Clang_DIR", p);
        }

        cfg.build();

        for p in &files {
            if !p.exists() {
                eprintln!("Failed to build libc-for-gpu file: {p:?}, {}", out_dir.display());
                helpers::exit_process(1);
            }
        }

        t!(stamp.write());

        BuiltGpuLibc { libs: files }
    }
}

#[derive(Clone)]
pub struct BuiltEnzyme {
    /// Path to the libEnzyme dylib.
    enzyme: PathBuf,
}

impl BuiltEnzyme {
    pub fn enzyme_path(&self) -> PathBuf {
        self.enzyme.clone()
    }
    pub fn enzyme_filename(&self) -> String {
        self.enzyme.file_name().unwrap().to_str().unwrap().to_owned()
    }
}

#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq)]
pub struct Enzyme {
    pub target: TargetSelection,
}

impl CommandLineStep for Enzyme {
    type Output = BuiltEnzyme;
    const IS_HOST: bool = true;

    fn should_run(run: ShouldRun<'_>) -> ShouldRun<'_> {
        run.path("src/tools/enzyme/enzyme")
    }

    fn make_run(run: RunConfig<'_>) {
        run.builder.ensure(Enzyme { target: run.target });
    }

    /// Compile Enzyme for `target`.
    fn run(self, builder: &Builder<'_>) -> Self::Output {
        builder.require_submodule(
            "src/tools/enzyme",
            Some("The Enzyme sources are required for autodiff."),
        );
        let target = self.target;

        if builder.config.dry_run() {
            return BuiltEnzyme { enzyme: builder.config.tempdir().join("enzyme-dryrun") };
        }

        let llvm_output = builder.ensure(Llvm { target });

        // Enzyme links against LLVM. If we update the LLVM submodule libLLVM might get a new
        // version number, in which case Enzyme will now fail to find LLVM. By including the LLVM
        // hash into the Enzyme hash we force a rebuild of Enzyme when updating LLVM.
        let enzyme_hash_input = builder.in_tree_llvm_info.sha().unwrap_or_default().to_owned()
            + builder.enzyme_info.sha().unwrap_or_default();

        static STAMP_HASH_MEMO: OnceLock<String> = OnceLock::new();
        let smart_stamp_hash = STAMP_HASH_MEMO.get_or_init(|| {
            generate_smart_stamp_hash(
                builder,
                &builder.config.src.join("src/tools/enzyme"),
                &enzyme_hash_input,
            )
        });

        let out_dir = builder.out.join(self.target.triple).join("enzyme");
        let stamp = BuildStamp::new(&out_dir).with_prefix("enzyme").add_stamp(smart_stamp_hash);

        let llvm_version_major = llvm::get_llvm_version_major(builder, &builder.host_llvm_config());
        let lib_ext = std::env::consts::DLL_EXTENSION;
        let libenzyme = format!("libEnzyme-{llvm_version_major}");
        let build_dir = out_dir.join(libdir(target));
        let dylib = build_dir.join(&libenzyme).with_extension(lib_ext);

        trace!("checking build stamp to see if we need to rebuild enzyme artifacts");
        if stamp.is_up_to_date() {
            trace!(?out_dir, "enzyme build artifacts are up to date");
            if stamp.stamp().is_empty() {
                builder.info(
                    "Could not determine the Enzyme submodule commit hash. \
                     Assuming that an Enzyme rebuild is not necessary.",
                );
                builder.info(&format!(
                    "To force Enzyme to rebuild, remove the file `{}`",
                    stamp.path().display()
                ));
            }
            return BuiltEnzyme { enzyme: dylib };
        }

        let llvm_cmake_dir = llvm_output.cmake_dir();
        if !builder.config.dry_run() && !llvm_cmake_dir.is_dir() {
            builder.info(&format!(
                "WARNING: {:?} does not exist, Enzyme build will likely fail",
                llvm_cmake_dir
            ));
        }

        trace!(?target, "(re)building enzyme artifacts");
        builder.info(&format!("Building Enzyme for {target}"));
        t!(stamp.remove());
        let _time = helpers::timeit(builder);
        t!(fs::create_dir_all(&out_dir));

        let mut cfg = cmake::Config::new(builder.src.join("src/tools/enzyme/enzyme/"));
        // Enzyme devs maintain upstream compatibility, but only fix deprecations when they are about
        // to turn into a hard error. As such, Enzyme generates various warnings which could make it
        // hard to spot more relevant issues.
        let mut cflags = CcFlags::default();
        cflags.push_all("-Wno-deprecated");

        // Logic copied from `configure_llvm`
        // ThinLTO is only available when building with LLVM, enabling LLD is required.
        // Apple's linker ld64 supports ThinLTO out of the box though, so don't use LLD on Darwin.
        let mut ldflags = LdFlags::default();
        if builder.config.llvm_thin_lto && !target.contains("apple") {
            ldflags.push_all("-fuse-ld=lld");
        }

        configure_cmake(builder, target, &mut cfg, true, ldflags, cflags, &[]);

        // Re-use the same flags as llvm to control the level of debug information
        // generated by Enzyme.
        // FIXME(ZuseZ4): Find a nicer way to use Enzyme Debug builds.
        let profile = get_llvm_profile(&builder.config);
        trace!(?profile);

        cfg.out_dir(&out_dir)
            .profile(profile)
            .define("LLVM_ENABLE_ASSERTIONS", "ON")
            .define("ENZYME_EXTERNAL_SHARED_LIB", "ON")
            .define("ENZYME_BC_LOADER", "OFF")
            .define("LLVM_DIR", llvm_cmake_dir);

        cfg.build();

        // At this point, `out_dir` should contain the built libEnzyme-<LLVM-version>.<dylib-ext>
        // file.
        if !dylib.exists() {
            eprintln!(
                "`{libenzyme}` not found in `{}`. Either the build has failed or Enzyme was built with a wrong version of LLVM",
                build_dir.display()
            );
            helpers::exit_process(1);
        }

        t!(stamp.write());
        BuiltEnzyme { enzyme: dylib }
    }
}

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct Lld {
    pub target: TargetSelection,
}

impl CommandLineStep for Lld {
    type Output = PathBuf;
    const IS_HOST: bool = true;

    fn should_run(run: ShouldRun<'_>) -> ShouldRun<'_> {
        run.path("src/llvm-project/lld")
    }

    fn make_run(run: RunConfig<'_>) {
        run.builder.ensure(Lld { target: run.target });
    }

    /// Compile LLD for `target`.
    fn run(self, builder: &Builder<'_>) -> PathBuf {
        if builder.config.dry_run() {
            return PathBuf::from("lld-out-dir-test-gen");
        }
        let target = self.target;

        let llvm_output = builder.ensure(Llvm { target });

        // The `dist` step packages LLD next to LLVM's binaries for download-ci-llvm. The root path
        // we usually expect here is `./build/$triple/ci-llvm/`, with the binaries in its `bin`
        // subfolder. We check if that's the case, and if LLD's binary already exists there next to
        // `llvm-config`: if so, we can use it instead of building LLVM/LLD from source.
        if matches!(llvm_output.kind, LlvmKind::DownloadedFromCi) {
            let bin_dir = llvm_output.root_dir().join("bin");
            let lld_path = bin_dir.join(exe("lld", target));
            if lld_path.exists() {
                // The following steps copying `lld` as `rust-lld` to the sysroot, expect it in the
                // `bin` subfolder of this step's out dir.
                return bin_dir.parent().unwrap().to_path_buf();
            }
        }

        let out_dir = builder.out.join(target).join("lld");

        static STAMP_HASH_MEMO: OnceLock<String> = OnceLock::new();
        let smart_stamp_hash = STAMP_HASH_MEMO.get_or_init(|| {
            generate_smart_stamp_hash(
                builder,
                &builder.config.src.join("src/llvm-project"),
                builder.in_tree_llvm_info.sha().unwrap_or_default(),
            )
        });

        let lld_stamp = BuildStamp::new(&out_dir).with_prefix("lld").add_stamp(smart_stamp_hash);
        if lld_stamp.is_up_to_date() {
            return out_dir;
        }

        let _guard = builder.msg_unstaged(Kind::Build, "LLD", target);
        let _time = helpers::timeit(builder);
        t!(fs::create_dir_all(&out_dir));

        let mut cfg = cmake::Config::new(builder.src.join("src/llvm-project/lld"));
        let mut ldflags = LdFlags::default();

        // When building LLD as part of a build with instrumentation on windows, for example
        // when doing PGO on CI, cmake or clang-cl don't automatically link clang's
        // profiler runtime in. In that case, we need to manually ask cmake to do it, to avoid
        // linking errors, much like LLVM's cmake setup does in that situation.
        if builder.config.llvm_pgo.generate_profile.is_some()
            && target.is_msvc()
            && let Some(clang_cl_path) = builder.config.llvm_clang_cl.as_ref()
        {
            // Find clang's runtime library directory and push that as a search path to the
            // cmake linker flags.
            let clang_rt_dir = get_clang_cl_resource_dir(builder, clang_cl_path);
            ldflags.push_all(format!("/libpath:{}", clang_rt_dir.display()));
        }

        // LLD is built as an LLVM tool, but is distributed outside of the `llvm-tools` component,
        // which impacts where it expects to find LLVM's shared library. This causes #80703.
        //
        // LLD is distributed at "$root/lib/rustlib/$host/bin/rust-lld", but the `libLLVM-*.so` it
        // needs is distributed at "$root/lib". The default rpath of "$ORIGIN/../lib" points at the
        // lib path for LLVM tools, not the one for rust binaries.
        //
        // (The `llvm-tools` component copies the .so there for the other tools, and with that
        // component installed, one can successfully invoke `rust-lld` directly without rustup's
        // `LD_LIBRARY_PATH` overrides)
        //
        if llvm_output.link_shared() {
            // So we inform LLD where it can find LLVM's libraries by adding an rpath entry to the
            // expected parent `lib` directory.
            if let Some(rpath) = llvm_lib_rpath(builder, target) {
                ldflags.push_all(rpath);
            }
        }

        configure_cmake(builder, target, &mut cfg, true, ldflags, CcFlags::default(), &[]);
        configure_llvm(builder, target, &mut cfg);

        // Re-use the same flags as llvm to control the level of debug information
        // generated for lld.
        let profile = get_llvm_profile(&builder.config);

        cfg.out_dir(&out_dir)
            .profile(profile)
            .define("LLVM_CMAKE_DIR", llvm_output.cmake_dir())
            .define("LLVM_INCLUDE_TESTS", "OFF");

        if !builder.config.is_host_target(target) {
            // Use the host llvm-tblgen binary.
            cfg.define(
                "LLVM_TABLEGEN_EXE",
                builder
                    .host_llvm_config()
                    .with_file_name("llvm-tblgen")
                    .with_extension(EXE_EXTENSION),
            );
        }

        cfg.build();

        t!(lld_stamp.write());
        out_dir
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Sanitizers {
    pub target: TargetSelection,
}

impl CommandLineStep for Sanitizers {
    type Output = Vec<SanitizerRuntime>;

    fn should_run(run: ShouldRun<'_>) -> ShouldRun<'_> {
        run.alias("sanitizers")
    }

    fn make_run(run: RunConfig<'_>) {
        run.builder.ensure(Sanitizers { target: run.target });
    }

    /// Builds sanitizer runtime libraries.
    fn run(self, builder: &Builder<'_>) -> Self::Output {
        let out_dir = builder.native_dir(self.target).join("sanitizers");
        let runtimes = supported_sanitizers(&out_dir, self.target, &builder.config.channel);

        if builder.config.dry_run() || runtimes.is_empty() {
            return runtimes;
        }

        builder.require_submodule("src/llvm-project", None);
        let compiler_rt_dir = builder.src.join("src/llvm-project/compiler-rt");

        let llvm_host = builder.ensure(Llvm { target: builder.config.host_target });

        static STAMP_HASH_MEMO: OnceLock<String> = OnceLock::new();
        let smart_stamp_hash = STAMP_HASH_MEMO.get_or_init(|| {
            generate_smart_stamp_hash(
                builder,
                &builder.config.src.join("src/llvm-project/compiler-rt"),
                builder.in_tree_llvm_info.sha().unwrap_or_default(),
            )
        });

        let stamp = BuildStamp::new(&out_dir).with_prefix("sanitizers").add_stamp(smart_stamp_hash);

        if stamp.is_up_to_date() {
            if stamp.stamp().is_empty() {
                builder.info(&format!(
                    "Rebuild sanitizers by removing the file `{}`",
                    stamp.path().display()
                ));
            }

            return runtimes;
        }

        let _guard = builder.msg_unstaged(Kind::Build, "sanitizers", self.target);
        t!(stamp.remove());
        let _time = helpers::timeit(builder);

        let mut cfg = cmake::Config::new(&compiler_rt_dir);
        cfg.profile("Release");
        cfg.define("CMAKE_C_COMPILER_TARGET", self.target.triple);
        cfg.define("COMPILER_RT_BUILD_BUILTINS", "OFF");
        cfg.define("COMPILER_RT_BUILD_CRT", "OFF");
        cfg.define("COMPILER_RT_BUILD_LIBFUZZER", "OFF");
        cfg.define("COMPILER_RT_BUILD_PROFILE", "OFF");
        cfg.define("COMPILER_RT_BUILD_SANITIZERS", "ON");
        cfg.define("COMPILER_RT_BUILD_XRAY", "OFF");
        cfg.define("COMPILER_RT_DEFAULT_TARGET_ONLY", "ON");
        cfg.define("COMPILER_RT_USE_LIBCXX", "OFF");
        cfg.define("LLVM_CONFIG_PATH", llvm_host.llvm_config());

        if self.target.contains("ohos") {
            cfg.define("COMPILER_RT_USE_BUILTINS_LIBRARY", "ON");
        }

        // On Darwin targets the sanitizer runtimes are build as universal binaries.
        // Unfortunately sccache currently lacks support to build them successfully.
        // Disable compiler launcher on Darwin targets to avoid potential issues.
        let use_compiler_launcher = !self.target.contains("apple-darwin");
        // Since v1.0.86, the cc crate adds -mmacosx-version-min to the default
        // flags on MacOS. A long-standing bug in the CMake rules for compiler-rt
        // causes architecture detection to be skipped when this flag is present,
        // and compilation fails. https://github.com/llvm/llvm-project/issues/88780
        let suppressed_compiler_flag_prefixes: &[&str] =
            if self.target.contains("apple-darwin") { &["-mmacosx-version-min="] } else { &[] };
        configure_cmake(
            builder,
            self.target,
            &mut cfg,
            use_compiler_launcher,
            LdFlags::default(),
            CcFlags::default(),
            suppressed_compiler_flag_prefixes,
        );

        t!(fs::create_dir_all(&out_dir));
        cfg.out_dir(out_dir);

        for runtime in &runtimes {
            cfg.build_target(&runtime.cmake_target);
            cfg.build();
        }
        t!(stamp.write());

        runtimes
    }
}

#[derive(Clone, Debug)]
pub struct SanitizerRuntime {
    /// CMake target used to build the runtime.
    pub cmake_target: String,
    /// Path to the built runtime library.
    pub path: PathBuf,
    /// Library filename that will be used rustc.
    pub name: String,
}

/// Returns sanitizers available on a given target.
fn supported_sanitizers(
    out_dir: &Path,
    target: TargetSelection,
    channel: &str,
) -> Vec<SanitizerRuntime> {
    let darwin_libs = |os: &str, components: &[&str]| -> Vec<SanitizerRuntime> {
        components
            .iter()
            .map(move |c| {
                let cmake_c = if *c == "ubsan" { "ubsan_standalone" } else { *c };
                SanitizerRuntime {
                    cmake_target: format!("clang_rt.{cmake_c}_{os}_dynamic"),
                    path: out_dir
                        .join(format!("build/lib/darwin/libclang_rt.{cmake_c}_{os}_dynamic.dylib")),
                    name: format!("librustc-{channel}_rt.{c}.dylib"),
                }
            })
            .collect()
    };

    let common_libs = |os: &str, arch: &str, components: &[&str]| -> Vec<SanitizerRuntime> {
        components
            .iter()
            .map(move |c| {
                let cmake_c = if *c == "ubsan" { "ubsan_standalone" } else { *c };
                SanitizerRuntime {
                    cmake_target: format!("clang_rt.{cmake_c}-{arch}"),
                    path: out_dir.join(format!("build/lib/{os}/libclang_rt.{cmake_c}-{arch}.a")),
                    name: format!("librustc-{channel}_rt.{c}.a"),
                }
            })
            .collect()
    };

    match &*target.triple {
        "aarch64-apple-darwin" => darwin_libs("osx", &["asan", "lsan", "tsan", "rtsan"]),
        "aarch64-apple-ios" => darwin_libs("ios", &["asan", "tsan", "rtsan"]),
        "aarch64-apple-ios-sim" => darwin_libs("iossim", &["asan", "tsan", "rtsan"]),
        "aarch64-apple-ios-macabi" => darwin_libs("osx", &["asan", "lsan", "tsan"]),
        "aarch64-unknown-fuchsia" => common_libs("fuchsia", "aarch64", &["asan"]),
        "aarch64-unknown-linux-gnu" => common_libs(
            "linux",
            "aarch64",
            &["asan", "lsan", "msan", "tsan", "hwasan", "rtsan", "ubsan", "ubsan_minimal"],
        ),
        "aarch64-unknown-linux-ohos" => {
            common_libs("linux", "aarch64", &["asan", "lsan", "msan", "tsan", "hwasan"])
        }
        "loongarch64-unknown-linux-gnu" | "loongarch64-unknown-linux-musl" => {
            common_libs("linux", "loongarch64", &["asan", "lsan", "msan", "tsan"])
        }
        "x86_64-apple-darwin" => darwin_libs("osx", &["asan", "lsan", "tsan", "rtsan"]),
        "x86_64-unknown-fuchsia" => common_libs("fuchsia", "x86_64", &["asan"]),
        "x86_64-apple-ios" => darwin_libs("iossim", &["asan", "tsan"]),
        "x86_64-apple-ios-macabi" => darwin_libs("osx", &["asan", "lsan", "tsan"]),
        "x86_64-unknown-freebsd" => common_libs("freebsd", "x86_64", &["asan", "msan", "tsan"]),
        "x86_64-unknown-netbsd" => {
            common_libs("netbsd", "x86_64", &["asan", "lsan", "msan", "tsan"])
        }
        "x86_64-unknown-illumos" => common_libs("illumos", "x86_64", &["asan"]),
        "x86_64-pc-solaris" => common_libs("solaris", "x86_64", &["asan"]),
        "x86_64-unknown-linux-gnu" => common_libs(
            "linux",
            "x86_64",
            &[
                "asan",
                "dfsan",
                "lsan",
                "msan",
                "safestack",
                "tsan",
                "rtsan",
                "ubsan",
                "ubsan_minimal",
            ],
        ),
        "x86_64-unknown-linux-gnuasan" => common_libs("linux", "x86_64", &["asan"]),
        "x86_64-unknown-linux-gnumsan" => common_libs("linux", "x86_64", &["msan"]),
        "x86_64-unknown-linux-gnutsan" => common_libs("linux", "x86_64", &["tsan"]),
        "x86_64-unknown-linux-musl" => {
            common_libs("linux", "x86_64", &["asan", "lsan", "msan", "tsan"])
        }
        "s390x-unknown-linux-gnu" => {
            common_libs("linux", "s390x", &["asan", "lsan", "msan", "tsan"])
        }
        "s390x-unknown-linux-musl" => {
            common_libs("linux", "s390x", &["asan", "lsan", "msan", "tsan"])
        }
        "x86_64-unknown-linux-ohos" => {
            common_libs("linux", "x86_64", &["asan", "lsan", "msan", "tsan"])
        }
        _ => Vec::new(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CrtBeginEnd {
    pub target: TargetSelection,
}

impl CommandLineStep for CrtBeginEnd {
    type Output = PathBuf;

    fn should_run(run: ShouldRun<'_>) -> ShouldRun<'_> {
        run.path("src/llvm-project/compiler-rt/lib/crt")
    }

    fn make_run(run: RunConfig<'_>) {
        if run.target.needs_crt_begin_end() {
            run.builder.ensure(CrtBeginEnd { target: run.target });
        }
    }

    /// Build crtbegin.o/crtend.o for musl target.
    fn run(self, builder: &Builder<'_>) -> Self::Output {
        builder.require_submodule(
            "src/llvm-project",
            Some("The LLVM sources are required for the CRT from `compiler-rt`."),
        );

        let out_dir = builder.native_dir(self.target).join("crt");

        if builder.config.dry_run() {
            return out_dir;
        }

        let crtbegin_src = builder.src.join("src/llvm-project/compiler-rt/lib/builtins/crtbegin.c");
        let crtend_src = builder.src.join("src/llvm-project/compiler-rt/lib/builtins/crtend.c");
        if up_to_date(&crtbegin_src, &out_dir.join("crtbeginS.o"))
            && up_to_date(&crtend_src, &out_dir.join("crtendS.o"))
        {
            return out_dir;
        }

        let _guard = builder.msg_unstaged(Kind::Build, "crtbegin.o and crtend.o", self.target);
        t!(fs::create_dir_all(&out_dir));

        let mut cfg = cc::Build::new();

        if let Some(ar) = builder.ar(self.target) {
            cfg.archiver(ar);
        }
        cfg.compiler(builder.cc(self.target));
        cfg.cargo_metadata(false)
            .out_dir(&out_dir)
            .target(&self.target.triple)
            .host(&builder.config.host_target.triple)
            .warnings(false)
            .debug(false)
            .opt_level(3)
            .file(crtbegin_src)
            .file(crtend_src);

        // Those flags are defined in src/llvm-project/compiler-rt/lib/builtins/CMakeLists.txt
        // Currently only consumer of those objects is musl, which use .init_array/.fini_array
        // instead of .ctors/.dtors
        cfg.flag("-std=c11")
            .define("CRT_HAS_INITFINI_ARRAY", None)
            .define("EH_USE_FRAME_REGISTRY", None);

        let objs = cfg.compile_intermediates();
        assert_eq!(objs.len(), 2);
        for obj in objs {
            let base_name = unhashed_basename(&obj);
            assert!(base_name == "crtbegin" || base_name == "crtend");
            t!(fs::copy(&obj, out_dir.join(format!("{base_name}S.o"))));
            t!(fs::rename(&obj, out_dir.join(format!("{base_name}.o"))));
        }

        out_dir
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Libunwind {
    pub target: TargetSelection,
}

impl CommandLineStep for Libunwind {
    type Output = PathBuf;

    fn should_run(run: ShouldRun<'_>) -> ShouldRun<'_> {
        run.path("src/llvm-project/libunwind")
    }

    fn make_run(run: RunConfig<'_>) {
        run.builder.ensure(Libunwind { target: run.target });
    }

    /// Build libunwind.a
    fn run(self, builder: &Builder<'_>) -> Self::Output {
        builder.require_submodule(
            "src/llvm-project",
            Some("The LLVM sources are required for libunwind."),
        );

        if builder.config.dry_run() {
            return PathBuf::new();
        }

        let out_dir = builder.native_dir(self.target).join("libunwind");
        let root = builder.src.join("src/llvm-project/libunwind");

        if up_to_date(&root, &out_dir.join("libunwind.a")) {
            return out_dir;
        }

        let _guard = builder.msg_unstaged(Kind::Build, "libunwind.a", self.target);
        t!(fs::create_dir_all(&out_dir));

        let mut cc_cfg = cc::Build::new();
        let mut cpp_cfg = cc::Build::new();

        cpp_cfg.cpp(true);
        cpp_cfg.cpp_set_stdlib(None);
        cpp_cfg.flag("-nostdinc++");
        cpp_cfg.flag("-fno-exceptions");
        cpp_cfg.flag("-fno-rtti");
        cpp_cfg.flag_if_supported("-fvisibility-global-new-delete-hidden");

        for cfg in [&mut cc_cfg, &mut cpp_cfg].iter_mut() {
            if let Some(ar) = builder.ar(self.target) {
                cfg.archiver(ar);
            }
            cfg.target(&self.target.triple);
            cfg.host(&builder.config.host_target.triple);
            cfg.warnings(false);
            cfg.debug(false);
            // get_compiler() need set opt_level first.
            cfg.opt_level(3);
            cfg.flag("-fstrict-aliasing");
            cfg.flag("-funwind-tables");
            cfg.flag("-fvisibility=hidden");
            cfg.define("_LIBUNWIND_DISABLE_VISIBILITY_ANNOTATIONS", None);
            cfg.define("_LIBUNWIND_IS_NATIVE_ONLY", "1");
            cfg.include(root.join("include"));
            cfg.cargo_metadata(false);
            cfg.out_dir(&out_dir);

            if self.target.contains("x86_64-fortanix-unknown-sgx") {
                cfg.flag("-fno-stack-protector");
                cfg.flag("-ffreestanding");
                cfg.flag("-fexceptions");

                // easiest way to undefine since no API available in cc::Build to undefine
                cfg.flag("-U_FORTIFY_SOURCE");
                cfg.define("_FORTIFY_SOURCE", "0");
                cfg.define("RUST_SGX", "1");
                cfg.define("__NO_STRING_INLINES", None);
                cfg.define("__NO_MATH_INLINES", None);
                cfg.define("_LIBUNWIND_IS_BAREMETAL", None);
                cfg.define("NDEBUG", None);
            }
            if self.target.is_windows() {
                cfg.define("_LIBUNWIND_HIDE_SYMBOLS", "1");
            }
        }

        cc_cfg.compiler(builder.cc(self.target));
        if let Ok(cxx) = builder.cxx(self.target) {
            cpp_cfg.compiler(cxx);
        } else {
            cc_cfg.compiler(builder.cc(self.target));
        }

        // Don't set this for clang
        // By default, Clang builds C code in GNU C17 mode.
        // By default, Clang builds C++ code according to the C++98 standard,
        // with many C++11 features accepted as extensions.
        if cc_cfg.get_compiler().is_like_gnu() {
            cc_cfg.flag("-std=c99");
        }
        if cpp_cfg.get_compiler().is_like_gnu() {
            cpp_cfg.flag("-std=c++11");
        }

        if self.target.contains("x86_64-fortanix-unknown-sgx") || self.target.contains("musl") {
            // use the same GCC C compiler command to compile C++ code so we do not need to setup the
            // C++ compiler env variables on the builders.
            // Don't set this for clang++, as clang++ is able to compile this without libc++.
            if cpp_cfg.get_compiler().is_like_gnu() {
                cpp_cfg.cpp(false);
                cpp_cfg.compiler(builder.cc(self.target));
            }
        }

        let mut c_sources = vec![
            "Unwind-sjlj.c",
            "UnwindLevel1-gcc-ext.c",
            "UnwindLevel1.c",
            "UnwindRegistersRestore.S",
            "UnwindRegistersSave.S",
        ];

        let cpp_sources = vec!["Unwind-EHABI.cpp", "Unwind-seh.cpp", "libunwind.cpp"];
        let cpp_len = cpp_sources.len();

        if self.target.contains("x86_64-fortanix-unknown-sgx") {
            c_sources.push("UnwindRustSgx.c");
        }

        for src in c_sources {
            cc_cfg.file(root.join("src").join(src).canonicalize().unwrap());
        }

        for src in &cpp_sources {
            cpp_cfg.file(root.join("src").join(src).canonicalize().unwrap());
        }

        cpp_cfg.compile("unwind-cpp");

        // FIXME: https://github.com/alexcrichton/cc-rs/issues/545#issuecomment-679242845
        let mut count = 0;
        let mut files = fs::read_dir(&out_dir)
            .unwrap()
            .map(|entry| entry.unwrap().path().canonicalize().unwrap())
            .collect::<Vec<_>>();
        files.sort();
        for file in files {
            if file.is_file() && file.extension() == Some(OsStr::new("o")) {
                // Object file name without the hash prefix is "Unwind-EHABI", "Unwind-seh" or "libunwind".
                let base_name = unhashed_basename(&file);
                if cpp_sources.iter().any(|f| *base_name == f[..f.len() - 4]) {
                    cc_cfg.object(&file);
                    count += 1;
                }
            }
        }
        assert_eq!(cpp_len, count, "Can't get object files from {out_dir:?}");

        cc_cfg.compile("unwind");
        out_dir
    }
}

/// Returns the path to `FileCheck` LLVM binary for the specified target.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FileCheck {
    pub target: TargetSelection,
}

impl Step for FileCheck {
    type Output = PathBuf;

    fn run(self, builder: &Builder<'_>) -> Self::Output {
        let target_config = builder.config.target_config.get(&self.target);

        // The target configured filecheck, prefer it
        if let Some(s) = target_config.and_then(|c| c.llvm_filecheck.as_ref()) {
            return s.clone();
        };

        // There is a LLVM config set, take filecheck from it
        if let Some(llvm_config) = target_config.and_then(|c| c.llvm_config.as_ref()) {
            // We can only execute llvm-config if we're on the same host target
            return if builder.is_host_target(self.target) {
                let llvm_bindir =
                    command(llvm_config).arg("--bindir").run_capture_stdout(builder).stdout();
                let filecheck = Path::new(llvm_bindir.trim()).join(exe("FileCheck", self.target));

                if filecheck.exists() {
                    filecheck
                } else {
                    // On Fedora the system LLVM installs FileCheck in the
                    // llvm subdirectory of the libdir.
                    let llvm_libdir =
                        command(llvm_config).arg("--libdir").run_capture_stdout(builder).stdout();
                    let lib_filecheck = Path::new(llvm_libdir.trim())
                        .join("llvm")
                        .join(exe("FileCheck", self.target));
                    if lib_filecheck.exists() {
                        lib_filecheck
                    } else {
                        // Return the most normal file name, even though
                        // it doesn't exist, so that any error message
                        // refers to that.
                        filecheck
                    }
                }
            } else {
                // In other cases, just guess that Filecheck is available in the same directory
                // as the llvm-config
                llvm_config.parent().unwrap().join(exe("FileCheck", self.target))
            };
        }
        // Here we take the filecheck from LLVM directly
        let llvm_output = builder.ensure(Llvm { target: self.target });
        llvm_output.root_dir().join("bin").join(exe("FileCheck", self.target))
    }
}

/// Result of building TPDE artifacts.
///
/// Currently only tpde-plugin.so is consumed elsewhere.
#[derive(Clone)]
pub struct TpdeOutput {
    tpde_root_dir: PathBuf,
    tpde_plugin_path: PathBuf,
}

impl TpdeOutput {
    /// Path to tpde-plugin.so
    pub fn plugin_path(&self) -> &Path {
        &self.tpde_plugin_path
    }
}

pub struct TpdeBuildInfo {
    stamp: BuildStamp,
    output: TpdeOutput,
}

pub enum TpdeBuildStatus {
    AlreadyBuilt(TpdeOutput),
    ShouldBuild(TpdeBuildInfo),
}

/// Return build status of TPDE, considering only the locally built TPDE.
///
/// Calling this function should never attempt to checkout the TPDE submodule.
fn get_locally_built_tpde_build_status(
    builder: &Builder<'_>,
    target: TargetSelection,
) -> TpdeBuildStatus {
    let out_dir = tpde_output_dir(builder, target);

    let res = TpdeOutput {
        tpde_plugin_path: out_dir.join("build").join("tpde-llvm").join("tpde-plugin.so"),
        tpde_root_dir: out_dir,
    };

    // TPDE links against LLVM.
    // By including the LLVM hash as well as the TPDE hash we force a rebuild of TPDE when updating LLVM.
    let tpde_hash_input = builder.in_tree_llvm_info.sha().unwrap_or_default().to_owned()
        + builder.in_tree_tpde_info.sha().unwrap_or_default();

    static STAMP_HASH_MEMO: OnceLock<String> = OnceLock::new();
    let smart_stamp_hash = STAMP_HASH_MEMO.get_or_init(|| {
        generate_smart_stamp_hash(builder, &builder.config.src.join("src/tpde"), &tpde_hash_input)
    });

    // Rebuild if build options change
    let stamp = BuildStamp::new(&res.tpde_root_dir)
        .with_prefix("tpde")
        .add_stamp(smart_stamp_hash)
        .add_stamp(builder.config.llvm_assertions)
        .add_stamp(builder.config.llvm_optimize)
        .add_stamp(builder.config.llvm_release_debuginfo)
        .add_stamp(builder.config.llvm_clang);

    if stamp.is_up_to_date() {
        if smart_stamp_hash.is_empty() {
            builder.info(
                "Could not determine the TPDE submodule commit hash. \
                     Assuming that a TPDE rebuild is not necessary.",
            );
            builder.info(&format!(
                "To force TPDE to rebuild, remove the file `{}`",
                stamp.path().display()
            ));
        }
        return TpdeBuildStatus::AlreadyBuilt(res);
    }

    TpdeBuildStatus::ShouldBuild(TpdeBuildInfo { stamp, output: res })
}

/// Output directory of *locally built* TPDE for the given `target`.
/// Should only be used within this module, when building TPDE.
/// Otherwise, you should ensure the `Tpde` step and read its root directory.
fn tpde_output_dir(builder: &Builder<'_>, target: TargetSelection) -> PathBuf {
    builder.config.out.join(target).join("tpde")
}

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct Tpde {
    pub target: TargetSelection,
}

impl CommandLineStep for Tpde {
    type Output = TpdeOutput;

    const IS_HOST: bool = true;

    fn should_run(run: ShouldRun<'_>) -> ShouldRun<'_> {
        run.path("src/tpde").alias("tpde")
    }

    fn make_run(run: RunConfig<'_>) {
        run.builder.ensure(Tpde { target: run.target });
    }

    /// Compile TPDE for `target`.
    fn run(self, builder: &Builder<'_>) -> TpdeOutput {
        let target = self.target;
        if !target.contains("linux") {
            builder.info(&format!("WARNING: host target {target} not supported by TPDE"));
        }
        let llvm = builder.ensure(Llvm { target });
        if llvm.kind() != LlvmKind::BuiltLocally || !llvm.link_shared() {
            // Due to current limitations with the way LLVM configures CMake exports, it is not possible to use CI LLVM.
            // FIXME: experiment with LLVM_OMIT_EXPORTS_FROM_CONFIG=OFF and changing library search paths as described in https://github.com/rust-lang/rust/pull/163731#discussion_r4286684608,
            // or (preferred) wait until upstream LLVM patches have landed to decouple static exports from dynamic exports in the CMake config
            panic!(
                "TPDE currently requires building with a locally built LLVM and `llvm.link-shared = true` in bootstrap"
            );
        }
        builder.config.update_submodule("src/tpde");
        // If TPDE has already been built, we avoid building it again.
        let TpdeBuildInfo { stamp, output } =
            match get_locally_built_tpde_build_status(builder, target) {
                TpdeBuildStatus::AlreadyBuilt(p) => return p,
                TpdeBuildStatus::ShouldBuild(m) => m,
            };

        let _guard = builder.msg_unstaged(Kind::Build, "TPDE", target);
        t!(stamp.remove());
        let _time = helpers::timeit(builder);
        t!(fs::create_dir_all(&output.tpde_root_dir));

        let mut cfg = cmake::Config::new(builder.src.join("src/tpde"));

        let profile = get_llvm_profile(&builder.config);
        let assertions = if builder.config.llvm_assertions { "ON" } else { "OFF" };

        cfg.out_dir(&output.tpde_root_dir)
            .profile(profile)
            .define("TPDE_ENABLE_ASSERTIONS", assertions)
            .define("TPDE_ENABLE_LLVM", "ON")
            .define("TPDE_ENABLE_ENCODEGEN", "ON")
            .define("TPDE_INCLUDE_TESTS", "OFF")
            .define("TPDE_ENABLE_ASAN", "OFF")
            .define("TPDE_LOGGING", "OFF")
            .define("TPDE_ENABLE_COVERAGE", "OFF")
            .define("TPDE_BUILD_DOCS", "OFF")
            .define("TPDE_ENABLE_EH", "OFF")
            .define("CMAKE_INSTALL_LIBDIR", "lib")
            .define("LLVM_DIR", llvm.cmake_dir());

        let mut ldflags = LdFlags::default();
        try_link_with_in_tree_lld(builder, target, &llvm, &mut cfg, &mut ldflags);
        configure_cmake(builder, target, &mut cfg, true, ldflags, CcFlags::default(), &[]);

        if builder.config.llvm_clang {
            let clang_bin_dir = llvm.llvm_config().parent().map(Path::to_path_buf).unwrap();
            let clang = clang_bin_dir.join(exe("clang", target));
            let clangxx = clang_bin_dir.join(exe("clang++", target));

            cfg.define("CMAKE_C_COMPILER", &clang)
                .define("CMAKE_CXX_COMPILER", &clangxx)
                .define("CMAKE_ASM_COMPILER", &clang);
        }

        if builder.config.dry_run() {
            return output;
        }

        cfg.build_target("tpde-plugin.so");
        cfg.build();

        // When building TPDE as a shared library on linux, it can contain unexpected debuginfo:
        // some can come from the C++ standard library. Unless we're explicitly requesting TPDE to
        // be built with debuginfo, strip it away after the fact, to make dist artifacts smaller.
        if builder.config.llvm_optimize && !builder.config.llvm_release_debuginfo {
            // If the shared library exists in TPDE's `/build/tpde-llvm` folder, strip its
            // debuginfo.
            crate::core::build_steps::compile::strip_debug(builder, target, output.plugin_path());
        }

        t!(stamp.write());

        output
    }

    fn metadata(&self) -> Option<StepMetadata> {
        Some(StepMetadata::build("tpde", self.target))
    }
}
