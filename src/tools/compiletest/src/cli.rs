//! Isolates the APIs used by `bin/main.rs`, to help minimize the surface area
//! of public exports from the compiletest library crate.

use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::io::IsTerminal;
use std::sync::{Arc, OnceLock};
use std::{env, fs};

use camino::{Utf8Path, Utf8PathBuf};
use clap::Parser;

use crate::common::{CodegenBackend, CompareMode, Config, ForcePassMode, TestMode, TestSuite};
use crate::edition::Edition;
use crate::{
    debuggers, directives, disable_error_reporting, discovery, executor, fatal, help, panic_hook,
    raise_fd_limit, warning,
};

pub fn main() {
    // Disable Windows error-reporting UI for compiletest and its subprocesses.
    disable_error_reporting::disable_error_reporting();

    // sadly osx needs some file descriptor limits raised for running tests in
    // parallel (especially when we have lots and lots of child processes).
    // For context, see #8904
    unsafe { raise_fd_limit::raise_fd_limit() };

    // Prevent issue #21352 UAC blocking .exe containing 'patch' etc. on Windows
    // If #11207 is resolved (adding manifest to .exe) this becomes unnecessary
    //
    // SAFETY: at this point we're still single-threaded.
    unsafe { env::set_var("__COMPAT_LAYER", "RunAsInvoker") };

    tracing_subscriber::fmt::init();
    panic_hook::install_panic_hook();

    // colored checks stdout by default, but for some reason only stderr is a terminal.
    // compiletest *does* print many things to stdout, but it doesn't really matter.
    if std::io::stderr().is_terminal()
        && matches!(env::var("NO_COLOR").as_deref(), Err(_) | Ok("0"))
    {
        colored::control::set_override(true);
    }

    let config = Arc::new(parse_config(env::args().collect()));
    early_config_check(&config);

    // If we want to collect rustfix coverage information,
    // we first make sure that the coverage file does not exist.
    // It will be created later on.
    if config.rustfix_coverage {
        let mut coverage_file_path = config.build_test_suite_root.clone();
        coverage_file_path.push("rustfix_missing_coverage.txt");
        if coverage_file_path.exists() {
            fs::remove_file(&coverage_file_path)
                .unwrap_or_else(|e| panic!("Could not delete {coverage_file_path} due to {e}"));
        }
    }

    // FIXME: this should ideally happen somewhere else..
    if config.mode == TestMode::DebugInfo && config.target.contains("android") {
        println!("{} debug-info test uses tcp 5039 port. please reserve it", config.target);

        // android debug-info test uses remote debugger so, we test 1 thread
        // at once as they're all sharing the same TCP port to communicate
        // over.
        //
        // we should figure out how to lift this restriction! (run them all
        // on different ports allocated dynamically).
        //
        // SAFETY: at this point we are still single-threaded.
        unsafe { env::set_var("RUST_TEST_THREADS", "1") };
    }

    // Scan the test directory for tests, and create a test struct for each test/variant.
    let tests = discovery::discover_tests(&config);

    // Delegate to the executor to filter and run the big list of test structures
    // created during test discovery. When the executor decides to run a test,
    // it will return control to the rest of compiletest by calling `runtest::run`.
    let ok = executor::run_tests(&config, tests);

    // Check the outcome reported by the executor.
    if !ok {
        // We want to report that the tests failed, but we also want to give
        // some indication of just what tests we were running. Especially on
        // CI, where there can be cross-compiled tests for a lot of
        // architectures, without this critical information it can be quite
        // easy to miss which tests failed, and as such fail to reproduce
        // the failure locally.

        let mut msg = String::from("Some tests failed in compiletest");
        write!(msg, " suite={}", config.suite).unwrap();

        if let Some(compare_mode) = config.compare_mode.as_ref() {
            write!(msg, " compare_mode={}", compare_mode).unwrap();
        }

        if let Some(pass_mode) = config.force_pass_mode.as_ref() {
            write!(msg, " pass_mode={}", pass_mode).unwrap();
        }

        write!(msg, " mode={}", config.mode).unwrap();
        write!(msg, " host={}", config.host).unwrap();
        write!(msg, " target={}", config.target).unwrap();

        println!("{msg}");

        std::process::exit(1);
    }
}

fn early_config_check(config: &Config) {
    if !config.profiler_runtime && config.mode == TestMode::CoverageRun {
        let actioned = if config.bless { "blessed" } else { "checked" };
        warning!("profiler runtime is not available, so `.coverage` files won't be {actioned}");
        help!("try setting `profiler = true` in the `[build]` section of `bootstrap.toml`");
    }

    // `RUST_TEST_NOCAPTURE` is a libtest env var, but we don't callout to libtest.
    if env::var("RUST_TEST_NOCAPTURE").is_ok() {
        warning!("`RUST_TEST_NOCAPTURE` is not supported; use the `--no-capture` flag instead");
    }
}

/// Compiletest command-line arguments.
#[derive(clap::Parser)]
struct Args {
    // Required options
    /// Path to host shared libraries.
    #[arg(long)]
    compile_lib_path: Utf8PathBuf,
    /// Path to target shared libraries.
    #[arg(long)]
    run_lib_path: Utf8PathBuf,
    /// Path to rustc to use for compiling.
    #[arg(long)]
    rustc_path: Utf8PathBuf,
    /// Path to the aux-lint rustc driver.
    #[arg(long)]
    rustc_lint_driver_path: Option<Utf8PathBuf>,
    /// Path to the aux-lint rustc driver libdir.
    #[arg(long)]
    rustc_lint_driver_lib_path: Option<Utf8PathBuf>,
    /// Path to the aux-lint rustc driver sysroot.
    #[arg(long)]
    rustc_lint_driver_sysroot: Option<Utf8PathBuf>,
    /// Path to python to use for doc tests.
    #[arg(long)]
    python: String,
    /// Directory containing sources.
    #[arg(long)]
    src_root: Utf8PathBuf,
    /// Directory containing test suite sources.
    #[arg(long)]
    src_test_suite_root: Utf8PathBuf,
    /// Path to root build directory.
    #[arg(long)]
    build_root: Utf8PathBuf,
    /// Path to test suite specific build directory.
    #[arg(long)]
    build_test_suite_root: Utf8PathBuf,
    /// Directory containing the compiler sysroot.
    #[arg(long)]
    sysroot_base: Utf8PathBuf,
    /// Stage number under test.
    #[arg(long)]
    stage: u32,
    /// The target-stage identifier.
    #[arg(long)]
    stage_id: String,
    /// Which sort of compile tests to run.
    #[arg(long)]
    mode: TestMode,
    /// Which suite of compile tests to run.
    #[arg(long)]
    suite: TestSuite,
    /// Path to a C compiler.
    #[arg(long)]
    cc: String,
    /// Path to a C++ compiler.
    #[arg(long)]
    cxx: String,
    /// Flags for the C compiler.
    #[arg(long, allow_hyphen_values = true)]
    cflags: String,
    /// Flags for the CXX compiler.
    #[arg(long, allow_hyphen_values = true)]
    cxxflags: String,
    /// List of LLVM components built in.
    #[arg(long)]
    llvm_components: String,
    /// Current Rust channel.
    #[arg(long)]
    channel: String,
    /// Name of the git branch for nightly.
    #[arg(long)]
    nightly_branch: String,
    /// Email address used for finding merge commits.
    #[arg(long)]
    git_merge_commit_email: String,
    /// Path to minicore aux library.
    #[arg(long)]
    minicore_path: Utf8PathBuf,
    /// Number of parallel jobs bootstrap was configured with.
    #[arg(long)]
    jobs: u32,
    /// The host to build for.
    #[arg(long)]
    host: String,
    /// The target to build for.
    #[arg(long)]
    target: String,

    // Optional options
    /// Path to cargo to use for compiling.
    #[arg(long)]
    cargo_path: Option<Utf8PathBuf>,
    /// Path to rustc to use for compiling run-make recipes.
    #[arg(long)]
    stage0_rustc_path: Option<Utf8PathBuf>,
    /// Path to librun-make-support .rlib to use for compiling run-make recipes.
    #[arg(long)]
    run_make_support_rlib: Option<Utf8PathBuf>,
    /// Path to librun-make-support .rmeta to use for compiling run-make recipes.
    #[arg(long)]
    run_make_support_rmeta: Option<Utf8PathBuf>,
    /// Path to rustc to use for querying target information.
    #[arg(long)]
    query_rustc_path: Option<Utf8PathBuf>,
    /// Path to shared libraries for querying target information.
    #[arg(long)]
    query_rustc_lib_path: Option<Utf8PathBuf>,
    /// Path to rustdoc to use for compiling.
    #[arg(long)]
    rustdoc_path: Option<Utf8PathBuf>,
    /// Path to coverage-dump to use in tests.
    #[arg(long)]
    coverage_dump_path: Option<Utf8PathBuf>,
    /// Path to jsondocck to use for doc tests.
    #[arg(long)]
    jsondocck_path: Option<Utf8PathBuf>,
    /// Path to jsondoclint to use for doc tests.
    #[arg(long)]
    jsondoclint_path: Option<Utf8PathBuf>,
    /// Path to Clang executable.
    #[arg(long)]
    run_clang_based_tests_with: Option<Utf8PathBuf>,
    /// Path to LLVM's FileCheck binary.
    #[arg(long)]
    llvm_filecheck: Option<Utf8PathBuf>,
    /// Path to LLVM's bin directory.
    #[arg(long)]
    llvm_bin_dir: Option<Utf8PathBuf>,
    /// The name of nodejs.
    #[arg(long)]
    nodejs: Option<Utf8PathBuf>,
    /// The name of npm.
    #[arg(long)]
    npm: Option<Utf8PathBuf>,
    /// Path to the remote test client.
    #[arg(long)]
    remote_test_client: Option<Utf8PathBuf>,
    /// Path to CDB to use for CDB debuginfo tests.
    #[arg(long)]
    cdb: Option<Utf8PathBuf>,
    /// Path to GDB to use for GDB debuginfo tests.
    #[arg(long)]
    gdb: Option<Utf8PathBuf>,
    /// Path to LLDB to use for LLDB debuginfo tests.
    #[arg(long)]
    lldb: Option<Utf8PathBuf>,
    /// The version of LLDB used.
    #[arg(long)]
    lldb_version: Option<String>,
    /// The version of LLVM used.
    #[arg(long)]
    llvm_version: Option<String>,
    /// Android NDK standalone path.
    #[arg(long)]
    android_cross_path: Option<Utf8PathBuf>,
    /// Path to the android debugger.
    #[arg(long)]
    adb_path: Option<Utf8PathBuf>,
    /// Path to tests for the android debugger.
    #[arg(long)]
    adb_test_dir: Option<Utf8PathBuf>,
    /// Path to an archiver.
    #[arg(long, default_value = "ar")]
    ar: String,
    /// Path to a linker for the target.
    #[arg(long)]
    target_linker: Option<String>,
    /// Path to a linker for the host.
    #[arg(long)]
    host_linker: Option<String>,
    /// Force {check,build,run}-pass tests to this mode.
    #[arg(long)]
    pass: Option<ForcePassMode>,
    /// Whether to execute run-* tests.
    #[arg(long)]
    run: Option<String>,
    /// Supervisor program to run tests under (eg. emulator, valgrind).
    #[arg(long)]
    runner: Option<String>,
    /// Mode describing what file the actual ui output will be compared to.
    #[arg(long)]
    compare_mode: Option<CompareMode>,
    /// Skip output checks in compare mode for the UI tests listed in this file.
    #[arg(long, value_name = "PATH")]
    ignore_compare_mode_output: Option<Utf8PathBuf>,
    /// Default Rust edition.
    #[arg(long)]
    edition: Option<Edition>,
    /// The codegen backend currently used.
    #[arg(long)]
    default_codegen_backend: Option<CodegenBackend>,
    /// The codegen backend to use instead of the default one.
    #[arg(long)]
    override_codegen_backend: Option<String>,
    /// Custom diff tool to use for displaying compiletest tests.
    #[arg(long)]
    compiletest_diff_tool: Option<String>,
    /// Number of parallel threads to use for the frontend when building test artifacts
    #[arg(long)]
    parallel_frontend_threads: Option<u32>,
    /// Number of times to execute each test.
    #[arg(long)]
    iteration_count: Option<u32>,

    // Flags
    /// Overwrite stderr/stdout files instead of complaining about a mismatch.
    #[arg(long)]
    bless: bool,
    /// Stop as soon as possible after any test fails.
    #[arg(long)]
    fail_fast: bool,
    /// Run tests marked as ignored.
    #[arg(long)]
    ignored: bool,
    /// Run tests that require enzyme.
    #[arg(long)]
    has_enzyme: bool,
    /// Run tests that require offload.
    #[arg(long)]
    has_offload: bool,
    #[arg(long)]
    has_tpde: bool,
    /// Whether rustc was built with debug assertions.
    #[arg(long)]
    with_rustc_debug_assertions: bool,
    /// Whether std was built with debug assertions.
    #[arg(long)]
    with_std_debug_assertions: bool,
    /// Whether std was built with overflow checks.
    #[arg(long)]
    with_std_overflow_checks: bool,
    /// Whether std was built with remapping.
    #[arg(long)]
    with_std_remap_debuginfo: bool,
    /// Filters match exactly.
    #[arg(long)]
    exact: bool,
    /// Set this when rustc/stdlib were compiled with randomized layouts.
    #[arg(long)]
    rust_randomized_layout: bool,
    /// Run tests with optimizations enabled.
    #[arg(long)]
    optimize_tests: bool,
    /// Pass `--disable-minification` to rustdoc when generating docs for tests.
    #[arg(long)]
    disable_minification: bool,
    /// Run tests verbosely, showing all output.
    #[arg(long)]
    verbose: bool,
    /// Show verbose subprocess output for successful run-make tests.
    #[arg(long)]
    verbose_run_make_subprocess_output: bool,
    /// Is LLVM the system LLVM.
    #[arg(long)]
    system_llvm: bool,
    /// Rerun tests even if the inputs are unchanged.
    #[arg(long)]
    force_rerun: bool,
    /// Only run tests that result been modified.
    #[arg(long)]
    only_modified: bool,
    // Backcompat option
    #[arg(long, hide = true)]
    nocapture: bool,
    /// Don't capture stdout/stderr of tests.
    #[arg(long)]
    no_capture: bool,
    /// Is the profiler runtime enabled for this target.
    #[arg(long)]
    profiler_runtime: bool,
    /// Run tests which rely on commit version being compiled into the binaries.
    #[arg(long)]
    git_hash: bool,
    /// Enable this to generate a Rustfix coverage file.
    #[arg(long)]
    rustfix_coverage: bool,
    /// Ignore `//@ ignore-backends` directives.
    #[arg(long)]
    bypass_ignore_backends: bool,
    /// Build proc-macros for wasm. Assumes environment is configured to support this; e.g., std is
    /// already built appropriately.
    #[arg(long)]
    wasm_proc_macros: bool,

    // These values can be entered multiple times, for example:
    // --skip foo --skip bar
    /// Skip tests matching SUBSTRING.
    #[arg(long)]
    skip: Vec<String>,
    /// Flags to pass to rustc for host.
    #[arg(long, allow_hyphen_values = true)]
    host_rustcflags: Vec<String>,
    /// Flags to pass to rustc for target.
    #[arg(long, allow_hyphen_values = true)]
    target_rustcflags: Vec<String>,

    // Positional arguments
    /// Test name filters.
    /// All leftover arguments will be stored in this list.
    filters: Vec<String>,
}

pub(crate) fn parse_config(args: Vec<String>) -> Config {
    let args = Args::parse_from(args);

    fn make_absolute(path: Utf8PathBuf) -> Utf8PathBuf {
        if path.is_relative() {
            Utf8PathBuf::try_from(env::current_dir().unwrap()).unwrap().join(path)
        } else {
            path
        }
    }

    if args.nocapture {
        panic!("`--nocapture` is deprecated; please use `--no-capture`");
    }

    let adb_device_status = args.target.contains("android") && args.adb_test_dir.is_some();

    // FIXME: `cdb_version` is *derived* from cdb, but it's *not* technically a config!
    let cdb_version = args.cdb.as_deref().and_then(debuggers::query_cdb_version);
    // FIXME: `gdb_version` is *derived* from gdb, but it's *not* technically a config!
    let gdb_version = args.gdb.as_deref().and_then(debuggers::query_gdb_version);
    // FIXME: `lldb_version` is *derived* from lldb, but it's *not* technically a config!
    let lldb_version = args.lldb_version.as_deref().and_then(debuggers::extract_lldb_version);
    // FIXME: this is very questionable, we really should be obtaining LLVM version info from
    // `bootstrap`, and not trying to be figuring out that in `compiletest` by running the
    // `FileCheck` binary.
    let llvm_version =
        args.llvm_version.as_deref().map(directives::extract_llvm_version).or_else(|| {
            directives::extract_llvm_version_from_binary(args.llvm_filecheck.as_ref()?.as_str())
        });

    let default_codegen_backend = args.default_codegen_backend.unwrap_or(CodegenBackend::Llvm);

    let mode = args.mode;
    let filters = if mode == TestMode::RunMake {
        args.filters
            .iter()
            .map(|f| {
                // Here `f` is relative to `./tests/run-make`. So if you run
                //
                //   ./x test tests/run-make/crate-loading
                //
                //  then `f` is "crate-loading".
                let path = Utf8Path::new(f);
                let mut iter = path.iter().skip(1);

                if iter.next().is_some_and(|s| s == "rmake.rs") && iter.next().is_none() {
                    // Strip the "rmake.rs" suffix. For example, if `f` is
                    // "crate-loading/rmake.rs" then this gives us "crate-loading".
                    path.parent().unwrap().to_string()
                } else {
                    f.to_string()
                }
            })
            .collect::<Vec<_>>()
    } else {
        // Note that the filters are relative to the root dir of the different test
        // suites. For example, with:
        //
        //   ./x test tests/ui/lint/unused
        //
        // the filter is "lint/unused".
        args.filters.clone()
    };

    let compare_mode = args.compare_mode;
    let mut ignore_compare_mode_output = HashMap::<_, HashSet<_>>::new();
    if compare_mode.is_some()
        && args.suite == TestSuite::Ui
        && let Some(path) = args.ignore_compare_mode_output
    {
        let list = fs::read_to_string(&path).unwrap_or_else(|err| {
            fatal!("could not read --ignore-compare-mode-output={path}: {err}")
        });
        for line in list.lines() {
            let (file, rev) = line.split_once('#').unwrap_or((line, ""));
            ignore_compare_mode_output
                .entry(args.src_test_suite_root.join(file))
                .or_default()
                .insert(rev.to_owned());
        }
    }

    let src_root = args.src_root;
    let src_test_suite_root = args.src_test_suite_root;
    assert!(
        src_test_suite_root.starts_with(&src_root),
        "`src-root` must be a parent of `src-test-suite-root`: `src-root`=`{}`, `src-test-suite-root` = `{}`",
        src_root,
        src_test_suite_root
    );

    let build_root = args.build_root;
    let build_test_suite_root = args.build_test_suite_root;
    assert!(build_test_suite_root.starts_with(&build_root));

    let parallel_frontend_threads =
        args.parallel_frontend_threads.unwrap_or(Config::DEFAULT_PARALLEL_FRONTEND_THREADS);
    let iteration_count = args.iteration_count.unwrap_or(Config::DEFAULT_ITERATION_COUNT);
    assert!(iteration_count > 0, "`--iteration-count` must be a positive integer");

    // FIXME: this run scheme is... confusing.
    let run = args.run.and_then(|mode| match mode.as_str() {
        "auto" => None,
        "always" => Some(true),
        "never" => Some(false),
        _ => panic!("unknown `--run` option `{}` given", mode),
    });

    Config {
        // tidy-alphabetical-start
        adb_device_status,
        adb_path: args.adb_path,
        adb_test_dir: args.adb_test_dir,
        android_cross_path: args.android_cross_path,
        ar: args.ar,
        bless: args.bless,
        build_root,
        build_test_suite_root,

        builtin_cfg_names: OnceLock::new(),
        bypass_ignore_backends: args.bypass_ignore_backends,

        capture: !args.no_capture,

        cargo_path: args.cargo_path,
        cc: args.cc,
        cdb: args.cdb,
        cdb_version,
        cflags: args.cflags,
        channel: args.channel,
        compare_mode,
        coverage_dump_path: args.coverage_dump_path,
        cxx: args.cxx,
        cxxflags: args.cxxflags,
        default_codegen_backend,
        diff_command: args.compiletest_diff_tool,
        disable_minification: args.disable_minification,

        edition: args.edition,

        fail_fast: args.fail_fast || env::var_os("RUSTC_TEST_FAIL_FAST").is_some(),

        filter_exact: args.exact,
        filters,
        force_pass_mode: args.pass,
        force_rerun: args.force_rerun,

        gdb: args.gdb,
        gdb_version,
        git_hash: args.git_hash,
        git_merge_commit_email: args.git_merge_commit_email,

        has_enzyme: args.has_enzyme,
        has_offload: args.has_offload,
        has_tpde: args.has_tpde,
        host: args.host,
        host_compile_lib_path: make_absolute(args.compile_lib_path),
        host_linker: args.host_linker,
        host_rustcflags: args.host_rustcflags,
        ignore_compare_mode_output,
        iteration_count,
        jobs: args.jobs,

        jsondocck_path: args.jsondocck_path,
        jsondoclint_path: args.jsondoclint_path,
        lldb: args.lldb,
        lldb_version,
        llvm_bin_dir: args.llvm_bin_dir,

        llvm_components: args.llvm_components,
        llvm_filecheck: args.llvm_filecheck,
        llvm_version,
        minicore_path: args.minicore_path,

        mode,
        nightly_branch: args.nightly_branch,
        nodejs: args.nodejs,

        only_modified: args.only_modified,
        optimize_tests: args.optimize_tests,
        override_codegen_backend: args.override_codegen_backend,
        parallel_frontend_threads,
        profiler_runtime: args.profiler_runtime,

        python: args.python,
        query_rustc_lib_path: args.query_rustc_lib_path,
        query_rustc_path: args.query_rustc_path,
        remote_test_client: args.remote_test_client,
        run,
        run_clang_based_tests_with: args.run_clang_based_tests_with,
        run_ignored: args.ignored,
        run_make_support_rlib: args.run_make_support_rlib,
        run_make_support_rmeta: args.run_make_support_rmeta,
        runner: args.runner,
        rust_randomized_layout: args.rust_randomized_layout,
        rustc_lint_driver_lib_path: args.rustc_lint_driver_lib_path,
        rustc_lint_driver_path: args.rustc_lint_driver_path,
        rustc_lint_driver_sysroot: args.rustc_lint_driver_sysroot,
        rustc_path: args.rustc_path,
        rustdoc_path: args.rustdoc_path,
        rustfix_coverage: args.rustfix_coverage,
        skip: args.skip,
        src_root,
        src_test_suite_root,

        stage0_rustc_path: args.stage0_rustc_path,
        stage: args.stage,
        stage_id: args.stage_id,

        suite: args.suite,
        supported_crate_types: OnceLock::new(),

        sysroot_base: args.sysroot_base,

        system_llvm: args.system_llvm,
        target: args.target,
        target_cfgs: OnceLock::new(),
        target_linker: args.target_linker,
        target_run_lib_path: make_absolute(args.run_lib_path),
        target_rustcflags: args.target_rustcflags,
        verbose: args.verbose,
        verbose_run_make_subprocess_output: args.verbose_run_make_subprocess_output,
        wasm_proc_macros: args.wasm_proc_macros,

        with_rustc_debug_assertions: args.with_rustc_debug_assertions,
        with_std_debug_assertions: args.with_std_debug_assertions,
        with_std_overflow_checks: args.with_std_overflow_checks,
        with_std_remap_debuginfo: args.with_std_remap_debuginfo,
        // tidy-alphabetical-end
    }
}
