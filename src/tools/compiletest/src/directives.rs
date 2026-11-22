use std::borrow::Cow;
use std::collections::HashSet;
use std::process::Command;
use std::{env, fs};

use camino::{Utf8Path, Utf8PathBuf};
use semver::Version;
use tracing::*;

use crate::common::{CodegenBackend, Config, Debugger, PassFailMode, TestMode};
use crate::debuggers::{LldbVersion, extract_cdb_version, extract_gdb_version};
use crate::directives::auxiliary::parse_and_update_aux;
pub(crate) use crate::directives::auxiliary::{AuxCrate, AuxProps};
use crate::directives::directive_names::{
    KNOWN_DIRECTIVE_NAMES_SET, KNOWN_HTMLDOCCK_DIRECTIVE_NAMES, KNOWN_JSONDOCCK_DIRECTIVE_NAMES,
};
pub(crate) use crate::directives::file::FileDirectives;
use crate::directives::handlers::DIRECTIVE_HANDLERS_MAP;
use crate::directives::line::{DirectiveLine, DirectivePayload};
pub(crate) use crate::directives::location::{LineNumber, Location};
use crate::directives::needs::PreparedNeedsConditions;
use crate::edition::{Edition, parse_edition};
use crate::errors::ErrorKind;
use crate::executor::{CollectedTestDesc, ShouldFail, TestVariant};
use crate::util::static_regex;
use crate::{fatal, help};

mod auxiliary;
mod cfg;
mod directive_names;
mod file;
mod handlers;
pub(crate) mod line;
mod location;
mod needs;
#[cfg(test)]
mod tests;

pub(crate) struct DirectivesCache {
    /// "Conditions" used by `ignore-*` and `only-*` directives, prepared in
    /// advance so that they don't have to be evaluated repeatedly.
    cfg_conditions: cfg::PreparedConditions,
    needs: PreparedNeedsConditions,
}

impl DirectivesCache {
    pub(crate) fn load(config: &Config) -> Self {
        Self {
            cfg_conditions: cfg::prepare_conditions(config),
            needs: needs::prepare_needs_conditions(config),
        }
    }
}

/// Properties which must be known very early, before actually running
/// the test.
#[derive(Default)]
#[cfg_attr(test, derive(PartialEq, Eq, Debug))]
pub(crate) struct EarlyProps {
    pub(crate) revisions: Vec<String>,
}

impl EarlyProps {
    pub(crate) fn from_file_directives<'a>(
        config: &Config,
        file_directives: &FileDirectives<'a>,
    ) -> Result<Self, RevisionsParseError<'a>> {
        let mut props = EarlyProps::default();

        iter_directives(
            config,
            file_directives,
            // (dummy comment to force args into vertical layout)
            |ln| config.parse_and_update_revisions(ln, &mut props.revisions),
        )?;

        Ok(props)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct TestProps {
    // Lines that should be expected, in order, on standard out
    pub(crate) error_patterns: Vec<String>,
    // Regexes that should be expected, in order, on standard out
    pub(crate) regex_error_patterns: Vec<String>,
    /// Edition selected by an `//@ edition` directive, if any.
    pub(crate) edition: Option<Edition>,
    // Extra flags to pass to the compiler.
    pub(crate) compile_flags: Vec<String>,
    // Extra flags to pass when the compiled code is run (such as --bench)
    pub(crate) run_flags: Vec<String>,
    /// Extra flags to pass to rustdoc but not the compiler.
    pub(crate) doc_flags: Vec<String>,
    // If present, the name of a file that this test should match when
    // pretty-printed
    pub(crate) pp_exact: Option<Utf8PathBuf>,
    /// Auxiliary crates that should be built and made available to this test.
    pub(crate) aux: AuxProps,
    // Environment settings to use for compiling
    pub(crate) rustc_env: Vec<(String, String)>,
    // Environment variables to unset prior to compiling.
    // Variables are unset before applying 'rustc_env'.
    pub(crate) unset_rustc_env: Vec<String>,
    // Environment settings to use during execution
    pub(crate) exec_env: Vec<(String, String)>,
    // Environment variables to unset prior to execution.
    // Variables are unset before applying 'exec_env'
    pub(crate) unset_exec_env: Vec<String>,
    // Build documentation for all specified aux-builds as well
    pub(crate) build_aux_docs: bool,
    /// Build the documentation for each crate in a unique output directory.
    /// Uses `<root output directory>/docs/<test name>/doc`.
    pub(crate) unique_doc_out_dir: bool,
    // Flag to force a crate to be built with the host architecture
    pub(crate) force_host: bool,
    // Check stdout for error-pattern output as well as stderr
    pub(crate) check_stdout: bool,
    // Check stdout & stderr for output of run-pass test
    pub(crate) check_run_results: bool,
    // For UI tests, allows compiler to generate arbitrary output to stdout
    pub(crate) dont_check_compiler_stdout: bool,
    // For UI tests, allows compiler to generate arbitrary output to stderr
    pub(crate) dont_check_compiler_stderr: bool,
    /// For UI tests, ignore the explicit diagnostics expectations.
    pub(crate) ignore_diagnostic_expectations: bool,
    // Don't force a --crate-type=dylib flag on the command line
    //
    // Set this for example if you have an auxiliary test file that contains
    // a proc-macro and needs `#![crate_type = "proc-macro"]`. This ensures
    // that the aux file is compiled as a `proc-macro` and not as a `dylib`.
    pub(crate) no_prefer_dynamic: bool,
    // Which pretty mode are we testing with, default to 'normal'
    pub(crate) pretty_mode: String,
    // Only compare pretty output and don't try compiling
    pub(crate) pretty_compare_only: bool,
    /// Strings that must not appear in compile/run output.
    pub(crate) forbid_output: Vec<String>,
    // Revisions to test for incremental compilation.
    pub(crate) revisions: Vec<String>,
    // Directory (if any) to use for incremental compilation.  This is
    // not set by end-users; rather it is set by the incremental
    // testing harness and used when generating compilation
    // arguments. (In particular, it propagates to the aux-builds.)
    pub(crate) incremental_dir: Option<Utf8PathBuf>,
    // If `true`, this test will use incremental compilation.
    //
    // This can be set manually with the `incremental` directive, or implicitly
    // by being a part of an incremental mode test. Using the `incremental`
    // directive should be avoided if possible; using an incremental mode test is
    // preferred. Incremental mode tests support multiple passes, which can
    // verify that the incremental cache can be loaded properly after being
    // created. Just setting the directive will only verify the behavior with
    // creating an incremental cache, but doesn't check that it is created
    // correctly.
    //
    // Compiletest will create the incremental directory, and ensure it is
    // empty before the test starts. Incremental mode tests will reuse the
    // incremental directory between passes in the same test.
    pub(crate) incremental: bool,
    // If `true`, this test is a known bug.
    //
    // When set, some requirements are relaxed. Currently, this only means no
    // error annotations are needed, but this may be updated in the future to
    // include other relaxations.
    pub(crate) known_bug: bool,
    /// Whether this is a check, build, or build-and-run test, and whether the
    /// final step should succeed or fail.
    ///
    /// None for non-UI tests, and for auxiliary crates used by UI tests.
    pub(crate) pass_fail_mode: Option<PassFailMode>,
    // Ignore `--pass` overrides from the command line for this test.
    pub(crate) no_pass_override: bool,
    // rustdoc will test the output of the `--test` option
    pub(crate) check_test_line_numbers_match: bool,
    // customized normalization rules
    pub(crate) normalize_stdout: Vec<(String, String)>,
    pub(crate) normalize_stderr: Vec<(String, String)>,
    pub(crate) failure_status: Option<i32>,
    // For UI tests, allows compiler to exit with arbitrary failure status
    pub(crate) dont_check_failure_status: bool,
    // Whether or not `rustfix` should apply the `CodeSuggestion`s of this test and compile the
    // resulting Rust code.
    pub(crate) run_rustfix: bool,
    // If true, `rustfix` will only apply `MachineApplicable` suggestions.
    pub(crate) rustfix_only_machine_applicable: bool,
    pub(crate) assembly_output: Option<String>,
    // If true, the stderr is expected to be different across bit-widths.
    pub(crate) stderr_per_bitwidth: bool,
    // The MIR opt to unit test, if any
    pub(crate) mir_unit_test: Option<String>,
    // Whether to tell `rustc` to remap the "src base" directory to a fake
    // directory.
    pub(crate) remap_src_base: bool,
    /// Extra flags to pass to `llvm-cov` when producing coverage reports.
    /// Only used by the "coverage-run" test mode.
    pub(crate) llvm_cov_flags: Vec<String>,
    /// Don't run LLVM's `filecheck` tool to check compiler output,
    /// in tests that would normally run it.
    pub(crate) skip_filecheck: bool,
    /// Extra flags to pass to LLVM's `filecheck` tool, in tests that use it.
    pub(crate) filecheck_flags: Vec<String>,
    /// Don't automatically insert any `--check-cfg` args
    pub(crate) no_auto_check_cfg: bool,
    /// Don't pass the preset lint level flags (`-A unused` and friends)
    pub(crate) no_preset_lint_levels: bool,
    /// Build and use `minicore` as `core` stub for `no_core` tests in cross-compilation scenarios
    /// that don't otherwise want/need `-Z build-std`.
    pub(crate) add_minicore: bool,
    /// Add these flags to the build of `minicore`.
    pub(crate) minicore_compile_flags: Vec<String>,
    /// Whether line annotations are required for the given error kind.
    pub(crate) dont_require_annotations: HashSet<ErrorKind>,
    /// Whether pretty printers should be disabled in gdb.
    pub(crate) disable_gdb_pretty_printers: bool,
    /// Compare the output by lines, rather than as a single string.
    pub(crate) compare_output_by_lines: bool,
    /// Use CCI (`--read-doc-meta` and `--write-doc-meta`) merge mode.
    pub(crate) use_rustdoc_cci_doc_meta_merge: bool,
    /// Where the `//@ should-fail` instruction is present.
    pub(crate) should_fail: bool,
}

mod directives {
    pub(crate) const ACT_AS_STABLE: &str = "act-as-stable";
    pub(crate) const ERROR_PATTERN: &str = "error-pattern";
    pub(crate) const REGEX_ERROR_PATTERN: &str = "regex-error-pattern";
    pub(crate) const COMPILE_FLAGS: &str = "compile-flags";
    pub(crate) const RUN_FLAGS: &str = "run-flags";
    pub(crate) const DOC_FLAGS: &str = "doc-flags";
    pub(crate) const BUILD_AUX_DOCS: &str = "build-aux-docs";
    pub(crate) const UNIQUE_DOC_OUT_DIR: &str = "unique-doc-out-dir";
    pub(crate) const FORCE_HOST: &str = "force-host";
    pub(crate) const CHECK_STDOUT: &str = "check-stdout";
    pub(crate) const CHECK_RUN_RESULTS: &str = "check-run-results";
    pub(crate) const DONT_CHECK_COMPILER_STDOUT: &str = "dont-check-compiler-stdout";
    pub(crate) const DONT_CHECK_COMPILER_STDERR: &str = "dont-check-compiler-stderr";
    pub(crate) const DONT_REQUIRE_ANNOTATIONS: &str = "dont-require-annotations";
    pub(crate) const NO_PREFER_DYNAMIC: &str = "no-prefer-dynamic";
    pub(crate) const PRETTY_MODE: &str = "pretty-mode";
    pub(crate) const PRETTY_COMPARE_ONLY: &str = "pretty-compare-only";
    pub(crate) const AUX_BIN: &str = "aux-bin";
    pub(crate) const AUX_BUILD: &str = "aux-build";
    pub(crate) const AUX_CRATE: &str = "aux-crate";
    pub(crate) const AUX_LINT: &str = "aux-lint";
    pub(crate) const PROC_MACRO: &str = "proc-macro";
    pub(crate) const AUX_CODEGEN_BACKEND: &str = "aux-codegen-backend";
    pub(crate) const EXEC_ENV: &str = "exec-env";
    pub(crate) const RUSTC_ENV: &str = "rustc-env";
    pub(crate) const UNSET_EXEC_ENV: &str = "unset-exec-env";
    pub(crate) const UNSET_RUSTC_ENV: &str = "unset-rustc-env";
    pub(crate) const FORBID_OUTPUT: &str = "forbid-output";
    pub(crate) const CHECK_TEST_LINE_NUMBERS_MATCH: &str = "check-test-line-numbers-match";
    pub(crate) const FAILURE_STATUS: &str = "failure-status";
    pub(crate) const DONT_CHECK_FAILURE_STATUS: &str = "dont-check-failure-status";
    pub(crate) const RUN_RUSTFIX: &str = "run-rustfix";
    pub(crate) const RUSTFIX_ONLY_MACHINE_APPLICABLE: &str = "rustfix-only-machine-applicable";
    pub(crate) const ASSEMBLY_OUTPUT: &str = "assembly-output";
    pub(crate) const STDERR_PER_BITWIDTH: &str = "stderr-per-bitwidth";
    pub(crate) const INCREMENTAL: &str = "incremental";
    pub(crate) const KNOWN_BUG: &str = "known-bug";
    pub(crate) const TEST_MIR_PASS: &str = "test-mir-pass";
    pub(crate) const REMAP_SRC_BASE: &str = "remap-src-base";
    pub(crate) const LLVM_COV_FLAGS: &str = "llvm-cov-flags";
    pub(crate) const FILECHECK_FLAGS: &str = "filecheck-flags";
    pub(crate) const NO_AUTO_CHECK_CFG: &str = "no-auto-check-cfg";
    pub(crate) const NO_PRESET_LINT_LEVELS: &str = "no-preset-lint-levels";
    pub(crate) const ADD_MINICORE: &str = "add-minicore";
    pub(crate) const MINICORE_COMPILE_FLAGS: &str = "minicore-compile-flags";
    pub(crate) const DISABLE_GDB_PRETTY_PRINTERS: &str = "disable-gdb-pretty-printers";
    pub(crate) const COMPARE_OUTPUT_BY_LINES: &str = "compare-output-by-lines";
    pub(crate) const USE_RUSTDOC_CCI_DOC_META_MERGE: &str = "use-rustdoc-cci-doc-meta-merge";
}

impl TestProps {
    pub(crate) fn new() -> Self {
        TestProps {
            error_patterns: vec![],
            regex_error_patterns: vec![],
            edition: None,
            compile_flags: vec![],
            run_flags: vec![],
            doc_flags: vec![],
            pp_exact: None,
            aux: Default::default(),
            revisions: vec![],
            rustc_env: vec![
                ("RUSTC_ICE".to_string(), "0".to_string()),
                ("RUST_BACKTRACE".to_string(), "short".to_string()),
            ],
            unset_rustc_env: vec![("RUSTC_LOG_COLOR".to_string())],
            exec_env: vec![],
            unset_exec_env: vec![],
            build_aux_docs: false,
            unique_doc_out_dir: false,
            force_host: false,
            check_stdout: false,
            check_run_results: false,
            dont_check_compiler_stdout: false,
            dont_check_compiler_stderr: false,
            ignore_diagnostic_expectations: false,
            no_prefer_dynamic: false,
            pretty_mode: "normal".to_string(),
            pretty_compare_only: false,
            forbid_output: vec![],
            incremental_dir: None,
            incremental: false,
            known_bug: false,
            pass_fail_mode: None,
            no_pass_override: false,
            check_test_line_numbers_match: false,
            normalize_stdout: vec![],
            normalize_stderr: vec![],
            failure_status: None,
            dont_check_failure_status: false,
            run_rustfix: false,
            rustfix_only_machine_applicable: false,
            assembly_output: None,
            stderr_per_bitwidth: false,
            mir_unit_test: None,
            remap_src_base: false,
            llvm_cov_flags: vec![],
            skip_filecheck: false,
            filecheck_flags: vec![],
            no_auto_check_cfg: false,
            no_preset_lint_levels: false,
            add_minicore: false,
            minicore_compile_flags: vec![],
            dont_require_annotations: Default::default(),
            disable_gdb_pretty_printers: false,
            compare_output_by_lines: false,
            use_rustdoc_cci_doc_meta_merge: false,
            should_fail: false,
        }
    }

    pub(crate) fn from_aux_file(
        &self,
        testfile: &Utf8Path,
        revision: Option<&str>,
        config: &Config,
    ) -> Self {
        let mut props = TestProps::new();

        // copy over select properties to the aux build:
        props.incremental_dir = self.incremental_dir.clone();
        props.no_pass_override = true;
        props.load_from(testfile, revision, config);

        props
    }

    pub(crate) fn from_file(testfile: &Utf8Path, revision: Option<&str>, config: &Config) -> Self {
        let mut props = TestProps::new();
        props.load_from(testfile, revision, config);

        // UI tests default to `//@ check-fail` if unspecified.
        if config.mode == TestMode::Ui && props.pass_fail_mode.is_none() {
            props.pass_fail_mode = Some(PassFailMode::CheckFail);
        }

        if config.skip_output_checks(testfile, revision) {
            props.dont_check_compiler_stderr = true;
            props.dont_check_compiler_stdout = true;
            props.ignore_diagnostic_expectations = true;
        }

        props
    }

    /// Loads properties from `testfile` into `props`. If a property is
    /// tied to a particular revision `foo` (indicated by writing
    /// `//@[foo]`), then the property is ignored unless `test_revision` is
    /// `Some("foo")`.
    fn load_from(&mut self, testfile: &Utf8Path, test_revision: Option<&str>, config: &Config) {
        if !testfile.is_dir() {
            let file_contents = fs::read_to_string(testfile).unwrap();
            let file_directives = FileDirectives::from_file_contents(testfile, &file_contents);

            iter_directives(
                config,
                &file_directives,
                // (dummy comment to force args into vertical layout)
                |ln| -> Result<(), !> {
                    if !ln.applies_to_test_revision(test_revision) {
                        return Ok(());
                    }

                    if let Some(handler) = DIRECTIVE_HANDLERS_MAP.get(ln.name) {
                        handler.handle(config, ln, self);
                    }

                    Ok(())
                },
            );
        }

        if config.mode == TestMode::Incremental {
            self.incremental = true;
        }

        if config.mode == TestMode::Crashes {
            // we don't want to pollute anything with backtrace-files
            // also turn off backtraces in order to save some execution
            // time on the tests; we only need to know IF it crashes
            self.rustc_env = vec![
                ("RUST_BACKTRACE".to_string(), "0".to_string()),
                ("RUSTC_ICE".to_string(), "0".to_string()),
            ];
        }

        for key in &["RUST_TEST_NOCAPTURE", "RUST_TEST_THREADS"] {
            if let Ok(val) = env::var(key) {
                if !self.exec_env.iter().any(|&(ref x, _)| x == key) {
                    self.exec_env.push(((*key).to_owned(), val))
                }
            }
        }
    }

    fn update_pass_fail_mode(&mut self, ln: &DirectiveLine<'_>, config: &Config) {
        let name = ln.name;
        if config.mode != TestMode::Ui {
            panic!("`{name}` directive is only supported in UI tests");
        }
        if self.pass_fail_mode.is_some() {
            panic!("multiple `*-fail` or `*-pass` directives in a single test");
        }

        let mode = ln.name.parse::<PassFailMode>().unwrap();
        self.pass_fail_mode = Some(mode);
    }

    fn update_add_minicore(&mut self, ln: &DirectiveLine<'_>, config: &Config) {
        let add_minicore = config.parse_name_directive(ln, directives::ADD_MINICORE);
        if add_minicore {
            if !matches!(
                config.mode,
                TestMode::Ui | TestMode::Codegen | TestMode::Assembly | TestMode::MirOpt
            ) {
                panic!(
                    "`add-minicore` is currently only supported for ui, codegen, assembly and mir-opt test modes"
                );
            }

            // FIXME(jieyouxu): this check is currently order-dependent, but we should probably
            // collect all directives in one go then perform a validation pass after that.
            if self.pass_fail_mode == Some(PassFailMode::RunPass) {
                // `minicore` can only be used with non-run modes, because it's `core` prelude stubs
                // and can't run.
                panic!("`add-minicore` cannot be used to run the test binary");
            }

            self.add_minicore = add_minicore;
        }
    }
}

pub(crate) fn do_early_directives_check<'a>(
    mode: TestMode,
    file_directives: &FileDirectives<'a>,
) -> Result<(), EarlyValidationError<'a>> {
    use EarlyValidationError as Error;
    use EarlyValidationErrorKind as ErrorKind;

    for line @ &DirectiveLine { location, name, .. } in &file_directives.lines {
        let is_known_directive = KNOWN_DIRECTIVE_NAMES_SET.contains(name)
            || match mode {
                TestMode::RustdocHtml => KNOWN_HTMLDOCCK_DIRECTIVE_NAMES.contains(&name),
                TestMode::RustdocJson => KNOWN_JSONDOCCK_DIRECTIVE_NAMES.contains(&name),
                _ => false,
            };

        if !is_known_directive {
            return Err(Error { kind: ErrorKind::UnknownDirective { name }, location });
        }

        // If it looks like the user tried to put two directives on the same line
        // (e.g. `//@ only-linux only-x86_64`), signal an error, because the
        // second "directive" would actually be ignored with no effect.
        if let Some(line::DirectivePayload::Remark(remark)) = line.payload {
            let token = remark.split(|c: char| c == ':' || c.is_whitespace()).next().unwrap();
            if KNOWN_DIRECTIVE_NAMES_SET.contains(token) {
                return Err(Error {
                    kind: ErrorKind::TrailingDirective {
                        leading_directive: name,
                        trailing_directive: remark,
                    },
                    location,
                });
            }
        }
    }

    Ok(())
}

#[cfg_attr(test, derive(Debug))]
pub(crate) struct EarlyValidationError<'a> {
    kind: EarlyValidationErrorKind<'a>,
    location: Location<'a>,
}

#[cfg_attr(test, derive(Debug))]
enum EarlyValidationErrorKind<'a> {
    UnknownDirective { name: &'a str },
    TrailingDirective { leading_directive: &'a str, trailing_directive: &'a str },
}

impl EarlyValidationError<'_> {
    // FIXME: Just report the error, poison the context and keep going.
    pub(crate) fn raise_fatal(self) -> ! {
        let title = |message| crate::error!("{message} at {}", self.location);

        match self.kind {
            EarlyValidationErrorKind::UnknownDirective { name } => {
                title(format!("unknown directive `{name}`"));
                // FIXME: Look for typo'ed names / suggest directives with a similar name. E.g,
                // - *`compiler-flags` => `compile-flags`
                // - *`compile-fail` => `check-fail` or `build-fail`
            }
            EarlyValidationErrorKind::TrailingDirective {
                leading_directive,
                trailing_directive,
            } => {
                title(format!(
                    "directive `{leading_directive}` is followed by another directive (`{trailing_directive}`) on the same line"
                ));
                help!("put the directive on its own line: `//@ {trailing_directive}`");
            }
        }

        panic!("fatal error")
    }
}

fn iter_directives<'a, E>(
    config: &Config,
    file_directives: &FileDirectives<'a>,
    mut it: impl FnMut(&DirectiveLine<'a>) -> Result<(), E>,
) -> Result<(), E> {
    // Inject certain directives depending on the test mode, so test writers don't need to specify
    // them manually in every test file.
    let synthetic = |name| DirectiveLine::synthetic(name, file_directives.path);
    match config.mode {
        TestMode::CoverageRun => {
            // FIXME(jieyouxu): I feel like there's a better way to do this, leaving for later.
            it(&synthetic("needs-profiler-runtime"))?;
            // FIXME(pietroalbini): These tests currently do not work on cross-compiled targets
            // because remote-test is not capable of sending back the *.profraw files generated by
            // the LLVM instrumentation.
            it(&synthetic("ignore-cross-compile"))?;
            // GCC does not support -Cinstrument-coverage
            it(&DirectiveLine {
                location: Location {
                    file_path: file_directives.path,
                    line_number: LineNumber::ZERO,
                },
                revision: None,
                name: "ignore-backends",
                payload: Some(DirectivePayload::Value("gcc")),
            })?;
        }
        TestMode::CoverageMap => {
            // GCC does not support -Cinstrument-coverage
            it(&DirectiveLine {
                location: Location {
                    file_path: file_directives.path,
                    line_number: LineNumber::ZERO,
                },
                revision: None,
                name: "ignore-backends",
                payload: Some(DirectivePayload::Value("gcc")),
            })?;
        }
        TestMode::Codegen if !file_directives.has_explicit_no_std_core_attribute => {
            it(&synthetic("needs-target-std"))?;
        }
        TestMode::Ui if config.parallel_frontend_enabled() => {
            it(&synthetic("compare-output-by-lines"))?;
        }
        _ => {}
    }

    file_directives.lines.iter().try_for_each(it)
}

impl Config {
    fn parse_and_update_revisions<'a>(
        &self,
        line: &DirectiveLine<'a>,
        existing: &mut Vec<String>,
    ) -> Result<(), RevisionsParseError<'a>> {
        const FILECHECK_FORBIDDEN_REVISION_NAMES: [&str; 9] =
            ["CHECK", "COM", "NEXT", "SAME", "EMPTY", "NOT", "COUNT", "DAG", "LABEL"];

        use RevisionsParseError as Error;
        use RevisionsParseErrorKind as ErrorKind;

        let error = |kind| Err(Error { kind, location: line.location });

        let Some(value) = self.parse_name_value_directive(line, "revisions") else { return Ok(()) };

        if self.mode == TestMode::RunMake {
            return error(ErrorKind::UnsupportedByRunMakeMode);
        }

        if let Some(revision) = line.revision {
            return error(ErrorKind::Conditional(revision));
        }

        if value.contains(',') {
            return error(ErrorKind::CommaSeparated(value));
        }

        let mut duplicates: HashSet<_> = existing.iter().cloned().collect();
        for revision in value.split_whitespace() {
            if !is_valid_revision_name(revision) {
                return error(ErrorKind::InvalidRevisionName(revision.to_owned()));
            }

            if !duplicates.insert(revision.to_string()) {
                return error(ErrorKind::DuplicateRevisions(revision.to_owned()));
            }

            if matches!(self.mode, TestMode::Assembly | TestMode::Codegen | TestMode::MirOpt)
                && FILECHECK_FORBIDDEN_REVISION_NAMES.contains(&revision)
            {
                return error(ErrorKind::ForbiddenFileCheckRevisionName(revision.to_owned()));
            }

            existing.push(revision.to_string());
        }

        Ok(())
    }

    fn parse_env(nv: String) -> (String, String) {
        // nv is either FOO or FOO=BAR
        // FIXME(Zalathar): The form without `=` seems to be unused; should
        // we drop support for it?
        let (name, value) = nv.split_once('=').unwrap_or((&nv, ""));
        // Trim whitespace from the name, so that `//@ exec-env: FOO=BAR`
        // sees the name as `FOO` and not ` FOO`.
        let name = name.trim();
        (name.to_owned(), value.to_owned())
    }

    fn parse_pp_exact(&self, line: &DirectiveLine<'_>) -> Option<Utf8PathBuf> {
        // Unusually, `//@ pp-exact` can be used with or without a colon, so to avoid a panic
        // in the parse method we need to make sure there is a colon before calling it.
        if let Some(DirectivePayload::Value(_)) = line.payload
            && let Some(s) = self.parse_name_value_directive(line, "pp-exact")
        {
            Some(Utf8PathBuf::from(&s))
        } else if self.parse_name_directive(line, "pp-exact") {
            line.location.file_path.file_name().map(Utf8PathBuf::from)
        } else {
            None
        }
    }

    fn parse_custom_normalization(&self, line: &DirectiveLine<'_>) -> Option<NormalizeRule> {
        let &DirectiveLine { name, .. } = line;

        let kind = match name {
            "normalize-stdout" => NormalizeKind::Stdout,
            "normalize-stderr" => NormalizeKind::Stderr,
            "normalize-stderr-32bit" => NormalizeKind::Stderr32bit,
            "normalize-stderr-64bit" => NormalizeKind::Stderr64bit,
            _ => return None,
        };

        let rule = match line.payload {
            Some(DirectivePayload::Value(rule)) => parse_normalize_rule(rule),
            _ => None,
        };
        let Some((regex, replacement)) = rule else {
            error!("couldn't parse custom normalization rule: `{}`", line.display());
            help!("expected syntax is: `{name}: \"REGEX\" -> \"REPLACEMENT\"`");
            panic!("invalid normalization rule detected");
        };
        Some(NormalizeRule { kind, regex, replacement })
    }

    fn parse_name_directive(&self, line: &DirectiveLine<'_>, directive: &str) -> bool {
        if line.name != directive {
            return false;
        }

        if let Some(DirectivePayload::Value(_)) = line.payload {
            panic!("directive `{directive}` must not be followed by a colon at {}", line.location);
        }

        true
    }

    fn parse_name_value_directive(
        &self,
        line: &DirectiveLine<'_>,
        directive: &str,
    ) -> Option<String> {
        if line.name != directive {
            return None;
        };

        let Some(DirectivePayload::Value(value)) = line.payload else {
            panic!(
                "directive `{directive}` must be followed by a colon and value at {}",
                line.location
            );
        };
        debug!("{}: {}", directive, value);
        let value = expand_variables(value.to_owned(), self);

        if value.is_empty() {
            error!("empty value for directive `{directive}` at {}", line.location);
            help!("expected syntax is: `{directive}: value`");
            panic!("empty directive value detected");
        }

        Some(value)
    }

    fn set_name_directive(&self, line: &DirectiveLine<'_>, directive: &str, value: &mut bool) {
        // If the flag is already true, don't bother looking at the directive.
        *value = *value || self.parse_name_directive(line, directive);
    }

    fn set_name_value_directive(
        &self,
        line: &DirectiveLine<'_>,
        directive: &str,
        value: &mut Option<String>,
    ) {
        if value.is_none() {
            *value = self.parse_name_value_directive(line, directive);
        }
    }

    fn push_name_value_directive<T>(
        &self,
        line: &DirectiveLine<'_>,
        directive: &str,
        values: &mut Vec<T>,
        parse: impl FnOnce(String) -> T,
    ) {
        if let Some(value) = self.parse_name_value_directive(line, directive).map(parse) {
            values.push(value);
        }
    }
}

fn is_valid_revision_name(name: &str) -> bool {
    // `true` and `false` are banned since they would imply `--cfg=true` and `--cfg=false`,
    // respectively, which would need to be written as `r#true` and `r#false`, respectively,
    // in `cfg` conditions which would be quite weird.

    name.chars().all(|char| char == '-' || char == '_' || char.is_ascii_alphanumeric())
        && !matches!(name, "" | "false" | "true")
}

const DESCR_OF_VALID_REVISION_NAMES: &str =
    "a non-empty string of alphanumeric characters, `_` and `-` except `false` and `true`";

#[cfg_attr(test, derive(PartialEq, Eq, Debug))]
pub(crate) struct RevisionsParseError<'a> {
    kind: RevisionsParseErrorKind<'a>,
    location: Location<'a>,
}

#[cfg_attr(test, derive(PartialEq, Eq, Debug))]
enum RevisionsParseErrorKind<'a> {
    Conditional(&'a str),
    UnsupportedByRunMakeMode,
    CommaSeparated(String),
    InvalidRevisionName(String),
    ForbiddenFileCheckRevisionName(String),
    DuplicateRevisions(String),
}

impl RevisionsParseError<'_> {
    // FIXME: Just report the error, poison the context and keep going.
    pub(crate) fn raise_fatal(self) -> ! {
        let title = |message: &str| crate::error!("{message} at {}", self.location);

        match self.kind {
            RevisionsParseErrorKind::Conditional(revision) => {
                title(&format!(
                    "the `revisions` directive itself cannot be dependent on revisions"
                ));
                help!("remove the revision condition `[{revision}]` from the directive");
            }
            RevisionsParseErrorKind::UnsupportedByRunMakeMode => {
                title("`run-make` mode tests do not support revisions");
            }
            RevisionsParseErrorKind::CommaSeparated(value) => {
                title("found commas in the list of declared revisions");
                help!("the revisions have to be separated by whitespace, not by commas");
                let list: Vec<_> = value.split(',').map(|revision| revision.trim()).collect();
                if list.iter().all(|revision| is_valid_revision_name(revision)) {
                    let list = list.join(" ");
                    help!("rewrite the directive to `//@ revisions: {list}`");
                }
            }
            RevisionsParseErrorKind::InvalidRevisionName(revision) => {
                title(&format!("`{revision}` is not a valid revision name"));
                help!("the name has to be {DESCR_OF_VALID_REVISION_NAMES}");
            }
            RevisionsParseErrorKind::DuplicateRevisions(revision) => {
                title(&format!("duplicate revision `{revision}`"));
            }
            RevisionsParseErrorKind::ForbiddenFileCheckRevisionName(revision) => {
                title(&format!(
                    "revision name `{revision}` is not permitted in a test suite that uses \
                    `FileCheck` annotations as it is confusing when used as custom `FileCheck` \
                    prefix"
                ));
            }
        }

        panic!("fatal error")
    }
}

// FIXME(jieyouxu): fix some of these variable names to more accurately reflect what they do.
fn expand_variables(mut value: String, config: &Config) -> String {
    const CWD: &str = "{{cwd}}";
    const SRC_BASE: &str = "{{src-base}}";
    const TEST_SUITE_BUILD_BASE: &str = "{{build-base}}";
    const RUST_SRC_BASE: &str = "{{rust-src-base}}";
    const SYSROOT_BASE: &str = "{{sysroot-base}}";
    const TARGET_LINKER: &str = "{{target-linker}}";
    const TARGET: &str = "{{target}}";

    if value.contains(CWD) {
        let cwd = env::current_dir().unwrap();
        value = value.replace(CWD, &cwd.to_str().unwrap());
    }

    if value.contains(SRC_BASE) {
        value = value.replace(SRC_BASE, &config.src_test_suite_root.as_str());
    }

    if value.contains(TEST_SUITE_BUILD_BASE) {
        value = value.replace(TEST_SUITE_BUILD_BASE, &config.build_test_suite_root.as_str());
    }

    if value.contains(SYSROOT_BASE) {
        value = value.replace(SYSROOT_BASE, &config.sysroot_base.as_str());
    }

    if value.contains(TARGET_LINKER) {
        value = value.replace(TARGET_LINKER, config.target_linker.as_deref().unwrap_or(""));
    }

    if value.contains(TARGET) {
        value = value.replace(TARGET, &config.target);
    }

    if value.contains(RUST_SRC_BASE) {
        let src_base = config.sysroot_base.join("lib/rustlib/src/rust");
        src_base.try_exists().expect(&*format!("{} should exists", src_base));
        let src_base = src_base.read_link_utf8().unwrap_or(src_base);
        value = value.replace(RUST_SRC_BASE, &src_base.as_str());
    }

    value
}

struct NormalizeRule {
    kind: NormalizeKind,
    regex: String,
    replacement: String,
}

enum NormalizeKind {
    Stdout,
    Stderr,
    Stderr32bit,
    Stderr64bit,
}

/// Parses the regex and replacement values of a `//@ normalize-*` directive, in the format:
/// ```text
/// "REGEX" -> "REPLACEMENT"
/// ```
fn parse_normalize_rule(raw_value: &str) -> Option<(String, String)> {
    // FIXME: Support escaped double-quotes in strings.
    let captures = static_regex!(
        r#"(?x) # (verbose mode regex)
        ^
        "(?<regex>[^"]*)"       # "REGEX"
        \s+->\s+                # ->
        "(?<replacement>[^"]*)" # "REPLACEMENT"
        $
        "#
    )
    .captures(raw_value)?;
    let regex = captures["regex"].to_owned();
    let replacement = captures["replacement"].to_owned();
    // A `\n` sequence in the replacement becomes an actual newline.
    // FIXME: Do unescaping in a less ad-hoc way, and perhaps support escaped
    // backslashes and double-quotes.
    let replacement = replacement.replace("\\n", "\n");
    Some((regex, replacement))
}

/// Given an llvm version string that looks like `1.2.3-rc1`, extract as semver. Note that this
/// accepts more than just strict `semver` syntax (as in `major.minor.patch`); this permits omitting
/// minor and patch version components so users can write e.g. `//@ min-llvm-version: 19` instead of
/// having to write `//@ min-llvm-version: 19.0.0`.
///
/// Currently panics if the input string is malformed, though we really should not use panic as an
/// error handling strategy.
///
/// FIXME(jieyouxu): improve error handling
pub(crate) fn extract_llvm_version(version: &str) -> Version {
    // The version substring we're interested in usually looks like the `1.2.3`, without any of the
    // fancy suffix like `-rc1` or `meow`.
    let version = version.trim();
    let uninterested = |c: char| !c.is_ascii_digit() && c != '.';
    let version_without_suffix = match version.split_once(uninterested) {
        Some((prefix, _suffix)) => prefix,
        None => version,
    };

    let components: Vec<u64> = version_without_suffix
        .split('.')
        .map(|s| s.parse().expect("llvm version component should consist of only digits"))
        .collect();

    match &components[..] {
        [major] => Version::new(*major, 0, 0),
        [major, minor] => Version::new(*major, *minor, 0),
        [major, minor, patch] => Version::new(*major, *minor, *patch),
        _ => panic!("malformed llvm version string, expected only 1-3 components: {version}"),
    }
}

pub(crate) fn extract_llvm_version_from_binary(binary_path: &str) -> Option<Version> {
    let output = Command::new(binary_path).arg("--version").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let version = String::from_utf8(output.stdout).ok()?;
    for line in version.lines() {
        if let Some(version) = line.split("LLVM version ").nth(1) {
            return Some(extract_llvm_version(version));
        }
    }
    None
}

/// Takes a directive of the form `"<version1> [- <version2>]"`, returns the numeric representation
/// of `<version1>` and `<version2>` as tuple: `(<version1>, <version2>)`.
///
/// If the `<version2>` part is omitted, the second component of the tuple is the same as
/// `<version1>`.
fn extract_version_range<'a, F, VersionTy: Clone>(
    line: &'a str,
    parse: F,
) -> Option<(VersionTy, VersionTy)>
where
    F: Fn(&'a str) -> Option<VersionTy>,
{
    let mut splits = line.splitn(2, "- ").map(str::trim);
    let min = splits.next().unwrap();
    if min.ends_with('-') {
        return None;
    }

    let max = splits.next();

    if min.is_empty() {
        return None;
    }

    let min = parse(min)?;
    let max = match max {
        Some("") => return None,
        Some(max) => parse(max)?,
        _ => min.clone(),
    };

    Some((min, max))
}

pub(crate) fn make_test_description(
    config: &Config,
    cache: &DirectivesCache,
    name: String,
    filterable_path: &Utf8Path,
    file_directives: &FileDirectives<'_>,
    variant: &TestVariant,
    poisoned: &mut bool,
    aux_props: &mut AuxProps,
) -> CollectedTestDesc {
    let mut ignore_message: Option<Cow<'static, str>> = None;
    let mut should_fail = false;

    // Perform a per-file (rather than per-line) ignore decision to skip running debuginfo tests
    // if we don't have a debugger for them available.
    // We do this to materialize debuginfo tests for each debugger and explicitly ignore
    // the variants that are not supported in our environment.
    if let Some(debugger) = variant.debugger.as_ref() {
        match debugger {
            Debugger::Cdb => {
                if let Some(msg) = check_cdb_support(config) {
                    ignore_message = Some(Cow::Owned(msg));
                }
            }
            Debugger::Gdb => {
                if let Some(msg) = check_gdb_support(config) {
                    ignore_message = Some(Cow::Owned(msg));
                }
            }
            Debugger::Lldb => {
                if let Some(msg) = check_lldb_support(config) {
                    ignore_message = Some(Cow::Owned(msg));
                }
            }
        }
    }

    if ignore_message.is_none() {
        // Scan through the test file to handle `ignore-*`, `only-*`, and `needs-*` directives.
        iter_directives(config, file_directives, |ln| -> Result<(), !> {
            if !ln.applies_to_test_revision(variant.revision()) {
                return Ok(());
            }

            // Parse `aux-*` directives, for use by up-to-date checks.
            parse_and_update_aux(config, ln, aux_props);

            macro_rules! decision {
                ($e:expr) => {
                    match $e {
                        IgnoreDecision::Ignore { reason } => {
                            ignore_message = Some(reason.into());
                        }
                        IgnoreDecision::Error { message } => {
                            error!("{message} at {}", ln.location);
                            *poisoned = true;
                            return Ok(());
                        }
                        IgnoreDecision::Continue => {}
                    }
                };
            }

            decision!(cfg::handle_ignore(&cache.cfg_conditions, ln));
            decision!(cfg::handle_only(&cache.cfg_conditions, ln));
            decision!(needs::handle_needs(&cache.needs, config, ln));
            decision!(ignore_llvm(config, ln));
            decision!(ignore_backends(config, ln));
            decision!(needs_backends(config, ln));
            decision!(ignore_unsupported_backend_target(config, ln));
            decision!(ignore_cdb(config, variant, ln));
            decision!(ignore_gdb(config, variant, ln));
            decision!(ignore_lldb(config, variant, ln));
            decision!(ignore_parallel_frontend(config, ln));

            if config.target == "wasm32-unknown-unknown"
                && config.parse_name_directive(ln, directives::CHECK_RUN_RESULTS)
            {
                decision!(IgnoreDecision::Ignore {
                    reason: "ignored on WASM as the run results cannot be checked there".into(),
                });
            }

            should_fail |= config.parse_name_directive(ln, "should-fail");

            Ok(())
        });
    }

    // The `should-fail` annotation doesn't apply to pretty tests,
    // since we run the pretty printer across all tests by default.
    // If desired, we could add a `should-fail-pretty` annotation.
    let should_fail = if should_fail && config.mode != TestMode::Pretty {
        ShouldFail::Yes
    } else {
        ShouldFail::No
    };

    CollectedTestDesc {
        name,
        filterable_path: filterable_path.to_owned(),
        ignore_message,
        should_fail,
    }
}

/// Returns `None` if CDB is available, otherwise returns an ignore message.
fn check_cdb_support(config: &Config) -> Option<String> {
    if config.cdb.is_none() { Some("cdb is not available".to_string()) } else { None }
}

/// Returns `None` if GDB is available, otherwise returns an ignore message.
fn check_gdb_support(config: &Config) -> Option<String> {
    if config.gdb_version.is_none() {
        return Some("gdb is not available".to_string());
    }

    if config.matches_env("msvc") {
        return Some("gdb tests do not run on msvc".to_string());
    }

    if config.remote_test_client.is_some() && !config.target.contains("android") {
        return Some("gdb tests are not available when testing with remote".to_string());
    }
    None
}

/// Returns `None` if LLDB is available, otherwise returns an ignore message.
fn check_lldb_support(config: &Config) -> Option<String> {
    if config.lldb.is_none() { Some("lldb is not available".to_string()) } else { None }
}

fn ignore_cdb(config: &Config, variant: &TestVariant, line: &DirectiveLine<'_>) -> IgnoreDecision {
    if variant.debugger != Some(Debugger::Cdb) {
        return if line.name == "only-cdb" {
            IgnoreDecision::Ignore { reason: "debugger is not cdb".to_string() }
        } else {
            IgnoreDecision::Continue
        };
    }

    if line.name == "ignore-cdb" {
        return IgnoreDecision::Ignore { reason: "debugger is cdb".to_string() };
    }

    if let Some(actual_version) = config.cdb_version {
        if line.name == "min-cdb-version"
            && let Some(DirectivePayload::Value(rest)) = line.payload
        {
            let min_version = extract_cdb_version(rest).unwrap_or_else(|| {
                panic!("couldn't parse version range: {:?}", rest);
            });

            // Ignore if actual version is smaller than the minimum
            // required version
            if actual_version < min_version {
                return IgnoreDecision::Ignore {
                    reason: format!("ignored when the CDB version is lower than {rest}"),
                };
            }
        }
    }
    IgnoreDecision::Continue
}

fn ignore_gdb(config: &Config, variant: &TestVariant, line: &DirectiveLine<'_>) -> IgnoreDecision {
    if variant.debugger != Some(Debugger::Gdb) {
        return if line.name == "only-gdb" {
            IgnoreDecision::Ignore { reason: "debugger is not gdb".to_string() }
        } else {
            IgnoreDecision::Continue
        };
    }

    if line.name == "ignore-gdb" {
        return IgnoreDecision::Ignore { reason: "debugger is gdb".to_string() };
    }

    if let Some(actual_version) = config.gdb_version {
        if line.name == "min-gdb-version"
            && let Some(DirectivePayload::Value(rest)) = line.payload
        {
            let (start_ver, end_ver) = extract_version_range(rest, extract_gdb_version)
                .unwrap_or_else(|| {
                    panic!("couldn't parse version range: {:?}", rest);
                });

            if start_ver != end_ver {
                panic!("Expected single GDB version")
            }
            // Ignore if actual version is smaller than the minimum
            // required version
            if actual_version < start_ver {
                return IgnoreDecision::Ignore {
                    reason: format!("ignored when the GDB version is lower than {rest}"),
                };
            }
        } else if line.name == "ignore-gdb-version"
            && let Some(DirectivePayload::Value(rest)) = line.payload
        {
            let (min_version, max_version) = extract_version_range(rest, extract_gdb_version)
                .unwrap_or_else(|| {
                    panic!("couldn't parse version range: {:?}", rest);
                });

            if max_version < min_version {
                panic!("Malformed GDB version range: max < min")
            }

            if actual_version >= min_version && actual_version <= max_version {
                if min_version == max_version {
                    return IgnoreDecision::Ignore {
                        reason: format!("ignored when the GDB version is {rest}"),
                    };
                } else {
                    return IgnoreDecision::Ignore {
                        reason: format!("ignored when the GDB version is between {rest}"),
                    };
                }
            }
        }
    }
    IgnoreDecision::Continue
}

fn ignore_lldb(config: &Config, variant: &TestVariant, line: &DirectiveLine<'_>) -> IgnoreDecision {
    if variant.debugger != Some(Debugger::Lldb) {
        return if line.name == "only-lldb" {
            IgnoreDecision::Ignore { reason: "debugger is not lldb".to_string() }
        } else {
            IgnoreDecision::Continue
        };
    }

    if line.name == "ignore-lldb" {
        return IgnoreDecision::Ignore { reason: "debugger is lldb".to_string() };
    }

    if let Some(actual_version) = &config.lldb_version {
        match (line.name, actual_version) {
            ("min-apple-lldb-version", LldbVersion::Apple(vers)) => {
                let Some(DirectivePayload::Value(rest)) = line.payload else {
                    return IgnoreDecision::Continue;
                };

                let LldbVersion::Apple(min_vers) = LldbVersion::apple_from_str(rest) else {
                    unreachable!()
                };

                if vers < &min_vers {
                    return IgnoreDecision::Ignore {
                        reason: format!(
                            "ignored when the Apple LLDB version is {}.{}.{}.{}",
                            vers[0], vers[1], vers[2], vers[3]
                        ),
                    };
                }
            }
            ("min-llvm-lldb-version", LldbVersion::Llvm(vers)) => {
                let Some(DirectivePayload::Value(rest)) = line.payload else {
                    return IgnoreDecision::Continue;
                };

                let LldbVersion::Llvm(min_vers) = LldbVersion::llvm_from_str(rest) else {
                    unreachable!()
                };

                if vers < &min_vers {
                    return IgnoreDecision::Ignore {
                        reason: format!(
                            "ignored when the LLDB version is {}.{}.{}",
                            vers.major, vers.minor, vers.patch
                        ),
                    };
                }
            }
            _ => {}
        };
    }
    IgnoreDecision::Continue
}

fn ignore_backends(config: &Config, line: &DirectiveLine<'_>) -> IgnoreDecision {
    if let Some(backends_to_ignore) = config.parse_name_value_directive(line, "ignore-backends") {
        for backend in backends_to_ignore.split_whitespace().map(|backend| match backend.parse() {
            Ok(backend) => backend,
            Err(error) => {
                panic!("invalid ignore-backends value `{backend}`: {error} at {}", line.location)
            }
        }) {
            if !config.bypass_ignore_backends && config.default_codegen_backend == backend {
                return IgnoreDecision::Ignore {
                    reason: format!("{} backend is marked as ignore", backend.as_str()),
                };
            }
        }
    }
    IgnoreDecision::Continue
}

fn needs_backends(config: &Config, line: &DirectiveLine<'_>) -> IgnoreDecision {
    if let Some(needed_backends) = config.parse_name_value_directive(line, "needs-backends") {
        if !needed_backends
            .split_whitespace()
            .map(|backend| match backend.parse() {
                Ok(backend) => backend,
                Err(error) => {
                    panic!("invalid needs-backends value `{backend}`: {error} at {}", line.location)
                }
            })
            .any(|backend| config.default_codegen_backend == backend)
        {
            return IgnoreDecision::Ignore {
                reason: format!(
                    "{} backend is not part of required backends",
                    config.default_codegen_backend.as_str()
                ),
            };
        }
    }
    IgnoreDecision::Continue
}

/// When using the GCC backend, ignore tests for which we did not find a libgccjit.so.
fn ignore_unsupported_backend_target(config: &Config, line: &DirectiveLine<'_>) -> IgnoreDecision {
    if config.default_codegen_backend != CodegenBackend::Gcc {
        return IgnoreDecision::Continue;
    }

    let Some(compile_flags) = config.parse_name_value_directive(line, "compile-flags") else {
        return IgnoreDecision::Continue;
    };

    // See if this line sets a `--target=...`
    let Some((_, rest)) = compile_flags.split_once("--target") else {
        return IgnoreDecision::Continue;
    };
    let Some(target) = rest.trim_start_matches([' ', '=']).split_whitespace().next() else {
        return IgnoreDecision::Continue;
    };

    if target != "x86_64-unknown-linux-gnu" {
        IgnoreDecision::Ignore {
            reason: format!(
                "backend `{}` cannot build for target `{target}`",
                config.default_codegen_backend.as_str()
            ),
        }
    } else {
        IgnoreDecision::Continue
    }
}

fn ignore_llvm(config: &Config, line: &DirectiveLine<'_>) -> IgnoreDecision {
    if let Some(needed_components) =
        config.parse_name_value_directive(line, "needs-llvm-components")
    {
        let components: HashSet<_> = config.llvm_components.split_whitespace().collect();
        if let Some(missing_component) = needed_components
            .split_whitespace()
            .find(|needed_component| !components.contains(needed_component))
        {
            if env::var_os("COMPILETEST_REQUIRE_ALL_LLVM_COMPONENTS").is_some() {
                panic!(
                    "missing LLVM component {missing_component}, \
                    and COMPILETEST_REQUIRE_ALL_LLVM_COMPONENTS is set: {}",
                    line.location
                );
            }
            return IgnoreDecision::Ignore {
                reason: format!("ignored when the {missing_component} LLVM component is missing"),
            };
        }
    }
    if let Some(actual_version) = &config.llvm_version {
        // Note that these `min` versions will check for not just major versions.

        if let Some(version_string) = config.parse_name_value_directive(line, "min-llvm-version") {
            let min_version = extract_llvm_version(&version_string);
            // Ignore if actual version is smaller than the minimum required version.
            if *actual_version < min_version {
                return IgnoreDecision::Ignore {
                    reason: format!(
                        "ignored when the LLVM version {actual_version} is older than {min_version}"
                    ),
                };
            }
        } else if let Some(version_string) =
            config.parse_name_value_directive(line, "max-llvm-major-version")
        {
            let max_version = extract_llvm_version(&version_string);
            // Ignore if actual major version is larger than the maximum required major version.
            if actual_version.major > max_version.major {
                return IgnoreDecision::Ignore {
                    reason: format!(
                        "ignored when the LLVM version ({actual_version}) is newer than major\
                        version {}",
                        max_version.major
                    ),
                };
            }
        } else if let Some(version_string) =
            config.parse_name_value_directive(line, "min-system-llvm-version")
        {
            let min_version = extract_llvm_version(&version_string);
            // Ignore if using system LLVM and actual version
            // is smaller the minimum required version
            if config.system_llvm && *actual_version < min_version {
                return IgnoreDecision::Ignore {
                    reason: format!(
                        "ignored when the system LLVM version {actual_version} is older than {min_version}"
                    ),
                };
            }
        } else if let Some(version_range) =
            config.parse_name_value_directive(line, "ignore-llvm-version")
        {
            // Syntax is: "ignore-llvm-version: <version1> [- <version2>]"
            let (v_min, v_max) =
                extract_version_range(&version_range, |s| Some(extract_llvm_version(s)))
                    .unwrap_or_else(|| {
                        panic!("couldn't parse version range: \"{version_range}\"");
                    });
            if v_max < v_min {
                panic!("malformed LLVM version range where {v_max} < {v_min}")
            }
            // Ignore if version lies inside of range.
            if *actual_version >= v_min && *actual_version <= v_max {
                if v_min == v_max {
                    return IgnoreDecision::Ignore {
                        reason: format!("ignored when the LLVM version is {actual_version}"),
                    };
                } else {
                    return IgnoreDecision::Ignore {
                        reason: format!(
                            "ignored when the LLVM version is between {v_min} and {v_max}"
                        ),
                    };
                }
            }
        } else if let Some(version_string) =
            config.parse_name_value_directive(line, "exact-llvm-major-version")
        {
            // Syntax is "exact-llvm-major-version: <version>"
            let version = extract_llvm_version(&version_string);
            if actual_version.major != version.major {
                return IgnoreDecision::Ignore {
                    reason: format!(
                        "ignored when the actual LLVM major version is {}, but the test only targets major version {}",
                        actual_version.major, version.major
                    ),
                };
            }
        }
    }
    IgnoreDecision::Continue
}

fn ignore_parallel_frontend(config: &Config, line: &DirectiveLine<'_>) -> IgnoreDecision {
    if config.parallel_frontend_enabled()
        && config.parse_name_directive(line, "ignore-parallel-frontend")
    {
        return IgnoreDecision::Ignore {
            reason: "ignored when the parallel frontend is enabled".into(),
        };
    }
    IgnoreDecision::Continue
}

enum IgnoreDecision {
    Ignore { reason: String },
    Continue,
    Error { message: String },
}

fn parse_edition_range(config: &Config, line: &DirectiveLine<'_>) -> Option<EditionRange> {
    let raw = config.parse_name_value_directive(line, "edition")?;

    // Edition range is half-open: `[lower_bound, upper_bound)`
    if let Some((lower_bound, upper_bound)) = raw.split_once("..") {
        Some(match (maybe_parse_edition(lower_bound), maybe_parse_edition(upper_bound)) {
            (Some(lower_bound), Some(upper_bound)) if upper_bound <= lower_bound => {
                fatal!(
                    "the left side of `//@ edition` cannot be greater than or equal to \
                    the right side at {}",
                    line.location
                );
            }
            (Some(lower_bound), Some(upper_bound)) => {
                EditionRange::Range { lower_bound, upper_bound }
            }
            (Some(lower_bound), None) => EditionRange::RangeFrom(lower_bound),
            (None, Some(_)) => {
                fatal!(
                    "`..edition` is not a supported range in `//@ edition` at {}",
                    line.location
                );
            }
            (None, None) => {
                fatal!("`..` is not a supported range in `//@ edition` at {}", line.location);
            }
        })
    } else {
        match maybe_parse_edition(&raw) {
            Some(edition) => Some(EditionRange::Exact(edition)),
            None => fatal!("empty value for `//@ edition` at {}", line.location),
        }
    }
}

fn maybe_parse_edition(mut input: &str) -> Option<Edition> {
    input = input.trim();
    if input.is_empty() {
        return None;
    }
    Some(parse_edition(input))
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum EditionRange {
    Exact(Edition),
    RangeFrom(Edition),
    /// Half-open range: `[lower_bound, upper_bound)`
    Range {
        lower_bound: Edition,
        upper_bound: Edition,
    },
}

impl EditionRange {
    fn edition_to_test(&self, requested: impl Into<Option<Edition>>) -> Edition {
        let min_edition = Edition::Year(2015);
        let requested = requested.into().unwrap_or(min_edition);

        match *self {
            EditionRange::Exact(exact) => exact,
            EditionRange::RangeFrom(lower_bound) => {
                if requested >= lower_bound {
                    requested
                } else {
                    lower_bound
                }
            }
            EditionRange::Range { lower_bound, upper_bound } => {
                if requested >= lower_bound && requested < upper_bound {
                    requested
                } else {
                    lower_bound
                }
            }
        }
    }
}

fn split_flags(flags: &str) -> Vec<String> {
    // Individual flags can be single-quoted to preserve spaces; see
    // <https://github.com/rust-lang/rust/pull/115948/commits/957c5db6>.
    // FIXME(#147955): Replace this ad-hoc quoting with an escape/quote system that
    // is closer to what actual shells do, so that it's more flexible and familiar.
    flags
        .split('\'')
        .enumerate()
        .flat_map(|(i, f)| if i % 2 == 1 { vec![f] } else { f.split_whitespace().collect() })
        .map(move |s| s.to_owned())
        .collect::<Vec<_>>()
}
