//! This module facilitates the tracking system for major changes made to the bootstrap,
//! with the goal of keeping developers synchronized with important modifications in
//! the bootstrap.

use std::fmt::Display;

#[cfg(test)]
mod tests;

#[derive(Clone, Debug)]
pub struct ChangeInfo {
    /// Represents the ID of PR caused major change on bootstrap.
    pub change_id: usize,
    pub severity: ChangeSeverity,
    /// Provides a short summary of the change that will guide developers
    /// on "how to handle/behave" in response to the changes.
    pub summary: &'static str,
}

#[derive(Clone, Debug)]
pub enum ChangeSeverity {
    /// Used when build configurations continue working as before.
    Info,
    /// Used when the default value of an option changes, or support for an option is removed entirely,
    /// potentially requiring developers to update their build configurations.
    Warning,
}

impl Display for ChangeSeverity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ChangeSeverity::Info => write!(f, "INFO"),
            ChangeSeverity::Warning => write!(f, "WARNING"),
        }
    }
}

pub fn find_recent_config_change_ids(current_id: usize) -> &'static [ChangeInfo] {
    if let Some(index) =
        CONFIG_CHANGE_HISTORY.iter().position(|config| config.change_id == current_id)
    {
        // Skip the current_id and IDs before it
        &CONFIG_CHANGE_HISTORY[index + 1..]
    } else {
        // If the current change-id is greater than the most recent one, return
        // an empty list (it may be due to switching from a recent branch to an
        // older one); otherwise, return the full list (assuming the user provided
        // the incorrect change-id by accident).
        if let Some(config) = CONFIG_CHANGE_HISTORY.iter().max_by_key(|config| config.change_id)
            && current_id > config.change_id
        {
            return &[];
        }

        CONFIG_CHANGE_HISTORY
    }
}

pub fn human_readable_changes(changes: &[ChangeInfo]) -> String {
    let mut message = String::new();

    for change in changes {
        message.push_str(&format!("  [{}] {}\n", change.severity, change.summary));
        message.push_str(&format!(
            "    - PR Link https://github.com/rust-lang/rust/pull/{}\n",
            change.change_id
        ));
    }

    message
}

/// Keeps track of major changes made to the bootstrap configuration.
///
/// If you make any major changes (such as adding new values or changing default values),
/// please ensure adding `ChangeInfo` to the end (because the list must be sorted by the merge date)
/// of this list.
pub const CONFIG_CHANGE_HISTORY: &[ChangeInfo] = &[
    ChangeInfo {
        change_id: 115898,
        severity: ChangeSeverity::Info,
        summary: "Implementation of this change-tracking system. Ignore this.",
    },
    ChangeInfo {
        change_id: 116998,
        severity: ChangeSeverity::Info,
        summary: "Removed android-ndk r15 support in favor of android-ndk r25b.",
    },
    ChangeInfo {
        change_id: 117435,
        severity: ChangeSeverity::Info,
        summary: "New option `rust.parallel-compiler` added to config.toml.",
    },
    ChangeInfo {
        change_id: 116881,
        severity: ChangeSeverity::Warning,
        summary: "Default value of `download-ci-llvm` was changed for `codegen` profile.",
    },
    ChangeInfo {
        change_id: 117813,
        severity: ChangeSeverity::Info,
        summary: "Use of the `if-available` value for `download-ci-llvm` is deprecated; prefer using the new `if-unchanged` value.",
    },
    ChangeInfo {
        change_id: 116278,
        severity: ChangeSeverity::Info,
        summary: "The `rust.use-lld` configuration now has different options ('external'/true or 'self-contained'), and its behaviour has changed.",
    },
    ChangeInfo {
        change_id: 118703,
        severity: ChangeSeverity::Info,
        summary: "Removed rust.run_dsymutil and dist.gpg_password_file config options, as they were unused.",
    },
    ChangeInfo {
        change_id: 119124,
        severity: ChangeSeverity::Warning,
        summary: "rust-analyzer-proc-macro-srv is no longer enabled by default. To build it, you must either enable it in the configuration or explicitly invoke it with x.py.",
    },
    ChangeInfo {
        change_id: 119373,
        severity: ChangeSeverity::Info,
        summary: "The dist.missing-tools config option was deprecated, as it was unused. If you are using it, remove it from your config, it will be removed soon.",
    },
    ChangeInfo {
        change_id: 102579,
        severity: ChangeSeverity::Warning,
        summary: "A new `optimized-compiler-builtins` option has been introduced. Whether to build llvm's `compiler-rt` from source is no longer implicitly controlled by git state. See the PR for more details.",
    },
    ChangeInfo {
        change_id: 120348,
        severity: ChangeSeverity::Info,
        summary: "New option `target.<triple>.codegen-backends` added to config.toml.",
    },
    ChangeInfo {
        change_id: 121203,
        severity: ChangeSeverity::Info,
        summary: "A new `rust.frame-pointers` option has been introduced and made the default in the compiler and codegen profiles.",
    },
    ChangeInfo {
        change_id: 121278,
        severity: ChangeSeverity::Warning,
        summary: "The \"codegen\"/\"llvm\" profile has been removed and replaced with \"compiler\", use it instead for the same behavior.",
    },
    ChangeInfo {
        change_id: 118724,
        severity: ChangeSeverity::Info,
        summary: "`x install` now skips providing tarball sources (under 'build/dist' path) to speed up the installation process.",
    },
    ChangeInfo {
        change_id: 121976,
        severity: ChangeSeverity::Info,
        summary: "A new `bootstrap-cache-path` option has been introduced which can be utilized to modify the cache path for bootstrap.",
    },
    ChangeInfo {
        change_id: 122108,
        severity: ChangeSeverity::Info,
        summary: "a new `target.*.runner` option is available to specify a wrapper executable required to run tests for a target",
    },
    ChangeInfo {
        change_id: 117458,
        severity: ChangeSeverity::Info,
        summary: "New option `rust.llvm-bitcode-linker` that will build the llvm-bitcode-linker.",
    },
    ChangeInfo {
        change_id: 121754,
        severity: ChangeSeverity::Warning,
        summary: "`rust.split-debuginfo` has been moved to `target.<triple>.split-debuginfo` and its default value is determined for each target individually.",
    },
    ChangeInfo {
        change_id: 123711,
        severity: ChangeSeverity::Warning,
        summary: "The deprecated field `changelog-seen` has been removed. Using that field in `config.toml` from now on will result in breakage.",
    },
    ChangeInfo {
        change_id: 124501,
        severity: ChangeSeverity::Info,
        summary: "New option `build.lldb` that will override the default lldb binary path used in debuginfo tests",
    },
    ChangeInfo {
        change_id: 123337,
        severity: ChangeSeverity::Info,
        summary: r#"The compiler profile now defaults to rust.debuginfo-level = "line-tables-only""#,
    },
    ChangeInfo {
        change_id: 124129,
        severity: ChangeSeverity::Warning,
        summary: "`rust.lld` has a new default value of `true` on `x86_64-unknown-linux-gnu`. Starting at stage1, `rust-lld` will thus be this target's default linker. No config changes should be necessary.",
    },
    ChangeInfo {
        change_id: 125535,
        severity: ChangeSeverity::Warning,
        summary: "Removed `dist.missing-tools` configuration as it was deprecated long time ago.",
    },
    ChangeInfo {
        change_id: 126701,
        severity: ChangeSeverity::Warning,
        summary: "`llvm.lld` is enabled by default for the dist profile. If set to false, `lld` will not be included in the dist build.",
    },
    ChangeInfo {
        change_id: 127913,
        severity: ChangeSeverity::Warning,
        summary: "`debug-logging` option has been removed from the default `tools` profile.",
    },
    ChangeInfo {
        change_id: 127866,
        severity: ChangeSeverity::Info,
        summary: "the `wasm-component-ld` tool is now built as part of `build.extended` and can be a member of `build.tools`",
    },
    ChangeInfo {
        change_id: 120593,
        severity: ChangeSeverity::Info,
        summary: "Removed android-ndk r25b support in favor of android-ndk r26d.",
    },
    ChangeInfo {
        change_id: 125181,
        severity: ChangeSeverity::Warning,
        summary: "For tarball sources, default value for `rust.channel` will be taken from `src/ci/channel` file.",
    },
    ChangeInfo {
        change_id: 125642,
        severity: ChangeSeverity::Info,
        summary: "New option `llvm.libzstd` to control whether llvm is built with zstd support.",
    },
    ChangeInfo {
        change_id: 128841,
        severity: ChangeSeverity::Warning,
        summary: "./x test --rustc-args was renamed to --compiletest-rustc-args as it only applies there. ./x miri --rustc-args was also removed.",
    },
    ChangeInfo {
        change_id: 129295,
        severity: ChangeSeverity::Info,
        summary: "The `build.profiler` option now tries to use source code from `download-ci-llvm` if possible, instead of checking out the `src/llvm-project` submodule.",
    },
    ChangeInfo {
        change_id: 129152,
        severity: ChangeSeverity::Info,
        summary: "New option `build.cargo-clippy` added for supporting the use of custom/external clippy.",
    },
    ChangeInfo {
        change_id: 129925,
        severity: ChangeSeverity::Warning,
        summary: "Removed `rust.split-debuginfo` as it was deprecated long time ago.",
    },
    ChangeInfo {
        change_id: 129176,
        severity: ChangeSeverity::Info,
        summary: "New option `llvm.enzyme` to control whether the llvm based autodiff tool (Enzyme) is built.",
    },
    ChangeInfo {
        change_id: 129473,
        severity: ChangeSeverity::Warning,
        summary: "`download-ci-llvm = true` now checks if CI llvm is available and has become the default for the compiler profile",
    },
    ChangeInfo {
        change_id: 130202,
        severity: ChangeSeverity::Info,
        summary: "'tools' and 'library' profiles switched `download-ci-llvm` option from `if-unchanged` to `true`.",
    },
    ChangeInfo {
        change_id: 130110,
        severity: ChangeSeverity::Info,
        summary: "New option `dist.vendor` added to control whether bootstrap should vendor dependencies for dist tarball.",
    },
    ChangeInfo {
        change_id: 130529,
        severity: ChangeSeverity::Info,
        summary: "If `llvm.download-ci-llvm` is not defined, it defaults to `true`.",
    },
    ChangeInfo {
        change_id: 131075,
        severity: ChangeSeverity::Info,
        summary: "New option `./x setup editor` added, replacing `./x setup vscode` and adding support for vim, emacs and helix.",
    },
    ChangeInfo {
        change_id: 131838,
        severity: ChangeSeverity::Info,
        summary: "Allow setting `--jobs` in config.toml with `build.jobs`.",
    },
    ChangeInfo {
        change_id: 131181,
        severity: ChangeSeverity::Info,
        summary: "New option `build.compiletest-diff-tool` that adds support for a custom differ for compiletest",
    },
    ChangeInfo {
        change_id: 131513,
        severity: ChangeSeverity::Info,
        summary: "New option `llvm.offload` to control whether the llvm offload runtime for GPU support is built. Implicitly enables the openmp runtime as dependency.",
    },
    ChangeInfo {
        change_id: 132282,
        severity: ChangeSeverity::Warning,
        summary: "Deprecated `rust.parallel_compiler` as the compiler now always defaults to being parallel (with 1 thread)",
    },
    ChangeInfo {
        change_id: 132494,
        severity: ChangeSeverity::Info,
        summary: "`download-rustc='if-unchanged'` is now a default option for library profile.",
    },
    ChangeInfo {
        change_id: 133207,
        severity: ChangeSeverity::Info,
        summary: "`rust.llvm-tools` is now enabled by default when no `config.toml` is provided.",
    },
    ChangeInfo {
        change_id: 133068,
        severity: ChangeSeverity::Warning,
        summary: "Revert `rust.download-rustc` global default to `false` and only use `rust.download-rustc = \"if-unchanged\"` default for library and tools profile. As alt CI rustc is built without debug assertions, `rust.debug-assertions = true` will now inhibit downloading CI rustc.",
    },
    ChangeInfo {
        change_id: 133853,
        severity: ChangeSeverity::Info,
        summary: "`build.vendor` is now enabled by default for dist/tarball sources when 'vendor' directory and '.cargo/config.toml' file are present.",
    },
    ChangeInfo {
        change_id: 134809,
        severity: ChangeSeverity::Warning,
        summary: "compiletest now takes `--no-capture` instead of `--nocapture`; bootstrap now accepts `--no-capture` as an argument to test commands directly",
    },
    ChangeInfo {
        change_id: 134650,
        severity: ChangeSeverity::Warning,
        summary: "Removed `rust.parallel-compiler` as it was deprecated in #132282 long time ago.",
    },
    ChangeInfo {
        change_id: 135326,
        severity: ChangeSeverity::Warning,
        summary: "It is now possible to configure `optimized-compiler-builtins` for per target.",
    },
    ChangeInfo {
        change_id: 135281,
        severity: ChangeSeverity::Warning,
        summary: "Some stamp names in the build artifacts may have changed slightly (e.g., from `llvm-finished-building` to `.llvm-stamp`).",
    },
    ChangeInfo {
        change_id: 135729,
        severity: ChangeSeverity::Info,
        summary: "Change the compiler profile to default to rust.debug-assertions = true",
    },
    ChangeInfo {
        change_id: 135832,
        severity: ChangeSeverity::Info,
        summary: "Rustdoc now respects the value of rust.lto.",
    },
    ChangeInfo {
        change_id: 136941,
        severity: ChangeSeverity::Info,
        summary: "The llvm.ccache option has moved to build.ccache. llvm.ccache is now deprecated.",
    },
    ChangeInfo {
        change_id: 137170,
        severity: ChangeSeverity::Info,
        summary: "It is now possible to configure `jemalloc` for each target",
    },
    ChangeInfo {
        change_id: 137215,
        severity: ChangeSeverity::Info,
        summary: "Added `build.test-stage = 2` to 'tools' profile defaults",
    },
    ChangeInfo {
        change_id: 137220,
        severity: ChangeSeverity::Info,
        summary: "`rust.channel` now supports \"auto-detect\" to load the channel from `src/ci/channel`",
    },
    ChangeInfo {
        change_id: 137723,
        severity: ChangeSeverity::Info,
        summary: "The rust.description option has moved to build.description and rust.description is now deprecated.",
    },
    ChangeInfo {
        change_id: 138051,
        severity: ChangeSeverity::Info,
        summary: "There is now a new `gcc` config section that can be used to download GCC from CI using `gcc.download-ci-gcc = true`",
    },
    ChangeInfo {
        change_id: 126856,
        severity: ChangeSeverity::Warning,
        summary: "Removed `src/tools/rls` tool as it was deprecated long time ago.",
    },
    ChangeInfo {
        change_id: 137147,
        severity: ChangeSeverity::Info,
        summary: "Added new option `build.exclude` which works the same way as `--exclude` flag on `x`.",
    },
    ChangeInfo {
        change_id: 137081,
        severity: ChangeSeverity::Warning,
        summary: "The default configuration filename has changed from `config.toml` to `bootstrap.toml`. `config.toml` is deprecated but remains supported for backward compatibility.",
    },
    ChangeInfo {
        change_id: 138986,
        severity: ChangeSeverity::Info,
        summary: "You can now use `change-id = \"ignore\"` to suppress `change-id ` warnings in the console.",
    },
    ChangeInfo {
        change_id: 139386,
        severity: ChangeSeverity::Info,
        summary: "Added a new option `build.compiletest-use-stage0-libtest` to force `compiletest` to use the stage 0 libtest.",
    },
    ChangeInfo {
        change_id: 138934,
        severity: ChangeSeverity::Info,
        summary: "Added new option `include` to create config extensions.",
    },
    ChangeInfo {
        change_id: 140438,
        severity: ChangeSeverity::Info,
        summary: "Added a new option `rust.debug-assertions-tools` to control debug assertions for tools.",
    },
    ChangeInfo {
        change_id: 140732,
        severity: ChangeSeverity::Info,
        summary: "`./x run` now supports running in-tree `rustfmt`, e.g., `./x run rustfmt -- --check /path/to/file.rs`.",
    },
    ChangeInfo {
        change_id: 119899,
        severity: ChangeSeverity::Warning,
        summary: "Stage0 library no longer matches the in-tree library, which means stage1 compiler now uses the beta library.",
    },
    ChangeInfo {
        change_id: 141970,
        severity: ChangeSeverity::Info,
        summary: "Added new bootstrap flag `--skip-std-check-if-no-download-rustc` that skips std checks when download-rustc is unavailable. Mainly intended for developers to reduce RA overhead.",
    },
    ChangeInfo {
        change_id: 142379,
        severity: ChangeSeverity::Info,
        summary: "Added new option `tool.TOOL_NAME.features` to specify the features to compile a tool with",
    },
    ChangeInfo {
        change_id: 142581,
        severity: ChangeSeverity::Warning,
        summary: "It is no longer possible to `x build` with stage 0. All build commands have to be on stage 1+.",
    },
    ChangeInfo {
        change_id: 143175,
        severity: ChangeSeverity::Info,
        summary: "It is no longer possible to combine `rust.lld = true` with configuring external LLVM using `llvm.llvm-config`.",
    },
    ChangeInfo {
        change_id: 143255,
        severity: ChangeSeverity::Warning,
        summary: "`rust.lld` is no longer enabled by default for the dist profile.",
    },
    ChangeInfo {
        change_id: 143251,
        severity: ChangeSeverity::Info,
        summary: "Added new option `build.tidy-extra-checks` to specify a default value for the --extra-checks cli flag.",
    },
    ChangeInfo {
        change_id: 143493,
        severity: ChangeSeverity::Warning,
        summary: "The `spellcheck:fix` tidy extra check argument has been removed, use `--bless` instead",
    },
    ChangeInfo {
        change_id: 143048,
        severity: ChangeSeverity::Warning,
        summary: "The default check stage has been changed to 1. It is no longer possible to `x check` with stage 0. All check commands have to be on stage 1+. Bootstrap tools can now also only be checked for the host target.",
    },
    ChangeInfo {
        change_id: 143577,
        severity: ChangeSeverity::Warning,
        summary: "`download-rustc` has been temporarily disabled for the library profile due to implementation bugs (see #142505).",
    },
    ChangeInfo {
        change_id: 143398,
        severity: ChangeSeverity::Info,
        summary: "The --extra-checks flag now supports prefixing any check with `auto:` to only run it if relevant files are modified",
    },
    ChangeInfo {
        change_id: 143785,
        severity: ChangeSeverity::Info,
        summary: "A --compile-time-deps flag has been added to reduce the time it takes rust-analyzer to start",
    },
    ChangeInfo {
        change_id: 143733,
        severity: ChangeSeverity::Info,
        summary: "Option `tool.TOOL_NAME.features` now works on any subcommand, not just `build`.",
    },
    ChangeInfo {
        change_id: 143630,
        severity: ChangeSeverity::Warning,
        summary: "The current `./x suggest` implementation has been removed due to it being quite broken and a lack of maintenance bandwidth, with no prejudice against re-implementing it in a more maintainable form.",
    },
    ChangeInfo {
        change_id: 143926,
        severity: ChangeSeverity::Warning,
        summary: "Removed `rust.description` and `llvm.ccache` as it was deprecated in #137723 and #136941 long time ago.",
    },
    ChangeInfo {
        change_id: 144675,
        severity: ChangeSeverity::Warning,
        summary: "Added `build.compiletest-allow-stage0` flag instead of `COMPILETEST_FORCE_STAGE0` env var, and reject running `compiletest` self tests against stage 0 rustc unless explicitly allowed.",
    },
    ChangeInfo {
        change_id: 145011,
        severity: ChangeSeverity::Warning,
        summary: "It is no longer possible to `x doc` with stage 0. All doc commands have to be on stage 1+.",
    },
    ChangeInfo {
        change_id: 145295,
        severity: ChangeSeverity::Warning,
        summary: "The names of stageN directories in the build directory have been consolidated with the new (post-stage-0-redesign) staging scheme. Some tools and binaries might be located in a different build directory than before.",
    },
    ChangeInfo {
        change_id: 145131,
        severity: ChangeSeverity::Warning,
        summary: "It is no longer possible to `x clippy` with stage 0. All clippy commands have to be on stage 1+.",
    },
    ChangeInfo {
        change_id: 145256,
        severity: ChangeSeverity::Info,
        summary: "Added `--test-codegen-backend` CLI option for tests",
    },
    ChangeInfo {
        change_id: 145379,
        severity: ChangeSeverity::Info,
        summary: "Build/check now supports forwarding `--timings` flag to cargo.",
    },
    ChangeInfo {
        change_id: 145472,
        severity: ChangeSeverity::Warning,
        summary: "It is no longer possible to `x dist` or `x install` with stage 0. All dist and install commands have to be on stage 1+.",
    },
    ChangeInfo {
        change_id: 143689,
        severity: ChangeSeverity::Info,
        summary: "The `optimized-compiler-builtins` option now accepts a path to an existing compiler-rt builtins library.",
    },
    ChangeInfo {
        change_id: 145876,
        severity: ChangeSeverity::Info,
        summary: "It is now possible to `check/build/dist` the standard stage 0 library if you use a stage0 rustc built from in-tree sources. This is useful for quickly cross-compiling the standard library. You have to enable build.local-rebuild for this to work.",
    },
    ChangeInfo {
        change_id: 145663,
        severity: ChangeSeverity::Warning,
        summary: "It is no longer possible to `x test` with stage 0, except for running compiletest and opting into `build.compiletest-allow-stage0`.",
    },
    ChangeInfo {
        change_id: 145976,
        severity: ChangeSeverity::Info,
        summary: "Added a new option `rust.break-on-ice` to control if internal compiler errors cause a debug break on Windows.",
    },
    ChangeInfo {
        change_id: 146435,
        severity: ChangeSeverity::Info,
        summary: "The default value of the `gcc.download-ci-gcc` option has been changed to `true`.",
    },
    ChangeInfo {
        change_id: 146458,
        severity: ChangeSeverity::Info,
        summary: "There is now a bootstrap option called `rust.parallel-frontend-threads`, which can be used to set the number of threads for the compiler frontend used during compilation of Rust code.",
    },
    ChangeInfo {
        change_id: 146663,
        severity: ChangeSeverity::Info,
        summary: "New option `build.windows-rc` that will override which resource compiler on Windows will be used to compile Rust.",
    },
    ChangeInfo {
        change_id: 147046,
        severity: ChangeSeverity::Warning,
        summary: "The `rust.use-lld` option has been renamed to `rust.bootstrap-override-lld`. Note that it only serves for overriding the linker used when building Rust code in bootstrap to be LLD.",
    },
    ChangeInfo {
        change_id: 146929,
        severity: ChangeSeverity::Info,
        summary: "`compiletest` is now always built with the stage 0 compiler, so `build.compiletest-use-stage0-libtest` has no effect.",
    },
    ChangeInfo {
        change_id: 147157,
        severity: ChangeSeverity::Warning,
        summary: "`rust.lld = true` no longer automatically causes the `x86_64-unknown-linux-gnu` target to default into using the self-contained LLD linker. This target now uses the LLD linker by default. To opt out, set `target.x86_64-unknown-linux-gnu.default-linker-linux-override = 'off'`.",
    },
    ChangeInfo {
        change_id: 147888,
        severity: ChangeSeverity::Info,
        summary: "`llvm.enzyme` now works with `download-ci-llvm=true`.",
    },
    ChangeInfo {
        change_id: 148636,
        severity: ChangeSeverity::Info,
        summary: "The `build.python` option is now respected on macOS (previously ignored and forced to be /usr/bin/python3).",
    },
    ChangeInfo {
        change_id: 148911,
        severity: ChangeSeverity::Warning,
        summary: "Flags from `*FLAGS*` (such as `RUSTFLAGS`) env. vars. now have precedence over rustflags set by bootstrap. Before, it was the other way around.",
    },
    ChangeInfo {
        change_id: 148763,
        severity: ChangeSeverity::Info,
        summary: "`yarn` is now used instead of `npm` to install dependencies for some extra tidy checks. Use `build.yarn` to manually specify the path to `yarn` (`build.npm` is no longer used).",
    },
    ChangeInfo {
        change_id: 148803,
        severity: ChangeSeverity::Info,
        summary: "The `-Zannotate-moves` option is now always enabled when building rustc, sysroot and tools.",
    },
    ChangeInfo {
        change_id: 148795,
        severity: ChangeSeverity::Info,
        summary: "New options `rust.rustflags` for all targets and per-target `rustflags` that will pass specified flags to rustc for all stages. Target-specific flags override global `rust.rustflags` ones.",
    },
    ChangeInfo {
        change_id: 149354,
        severity: ChangeSeverity::Info,
        summary: "New option `gcc.libgccjit-libs-dir` to specify which libgccjit.so to use per target.",
    },
    ChangeInfo {
        change_id: 148671,
        severity: ChangeSeverity::Info,
        summary: "New option `llvm.offload-clang-dir` to allow building an in-tree llvm offload and openmp runtime with an external clang.",
    },
    ChangeInfo {
        change_id: 153143,
        severity: ChangeSeverity::Warning,
        summary: "`x.py test --no-doc` is renamed to `--all-targets`. Additionally `--tests` is added which only executes unit and integration tests.",
    },
    ChangeInfo {
        change_id: 154508,
        severity: ChangeSeverity::Info,
        summary: "`x.py` stopped accepting partial argument names. Use full names to avoid errors.",
    },
    ChangeInfo {
        change_id: 154586,
        severity: ChangeSeverity::Info,
        summary: "New option `build.record_failed_tests_path` to store failed tests when passing `--record`. These can be rerun with `--rerun`.",
    },
    ChangeInfo {
        change_id: 154587,
        severity: ChangeSeverity::Info,
        summary: "New `--verbose-run-make-subprocess-output` flag for `x.py test` (defaults to true). Set `--verbose-run-make-subprocess-output=false` to suppress verbose subprocess output for passing run-make tests when using `--no-capture`.",
    },
    ChangeInfo {
        change_id: 158169,
        severity: ChangeSeverity::Info,
        summary: "New option `rust.compress-debuginfo` allows configuring whether Rust and C/C++ debuginfo should be compressed.",
    },
    ChangeInfo {
        change_id: 158912,
        severity: ChangeSeverity::Info,
        summary: "New config section `pgo` was introduced, to configure PGO profiling options. The `--rust-profile-use`/`--rust-profile-generate`/`--llvm-profile-use`/`--llvm-profile-generate` flags and the `rust.profile-use`/`rust.profile-generate` config options have been deprecated.",
    },
    ChangeInfo {
        change_id: 155617,
        severity: ChangeSeverity::Warning,
        summary: "`jemalloc` options are replaced with `override-allocator` which take allocator names such as `jemalloc`",
    },
    ChangeInfo {
        change_id: 159011,
        severity: ChangeSeverity::Info,
        summary: "A new `build.sde` configuration option has been added to support intrinsic-test.",
    },
    ChangeInfo {
        change_id: 159455,
        severity: ChangeSeverity::Warning,
        summary: "GDB and LLDB are no longer automatically discovered from the environment. If you want to use path discovery for them, you can opt in using `build.gdb = \"discover\"` or `build.lldb = \"discover\"`.",
    },
    ChangeInfo {
        change_id: 159878,
        severity: ChangeSeverity::Warning,
        summary: "Obsolete option `build.compiletest-use-stage0-libtest` has no effect and has been removed.",
    },
    ChangeInfo {
        change_id: 160142,
        severity: ChangeSeverity::Warning,
        summary: "The `rust.use-lld` option has been removed. Use `rust.bootstrap-override-lld` instead.",
    },
    ChangeInfo {
        change_id: 160100,
        severity: ChangeSeverity::Warning,
        summary: "The `override-allocator` option has been renamed: The global setting is now `build.allocator` and the per-target setting is `target.<target>.allocator`. It can now be set to 'system' to explicitly request the system allocator.",
    },
    ChangeInfo {
        change_id: 162423,
        severity: ChangeSeverity::Warning,
        summary: "You should now use `x install rust-src` instead of `x install src` to install the standard library source component. If you want to install it as part of a custom `build.tools` set, include `rust-src` in `build.tools.`",
    },
    ChangeInfo {
        change_id: 165034,
        severity: ChangeSeverity::Info,
        summary: "You can now specify rustc_perf as an external repository, using `build.rustc-perf-path = '/home/meower/my-rustc-perf'`",
    },
    ChangeInfo {
        change_id: 163731,
        severity: ChangeSeverity::Info,
        summary: "A new option `llvm.tpde` has been added to control whether the TPDE pass plugin should be built as an experimental alternative LLVM backend.",
    },
    ChangeInfo {
        change_id: 165707,
        severity: ChangeSeverity::Info,
        summary: "`low-priority` is now enabled by default aside from `bootstrap.dist.toml`, which is optimal for the overwhelming majority of situations.",
    },
    ChangeInfo {
        change_id: 166592,
        severity: ChangeSeverity::Info,
        summary: "The `rustc_perf_path` config option was moved from the `[build]` table to the new `[perf]` table.",
    },
    ChangeInfo {
        change_id: 166819,
        severity: ChangeSeverity::Info,
        summary: "`llvm.build-config` now also applies to LLD.",
    },
    ChangeInfo {
        change_id: 167262,
        severity: ChangeSeverity::Info,
        summary: "A new `llvm.bolt-ldflags` option has been added to pass linker flags to the LLVM build for BOLT profiling.",
    },
];
