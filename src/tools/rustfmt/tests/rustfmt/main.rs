//! Integration tests for rustfmt.

use std::env;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use rustfmt_config_proc_macro::{nightly_only_test, rustfmt_only_ci_test, stable_only_test};

/// Run the rustfmt executable with environment vars set and return its output.
/// If `input` is given, it is piped to the executable's stdin.
fn rustfmt_with_extra(
    args: &[&str],
    working_dir: Option<&str>,
    envs: &[(&str, &str)],
    input: Option<&str>,
) -> (String, String, i32) {
    let rustfmt_exe = env!("CARGO_BIN_EXE_rustfmt");
    let bin_dir = Path::new(rustfmt_exe).parent().unwrap();

    // Ensure the rustfmt binary runs from the local target dir.
    let path = env::var_os("PATH").unwrap_or_default();
    let mut paths = env::split_paths(&path).collect::<Vec<_>>();
    paths.insert(0, bin_dir.to_owned());
    let new_path = env::join_paths(paths).unwrap();
    let mut cmd = Command::new(rustfmt_exe);
    cmd.args(args)
        .env("PATH", new_path)
        .envs(envs.iter().copied());
    if let Some(working_dir) = working_dir {
        cmd.current_dir(working_dir);
    }
    cmd.stdin(if input.is_some() {
        Stdio::piped()
    } else {
        Stdio::null()
    });
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    match cmd.spawn().and_then(|mut child| {
        if let Some(input) = input {
            child.stdin.take().unwrap().write_all(input.as_bytes())?;
        }
        child.wait_with_output()
    }) {
        Ok(output) => (
            String::from_utf8(output.stdout).expect("utf-8"),
            String::from_utf8(output.stderr).expect("utf-8"),
            output.status.code().expect("should exit with a status"),
        ),
        Err(e) => panic!("failed to run `{cmd:?} {args:?}`: {e}"),
    }
}

fn rustfmt(args: &[&str]) -> (String, String, i32) {
    rustfmt_with_extra(args, None, &[], None)
}

#[test]
fn print_config_errors_on_unknown_option() {
    let args = &["--print-config", "unknown"];

    let (stdout, stderr, exit_code) = rustfmt(args);

    assert_eq!(&stdout, "");
    assert!(
        stderr.contains("Unknown print-config option"),
        "expected helpful error message, got: {stderr}"
    );
    assert_eq!(exit_code, 1);
}

#[test]
fn print_config_default() {
    let args = &["--print-config", "default"];
    let (stdout, stderr, exit_code) = rustfmt(args);

    assert!(
        stdout.contains("max_width = 100"),
        "expected stdout to contain a default config, got: {stdout}",
    );
    assert_eq!(&stderr, "");
    assert_eq!(exit_code, 0)
}

#[test]
fn print_config_errors_minimal_with_no_path() {
    let args = &["--print-config", "minimal"];

    let (stdout, stderr, exit_code) = rustfmt(args);

    assert_eq!(stdout, "");
    assert_eq!(
        stderr, "The `--print-config=minimal` option requires an output path to write to\n",
        "expected helpful error message, got: {stderr}"
    );
    assert_eq!(exit_code, 1)
}

#[test]
fn print_config_errors_minimal_without_input_file() {
    let args = &["--print-config", "minimal", "minimal.toml"];

    let (stdout, stderr, exit_code) = rustfmt(args);

    assert_eq!(&stdout, "");
    assert_eq!(
        stderr, "The `--print-config=minimal` option doesn't work with standard input.\n",
        "expected helpful error message, got: {stderr}"
    );
    assert_eq!(exit_code, 1);
}

#[rustfmt_only_ci_test]
#[test]
fn print_config_writes_to_file() {
    let out_file = tempfile::tempdir().unwrap().keep().join("minimal.toml");

    let args = &[
        "--config-path",
        Path::new("tests/config/disable_all_formatting.toml")
            .to_str()
            .unwrap(),
        "--print-config",
        "minimal",
        out_file.to_str().unwrap(),
        "src/shape.rs",
    ];

    let (stdout, stderr, exit_code) = rustfmt(args);

    assert_eq!(stderr, "");
    assert!(out_file.exists(), "stdout:\n{stdout}\nstderr:\n{stderr}");
    assert_eq!(exit_code, 0);
}

#[nightly_only_test]
fn this_file() -> String {
    let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let p = p.join("tests/rustfmt/main.rs");
    p.into_os_string().into_string().expect("assumes UTF-8 path")
}

// Can only run this test on nightly because the call to `file!` below
// will cause the root `rustfmt.toml` to be loaded, which sets nightly-only options.
#[nightly_only_test]
#[test]
fn print_config_merges_override_from_args() {
    let args = &[
        "--print-config",
        "current",
        // load the root `rustfmt.toml` (of rustfmt subtree)
        &this_file(),
        "--config=color=Never,edition=2018",
    ];

    let (stdout, stderr, exit_code) = rustfmt(args);

    assert_eq!(stderr, "");
    assert!(
        stdout.contains(r#"color = "Never""#) && stdout.contains(r#"edition = "2018""#),
        "expected overrides in stdout, got: {stdout}",
    );
    assert_eq!(exit_code, 0);
}

// Can only run this test on nightly because the call to `file!` below
// will cause the root `rustfmt.toml` to be loaded, which sets nightly-only options.
#[nightly_only_test]
#[test]
fn print_config_merges_multiple_overrides_from_args() {
    let args = &[
        "--print-config",
        "current",
        // load the root `rustfmt.toml` (of rustfmt subtree)
        &this_file(),
        "--config",
        "color=never,edition=2018",
        "--config",
        "color=always,format_strings=true",
    ];

    let (stdout, stderr, exit_code) = rustfmt(args);

    assert_eq!(stderr, "");
    assert!(
        stdout.contains(r#"color = "Always""#)
            && stdout.contains(r#"edition = "2018""#)
            && stdout.contains("format_strings = true"),
        "expected overrides in stdout, got: {stdout}",
    );
    assert_eq!(exit_code, 0);
}

#[stable_only_test]
#[test]
fn rustfmt_usage_text() {
    let args = ["--help"];
    let (stdout, _, exit_code) = rustfmt(&args);
    insta::assert_snapshot!(stdout, @"
    Format Rust code

    usage: rustfmt [options] <file>...

    Options:
            --check         Run in 'check' mode. Exits with 0 if input is
                            formatted correctly. Exits with 1 and prints a diff if
                            formatting is required.
            --emit [files|stdout]
                            What data to emit and how
            --backup        Backup any modified files.
            --config-path [Path for the configuration file]
                            Recursively searches the given path for the
                            rustfmt.toml config file. If not found reverts to the
                            input file path
            --edition [2015|2018|2021|2024]
                            Rust edition to use
            --color [always|never|auto]
                            Use colored output (if supported)
            --print-config [default|minimal|current] PATH
                            Dumps a default or minimal config to PATH. A minimal
                            config is the subset of the current config file used
                            for formatting the current program. `current` writes
                            to stdout current config as if formatting the file at
                            PATH.
        -l, --files-with-diff 
                            Prints the names of mismatched files that were
                            formatted. Prints the names of files that would be
                            formatted when used with `--check` mode.
            --config [key1=val1,key2=val2...]
                            Set options from command line. These settings take
                            priority over .rustfmt.toml
            --style-edition [2015|2018|2021|2024]
                            The edition of the Style Guide.
        -v, --verbose       Print verbose output
        -q, --quiet         Print less output
        -V, --version       Show version information
        -h, --help [=TOPIC] Show this message or help about a specific topic:
                            `config`
        @path               Read newline separated options from the file at `path`. Can be specified more than once.
    ");
    assert_eq!(exit_code, 0);
}

#[nightly_only_test]
#[test]
fn rustfmt_nightly_usage_text() {
    let args = ["--help"];
    let (stdout, _, exit_code) = rustfmt(&args);
    insta::assert_snapshot!(stdout, @"
    Format Rust code

    usage: rustfmt [options] <file>...

    Options:
            --check         Run in 'check' mode. Exits with 0 if input is
                            formatted correctly. Exits with 1 and prints a diff if
                            formatting is required.
            --emit [files|stdout|coverage|checkstyle|json]
                            What data to emit and how
            --backup        Backup any modified files.
            --config-path [Path for the configuration file]
                            Recursively searches the given path for the
                            rustfmt.toml config file. If not found reverts to the
                            input file path
            --edition [2015|2018|2021|2024]
                            Rust edition to use
            --color [always|never|auto]
                            Use colored output (if supported)
            --print-config [default|minimal|current] PATH
                            Dumps a default or minimal config to PATH. A minimal
                            config is the subset of the current config file used
                            for formatting the current program. `current` writes
                            to stdout current config as if formatting the file at
                            PATH.
        -l, --files-with-diff 
                            Prints the names of mismatched files that were
                            formatted. Prints the names of files that would be
                            formatted when used with `--check` mode.
            --config [key1=val1,key2=val2...]
                            Set options from command line. These settings take
                            priority over .rustfmt.toml
            --style-edition [2015|2018|2021|2024]
                            The edition of the Style Guide.
            --unstable-features 
                            Enables unstable features. Only available on nightly
                            channel.
            --file-lines JSON
                            Format specified line ranges. Run with
                            `--help=file-lines` for more detail (unstable).
            --error-on-unformatted 
                            Error if unable to get comments or string literals
                            within max_width, or they are left with trailing
                            whitespaces (unstable).
            --skip-children 
                            Don't reformat child modules (unstable).
        -v, --verbose       Print verbose output
        -q, --quiet         Print less output
        -V, --version       Show version information
        -h, --help [=TOPIC] Show this message or help about a specific topic:
                            `config` or `file-lines`
        @path               Read newline separated options from the file at `path`. Can be specified more than once.
    ");
    assert_eq!(exit_code, 0);
}

#[test]
fn mod_resolution_error_multiple_candidate_files() {
    // See also https://github.com/rust-lang/rustfmt/issues/5167
    let default_path = Path::new("tests/mod-resolver/issue-5167/src/a.rs");
    let secondary_path = Path::new("tests/mod-resolver/issue-5167/src/a/mod.rs");
    let error_message = format!(
        "file for module found at both {:?} and {:?}",
        default_path.canonicalize().unwrap(),
        secondary_path.canonicalize().unwrap(),
    );

    let args = ["tests/mod-resolver/issue-5167/src/lib.rs"];
    let (_stdout, stderr, exit_code) = rustfmt(&args);

    assert!(stderr.contains(&error_message));
    assert_eq!(exit_code, 1);
}

#[test]
fn mod_resolution_error_sibling_module_not_found() {
    let args = ["tests/mod-resolver/module-not-found/sibling_module/lib.rs"];
    let (_stdout, stderr, exit_code) = rustfmt(&args);

    // Module resolution fails because we're unable to find `a.rs` in the same directory as lib.rs
    assert!(stderr.contains("a.rs does not exist"));
    assert_eq!(exit_code, 1);
}

#[test]
fn mod_resolution_error_relative_module_not_found() {
    let args = ["tests/mod-resolver/module-not-found/relative_module/lib.rs"];
    let (_stdout, stderr, exit_code) = rustfmt(&args);

    // The file `./a.rs` and directory `./a` both exist.
    // Module resolution fails because we're unable to find `./a/b.rs`
    #[cfg(not(windows))]
    assert!(stderr.contains("a/b.rs does not exist"));
    #[cfg(windows)]
    assert!(stderr.contains("a\\b.rs does not exist"));
    assert_eq!(exit_code, 1);
}

#[test]
fn mod_resolution_error_path_attribute_does_not_exist() {
    let args = ["tests/mod-resolver/module-not-found/bad_path_attribute/lib.rs"];
    let (_stdout, stderr, exit_code) = rustfmt(&args);

    // The path attribute points to a file that does not exist
    assert!(stderr.contains("does_not_exist.rs does not exist"));
    assert_eq!(exit_code, 1);
}

#[test]
fn rustfmt_emits_error_on_line_overflow_true() {
    // See also https://github.com/rust-lang/rustfmt/issues/3164
    let args = [
        "--config",
        "error_on_line_overflow=true",
        "tests/cargo-fmt/source/issue_3164/src/main.rs",
    ];

    let (_stdout, stderr, exit_code) = rustfmt(&args);
    assert!(stderr.contains(
        "line formatted, but exceeded maximum width (maximum: 100 (see `max_width` option)"
    ));
    assert_eq!(exit_code, 1);
}

#[test]
#[allow(non_snake_case)]
fn dont_emit_ICE() {
    let file_args_pairs = [
        ("tests/target/cfg_if/bare-if-ice-5413.rs", vec![]),
        (
            "tests/target/crash-on-enum-generics/issue_6052.rs",
            vec!["--config=error_on_line_overflow=false"],
        ),
        ("tests/target/issue_5728.rs", vec![]),
        ("tests/target/issue_5729.rs", vec![]),
        ("tests/target/issue-5885.rs", vec![]),
        ("tests/target/issue_6082.rs", vec![]),
        ("tests/target/issue_6069.rs", vec![]),
        ("tests/target/issue-6105.rs", vec!["--edition=2021"]),
    ];

    let panic_re = regex::Regex::new("thread.*panicked").unwrap();
    for (file, mut args) in file_args_pairs {
        args.push(file);

        let (_stdout, stderr, exit_code) = rustfmt(&args);

        assert!(!panic_re.is_match(&stderr));
        assert_eq!(exit_code, 0);
    }
}

#[test]
fn rustfmt_emits_error_when_control_brace_style_is_always_next_line() {
    // See also https://github.com/rust-lang/rustfmt/issues/5912
    let args = [
        "--config=color=Never",
        "--config",
        "control_brace_style=AlwaysNextLine",
        "--config",
        "match_arm_blocks=false",
        "tests/target/issue_5912.rs",
    ];

    let (_stdout, stderr, exit_code) = rustfmt(&args);

    assert!(!stderr.contains("error[internal]: left behind trailing whitespace"));
    assert_eq!(exit_code, 0);
}

#[nightly_only_test]
#[test]
fn rustfmt_generates_no_error_if_failed_format_code_in_doc_comments() {
    // See also https://github.com/rust-lang/rustfmt/issues/6109

    let file = "tests/target/issue-6109.rs";
    let args = ["--config", "format_code_in_doc_comments=true", file];
    let (stdout, stderr, exit_code) = rustfmt(&args);

    assert!(stderr.is_empty());
    assert!(stdout.is_empty());
    assert_eq!(exit_code, 0);
}

#[test]
fn rustfmt_error_improvement_regarding_invalid_toml() {
    // See also https://github.com/rust-lang/rustfmt/issues/6302
    let invalid_toml_config = "tests/config/issue-6302.toml";
    let args = ["--config-path", invalid_toml_config];
    let (_stdout, stderr, exit_code) = rustfmt(&args);

    let toml_path = Path::new(invalid_toml_config).canonicalize().unwrap();
    let expected_error_message = format!("The file `{}` failed to parse", toml_path.display());

    assert!(stderr.contains(&expected_error_message));
    assert_eq!(exit_code, 1);
}

#[test]
fn config_path_walks_parent_directories_with_dir_name() {
    let src_dir = Path::new("tests/config/issue_4660/src");
    let src_file = src_dir.join("longhand_field_init.rs");
    let args = [
        "--config-path",
        &src_dir.to_str().unwrap(),
        "--check",
        "--files-with-diff",
        &src_file.to_str().unwrap(),
    ];

    let (stdout, stderr, exit_code) = rustfmt(&args);

    assert_eq!(stderr, "");
    assert_eq!(
        stdout,
        format!("{}\n", src_file.canonicalize().unwrap().display()),
        // this config sets `use_field_init_shorthand = true`
        "we should walk up to tests/config/issue_4660/rustfmt.toml"
    );
    assert_eq!(exit_code, 1);
}

// on unix [`std::env::home_dir`] reads the `HOME` env var.
#[cfg(unix)]
#[test]
fn config_path_searches_home_dir_when_dir_path_no_resolve() {
    // move the src file to a tempdir, since we'll search up from there looking for the config file
    // so we need to avoid using a path within this repo
    let new_src_dir = tempfile::tempdir().unwrap().keep();
    let src_file = Path::new("tests/config/issue_4660/src/with_spaces.rs");
    let new_src_path = new_src_dir.join("with_spaces.rs");
    let config_file = Path::new("tests/config/issue_4660/configs/rustfmt.hard_tabs.toml");
    let homedir_path = tempfile::tempdir().unwrap().keep();

    std::fs::copy(&config_file, homedir_path.join("rustfmt.toml")).unwrap();
    std::fs::copy(&src_file, &new_src_path).unwrap();

    let args = [
        "--check",
        "--files-with-diff",
        &new_src_path.to_str().unwrap(),
    ];
    let env = &[("HOME", homedir_path.to_str().unwrap())];

    let (stdout, stderr, exit_code) = rustfmt_with_extra(&args, None, env, None);

    assert_eq!(stderr, "");
    assert_eq!(
        stdout,
        format!("{}\n", new_src_path.canonicalize().unwrap().display()),
        "should search in HOME"
    );
    assert_eq!(exit_code, 1);
}

// The behaviour [`dirs::config_dir`] is os-dependent, so pick one and test to that.
#[cfg(target_os = "linux")]
#[test]
fn config_path_searches_config_dir_when_dir_path_no_resolve() {
    // move the src file to a tempdir, since we'll search up from there looking for the config file
    let new_src_dir = tempfile::tempdir().unwrap().keep();
    let src_file = Path::new("tests/config/issue_4660/src/with_spaces.rs");
    let new_src_path = new_src_dir.join("with_spaces.rs");
    let config_file = Path::new("tests/config/issue_4660/configs/rustfmt.hard_tabs.toml");
    let xdg_config_dir_path = tempfile::tempdir().unwrap().keep();
    let config_path = xdg_config_dir_path.join("rustfmt/rustfmt.toml");

    std::fs::create_dir(&config_path.parent().unwrap()).unwrap();
    std::fs::copy(&config_file, config_path).unwrap();
    std::fs::copy(&src_file, &new_src_path).unwrap();

    let args = [
        "--check",
        "--files-with-diff",
        &new_src_path.to_str().unwrap(),
    ];
    let env = &[("XDG_CONFIG_HOME", xdg_config_dir_path.to_str().unwrap())];

    let (stdout, stderr, exit_code) = rustfmt_with_extra(&args, None, env, None);

    assert_eq!(stderr, "");
    assert_eq!(
        stdout,
        format!("{}\n", new_src_path.canonicalize().unwrap().display()),
        "should search in XDG_CONFIG_HOME"
    );
    assert_eq!(exit_code, 1);
}

#[test]
fn config_path_errors_when_invalid_file_given() {
    let src_file = "not_a_file.rs";
    let config_file = "also_not_a_file.toml";
    let args = ["--config-path", &config_file, "--check", &src_file];

    let (stdout, stderr, exit_code) = rustfmt(&args);

    assert_eq!(
        stderr,
        format!(
            "Error: unable to find a config file for the given path: `{}`\n",
            Path::new(&config_file).display(),
        )
    );
    assert_eq!(stdout, "");
    assert_eq!(exit_code, 1);
}

#[test]
fn rustfmt_allow_not_a_dir_errors() {
    // See also https://github.com/rust-lang/rustfmt/pull/6624

    // To get a proper test, we need to make sure that neither the working dir
    // nor the input file have a "rustfmt.toml" file in any ancestor dirs. Since
    // this project has a "rustfmt.toml" in the root dir, we can't use a temp
    // dir in the target/ dir, which includes the directory given by
    // CARGO_TARGET_TMPDIR. Thus, we need the OS-specific temp dir which is
    // closer to the "root" directory which is less likely to have a
    // "rustfmt.toml".
    let fake_home = tempfile::tempdir().unwrap();
    let fake_home_str = fake_home.path().to_str().unwrap();

    // create .config file
    let dot_config_file = fake_home.path().join(".config");
    let _ = File::create(dot_config_file).unwrap();

    // create empty.rs
    let empty_rs = fake_home.path().join("empty.rs");
    let _ = File::create(&empty_rs).unwrap();

    let args = [empty_rs.to_str().unwrap()];
    let envs = &[("HOME", fake_home_str)];
    let (stdout, stderr, exit_code) = rustfmt_with_extra(&args, Some(fake_home_str), envs, None);

    // Should pass without any errors
    assert_eq!(stdout, "");
    assert_eq!(stderr, "");
    assert_eq!(exit_code, 0);
}

// On nightly we'll try to parse `cfg_select! {}`, but on stable rustfmt won't
// format macros with braces. This doesn't need a `#[nightly_only_test]` annotation.
#[test]
fn cfg_select_parser_recovery_ice_7087() {
    // See also https://github.com/rust-lang/rustfmt/issues/7087
    let source = "cfg_select! { true => { fn foo {} } }\n";
    let panic_re = regex::Regex::new("thread.*panicked").unwrap();

    let (stdout, stderr, exit_code) = rustfmt_with_extra(&[], None, &[], Some(source));

    assert!(!panic_re.is_match(&stderr));
    // Invalid arm should cause `cfg_select!` to be re-emitted unmodified.
    assert_eq!(source, stdout);
    assert_eq!(exit_code, 0);
}

#[test]
fn test_args_file_all_args() {
    let src_file = Path::new("tests/rustfmt/sources/args_file/space_indents.rs");
    let args_file = Path::new("tests/rustfmt/sources/args_file/args_full_tab_indent");
    let args = &[
        &format!("@{}", args_file.to_str().unwrap()),
        src_file.to_str().unwrap(),
    ];

    let (stdout, stderr, exit_code) = rustfmt(args);

    assert_eq!(stderr, "");
    assert_eq!(
        stdout,
        format!("{}\n", src_file.canonicalize().unwrap().display()),
    );
    assert_eq!(exit_code, 1);
}

#[test]
fn test_args_file_merge_with_cmd_args() {
    let src_file = Path::new("tests/rustfmt/sources/args_file/space_indents.rs");
    let args_file = Path::new("tests/rustfmt/sources/args_file/args_tab_indent");
    let args = &[
        "--check",
        "--files-with-diff",
        &format!("@{}", args_file.to_str().unwrap()),
        src_file.to_str().unwrap(),
    ];

    let (stdout, stderr, exit_code) = rustfmt(args);

    assert_eq!(stderr, "");
    assert_eq!(
        stdout,
        format!("{}\n", src_file.canonicalize().unwrap().display()),
    );
    assert_eq!(exit_code, 1);
}

#[test]
fn test_args_file_multiple_files_merged() {
    let first_src_file = Path::new("tests/rustfmt/sources/args_file/space_indents.rs");
    let second_src_file = Path::new("tests/rustfmt/sources/args_file/hex_lowercase.rs");
    let first_args_file = Path::new("tests/rustfmt/sources/args_file/args_tab_indent");
    let second_args_file = Path::new("tests/rustfmt/sources/args_file/args_hex_uppercase");
    let args = &[
        "--check",
        "--files-with-diff",
        &format!("@{}", first_args_file.to_str().unwrap()),
        &format!("@{}", second_args_file.to_str().unwrap()),
        first_src_file.to_str().unwrap(),
        second_src_file.to_str().unwrap(),
    ];

    let (stdout, stderr, exit_code) = rustfmt(args);

    assert_eq!(stderr, "");
    assert_eq!(
        stdout,
        format!(
            "{}\n{}\n",
            first_src_file.canonicalize().unwrap().display(),
            second_src_file.canonicalize().unwrap().display()
        ),
    );
    assert_eq!(exit_code, 1);
}

#[test]
fn test_args_file_carriage_return() {
    let src_file = Path::new("tests/rustfmt/sources/args_file/space_indents.rs");
    let args_file = Path::new("tests/rustfmt/sources/args_file/args_full_carriage_return");
    let args = &[
        &format!("@{}", args_file.to_str().unwrap()),
        src_file.to_str().unwrap(),
    ];

    let (stdout, stderr, exit_code) = rustfmt(args);

    assert_eq!(stderr, "");
    assert_eq!(
        stdout,
        format!("{}\n", src_file.canonicalize().unwrap().display()),
    );
    assert_eq!(exit_code, 1);
}
