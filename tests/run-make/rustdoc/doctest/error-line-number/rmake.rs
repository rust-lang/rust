// This test ensures that the compilation error is emitted on the right line.
// Regression test for <https://github.com/rust-lang/rust/issues/166751>.

//@ ignore-cross-compile

use std::path::Path;

use run_make_support::rfs::write;
use run_make_support::rustdoc;
use run_make_support::tempfile::tempdir;

fn run_and_test(dir_path: &Path, source: &str) {
    let mut doctest = "//! ```\n".to_string();
    doctest.extend(source.split('\n').map(|line| format!("//! {line}\n")));
    doctest.push_str("//! ```");
    write(dir_path.join("foo.rs"), &doctest);
    let expected_error_line =
        doctest.split('\n').position(|line| line == "//! false_def").expect("missing `false_def`")
            + 1;
    let out = rustdoc()
        .current_dir(dir_path)
        .input("foo.rs")
        .arg("--test")
        .edition("2015") // To avoid the "`--edition` is unspecified" warning
        .run_fail()
        .assert_exit_code(101)
        .stdout_utf8();
    assert!(out.contains("running 1 test"));
    assert!(out.contains("test foo.rs - (line 1) ... FAILED"));
    assert!(
        out.contains(&format!(
            "error[E0425]: cannot find value `false_def` in this scope
 --> foo.rs:{expected_error_line}:1
  |
{expected_error_line} | false_def
  | ^^^^^^^^^ not found in this scope"
        )),
        "failed on test:\n{source}"
    );
}

fn main() {
    let tmp_dir = tempdir().expect("failed to create temporary folder");
    let dir_path = tmp_dir.path();

    run_and_test(&dir_path, "false_def");
    run_and_test(
        &dir_path,
        "\
#![allow(dead_code)]
false_def",
    );
    run_and_test(
        &dir_path,
        "\
#![allow(dead_code)] //test
false_def",
    );
    run_and_test(
        &dir_path,
        "\
extern crate std as bla;
false_def",
    );
    run_and_test(
        &dir_path,
        "\
#![no_implicit_prelude]
#![allow(dead_code)]
false_def",
    );
}
