// Regression test for <https://github.com/rust-lang/rust/issues/159869>.

//@ needs-target-std

use run_make_support::assertion_helpers::{assert_contains, assert_not_contains};
use run_make_support::{path, rfs, rustdoc};

fn run_coverage(output: &[&str], emit: &str) -> String {
    rustdoc()
        .input("foo.rs")
        .arg("-Zunstable-options")
        .arg("--coverage")
        .args(output)
        .emit(emit)
        .run()
        .stdout_utf8()
}

fn check_dep_info(dep_info: &str) {
    assert_contains(dep_info, "foo.rs:");
    assert_contains(dep_info, "bar.rs:");
}

fn check_dep_info_file(output: &[&str], emit: &str, file: &str) {
    let stdout = run_coverage(output, emit);
    assert_not_contains(&stdout, "foo.rs:");
    check_dep_info(&rfs::read_to_string(file));
    rfs::remove_file(file);
}

fn check_dep_info_stdout(output: &[&str]) {
    let stdout = run_coverage(output, "dep-info=-");
    check_dep_info(&stdout);
    assert!(!path("-").exists());
    assert!(!path("foo.d").exists());
}

fn main() {
    let implicit_stdout: &[&str] = &[];
    let explicit_stdout = &["-o", "-"];
    let explicit_file = &["-o", "doc"];

    check_dep_info_file(implicit_stdout, "dep-info", "foo.d");
    check_dep_info_file(explicit_stdout, "dep-info", "foo.d");
    check_dep_info_file(explicit_file, "dep-info", "doc/foo.d");

    for output in [implicit_stdout, explicit_stdout, explicit_file] {
        check_dep_info_file(output, "dep-info=custom.d", "custom.d");
        check_dep_info_stdout(output);
    }
}
