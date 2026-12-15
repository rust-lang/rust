// Long-type filenames must be reproducible across compiler invocations.
// See https://github.com/rust-lang/rust/issues/167197

use run_make_support::{filename_contains, rfs, rustc, shallow_find_files};

fn nested(ty: &str) -> String {
    format!("{}{ty}{}", "Option<".repeat(12), ">".repeat(12))
}

fn compile(found: &str) -> String {
    let expected = nested("u64");
    let found = nested(found);

    rfs::write(
        "lib.rs",
        format!(
            r#"#![crate_type = "lib"]
type A = {expected};
type B = {found};
pub fn f(x: B) -> A {{ x }}
"#
        ),
    );

    let stderr = rustc()
        .input("lib.rs")
        .emit("metadata")
        .output("out.rmeta")
        .arg("--diagnostic-width=60")
        .arg("--error-format=json")
        .run_fail()
        .assert_exit_code(1)
        .stderr_utf8();

    let files = shallow_find_files(".", |path| {
        filename_contains(path, ".long-type-")
            && stderr.contains(path.file_name().unwrap().to_str().unwrap())
    });

    assert_eq!(files.len(), 1);

    let contents = rfs::read_to_string(&files[0]);
    assert_eq!(contents.lines().collect::<Vec<_>>(), [expected.as_str(), found.as_str()]);

    stderr
}

fn main() {
    let first = compile("u16");
    assert_eq!(first, compile("u16"));

    // Changing the found type preserves the primary span and error code.
    // The referenced file must not contain types from previous compilations.
    compile("u32");

    assert_eq!(first, compile("u16"));
}
