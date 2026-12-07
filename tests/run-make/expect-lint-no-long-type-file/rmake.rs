// Ensure that `#[expect(...)]` on a lint with a long type does not emit
// `long-type-*.txt` files on disk, while still fulfilling the lint expectation.
// See <https://github.com/rust-lang/rust/issues/166293>.

use run_make_support::{cwd, rfs, rustc};

fn main() {
    rustc()
        .input("input.rs")
        .arg("--edition=2024")
        .arg("--diagnostic-width=12")
        .arg("-Zwrite-long-types-to-disk=yes")
        .arg("-Dunfulfilled-lint-expectations")
        .run()
        .assert_stderr_not_contains("long-type");

    for entry in rfs::read_dir(cwd()) {
        let entry = entry.unwrap();
        let path = entry.path();

        if path.is_file()
            && let Some(name) = path.file_name().and_then(|name| name.to_str())
            && name.contains("long-type")
        {
            panic!("unexpected long-type file created: {}", path.display());
        }
    }
}
