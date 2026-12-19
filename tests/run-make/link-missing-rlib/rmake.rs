// Linking used to ICE with an unwrap on None when a sysroot crate had its
// rmeta available but no rlib. It should fail with a regular error instead.
// See https://github.com/rust-lang/rust/issues/166173

use std::path::Path;

use run_make_support::{rfs, rustc, target};

fn main() {
    let triple = target();
    let src = rustc::sysroot().join("lib").join("rustlib").join(&triple).join("lib");
    let dst = Path::new("fake-sysroot").join("lib").join("rustlib").join(&triple).join("lib");
    rfs::copy_dir_all(&src, &dst);
    rfs::read_dir_entries(&dst, |path| {
        let name = path.file_name().unwrap().to_str().unwrap();
        if name.starts_with("libcompiler_builtins") && name.ends_with(".rlib") {
            rfs::remove_file(path);
        }
    });
    rustc()
        .input("main.rs")
        .sysroot("fake-sysroot")
        .run_fail()
        .assert_stderr_contains("could not find rlib for: `compiler_builtins`");
}
