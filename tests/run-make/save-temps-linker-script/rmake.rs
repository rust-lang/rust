// Linker gets a list of exported symbols in a temp directory.
// rustc needs to keep that file under `-Csave-temps`,
// regardless of linker success. Without the file, the
// failed linker command will not run again for debugging.
// Regression test for https://github.com/rust-lang/rust/issues/62877

//@ ignore-cross-compile

use std::path::PathBuf;

use run_make_support::{cwd, recursive_find_files, rustc};

fn linker_scripts() -> Vec<PathBuf> {
    recursive_find_files(cwd(), |path| {
        // GNU-like and Apple linkers, windows-gnu, windows-msvc
        ["list", "list.def", "lib.def"].iter().any(|name| path.ends_with(name))
    })
}

fn main() {
    rustc().input("lib.rs").crate_type("cdylib").run_fail();
    assert_eq!(linker_scripts(), Vec::<PathBuf>::new());

    rustc().input("lib.rs").crate_type("cdylib").arg("-Csave-temps").run_fail();
    assert_eq!(linker_scripts().len(), 1);
}
