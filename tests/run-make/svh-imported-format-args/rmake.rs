// Regression test for #167367.
//
// Expanding formatting macros from another crate must produce identical
// metadata whether or not the dependency's source files are available.
//
//@ needs-target-std

use run_make_support::{rfs, rustc};

fn compile() -> Vec<u8> {
    rustc()
        .edition("2021")
        .input("foo.rs")
        .crate_type("lib")
        .extern_("dep", "libdep.rlib")
        .emit("metadata")
        .arg("-Zmetadata-crate-hash=yes")
        .output("libfoo.rmeta")
        .run();

    rfs::read("libfoo.rmeta")
}

fn main() {
    rustc().edition("2021").input("dep.rs").crate_type("rlib").run();

    let with_source = compile();
    rfs::remove_file("dep.rs");
    let without_source = compile();

    assert!(with_source == without_source, "dependency source availability changed crate metadata");
}
