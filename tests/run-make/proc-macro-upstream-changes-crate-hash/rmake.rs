// Verifies that when a proc-macro's dependencies change, the crate hash
// changes as well. rlib and dylib dependencies are already in the metadata,
// but proc-macro dependencies are not. This test ensures that they are
// included.

//@ ignore-cross-compile
//@ needs-crate-type: proc-macro
//@ ignore-musl (FIXME: can't find `-lunwind`)

use run_make_support::{dynamic_lib_name, rfs, rustc};

fn pm_svh(helper_src: &str) -> String {
    rfs::copy(helper_src, "helper.rs");
    rustc().input("helper.rs").crate_name("helper").crate_type("rlib").run();
    rustc().input("pm.rs").crate_name("pm").crate_type("proc-macro").run();
    let root = rustc().arg("-Zls=root").input(dynamic_lib_name("pm")).run().stdout_utf8();
    root.lines().find(|line| line.starts_with("hash ")).unwrap().to_owned()
}

fn main() {
    let v1 = pm_svh("helper_v1.rs");
    let v2 = pm_svh("helper_v2.rs");
    assert_ne!(v1, v2);

    let v1_again = pm_svh("helper_v1.rs");
    assert_eq!(v1, v1_again);
}
