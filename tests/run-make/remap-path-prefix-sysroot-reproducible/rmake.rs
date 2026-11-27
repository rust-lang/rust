// Installing rust-src must not change the generated object code by default.
// Local source lookup must not change imported virtual source filenames.
//
// Regression test for #82188.

//@ needs-target-std
//@ needs-symlink
//@ ignore-cross-compile
//@ ignore-backends: gcc

use run_make_support::{cwd, rfs, rustc, target};

fn main() {
    let root = cwd();
    let fakeroot = root.join("fakeroot");
    let target_lib = format!("lib/rustlib/{}/lib", target());

    let fake_target_lib = fakeroot.join(&target_lib);
    rfs::create_dir_all(fake_target_lib.parent().unwrap());
    let sysroot = rustc().print("sysroot").run().stdout_utf8();
    let sysroot = std::path::Path::new(sysroot.trim());
    rfs::symlink_dir(sysroot.join(&target_lib), &fake_target_lib);

    // Use a synthetic remapped dependency so the test does not depend on
    // whether bootstrap remapped the standard library sources.
    let source = root.join("library/std/src/lib.rs");
    rfs::create_dir_all(source.parent().unwrap());
    rfs::write(&source, rfs::read("auxiliary.rs"));

    rustc()
        .input(&source)
        .crate_name("path_probe")
        .crate_type("rlib")
        .remap_path_prefix(&root, "/rustc/FAKE_PREFIX")
        .output("libpath_probe.rlib")
        .run();

    let compile = |translate: bool| {
        let mut cmd = rustc();
        cmd.input("main.rs")
            .crate_name("downstream")
            .crate_type("lib")
            .sysroot(&fakeroot)
            .extern_("path_probe", "libpath_probe.rlib")
            .arg("-Zsimulate-remapped-rust-src-base=/rustc/FAKE_PREFIX")
            .arg("-Copt-level=0")
            .arg("-Cdebuginfo=0")
            .arg("--emit=obj")
            .output("comparison.o");

        if translate {
            cmd.arg("-Ztranslate-remapped-path-to-local-path=yes");
        }

        cmd.run();
        rfs::read("comparison.o")
    };

    let marker = fakeroot.join("lib/rustlib/src/rust/library/std/src/lib.rs");

    assert!(!marker.exists());

    let default_without_src = compile(false);
    let explicit_without_src = compile(true);

    // Simulate installing rust-src.
    rfs::create_dir_all(marker.parent().unwrap());
    rfs::write(&marker, b"");

    let default_with_src = compile(false);
    let explicit_with_src = compile(true);

    assert!(
        default_without_src == default_with_src,
        "installing rust-src changed the generated object code"
    );

    // Ensure that the test actually exercises sysroot path translation.
    assert!(
        explicit_without_src != explicit_with_src,
        "explicit translation did not affect the generated object code"
    );

    // Install the actual source so diagnostics can load and verify it.
    rfs::write(&marker, rfs::read(&source));

    // The default must preserve the virtual filename while still
    // displaying the imported source code.
    rustc()
        .input("diagnostic.rs")
        .sysroot(&fakeroot)
        .extern_("path_probe", "libpath_probe.rlib")
        .arg("-Zsimulate-remapped-rust-src-base=/rustc/FAKE_PREFIX")
        .arg("--emit=metadata")
        .run_fail()
        .assert_stderr_contains("error[E0507]")
        .assert_stderr_contains("/rustc/FAKE_PREFIX")
        .assert_stderr_contains("pub fn consume(self) {}");
}
