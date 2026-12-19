// When using the --test flag with an rlib, this used to generate
// an unwanted .bc file, which should not exist. This test checks
// that the bug causing the generation of this file has not returned.
// See https://github.com/rust-lang/rust/issues/10973
// In addition incremental ThinLTO used to preserve unwanted pre-lto
// bitcode files. See https://github.com/rust-lang/rust/issues/167417

//@ ignore-cross-compile

use run_make_support::{bin_name, cwd, rfs, rustc, set_current_dir};

fn test(name: &str, f: impl FnOnce()) {
    let original_cwd = cwd();

    let out_dir = cwd().join("out_dir");
    if out_dir.exists() {
        rfs::remove_dir_all(&out_dir);
    }
    rfs::create_dir(&out_dir);
    set_current_dir(out_dir);

    f();

    rfs::read_dir_entries(".", |path| {
        if path.file_name().unwrap() == &*bin_name("foo") || path.file_name().unwrap() == "incr" {
            return;
        }

        panic!("{name}: files leftover in the out dir: {}", path.display())
    });

    set_current_dir(original_cwd);
}

fn main() {
    test("regular bin", || {
        rustc().arg("../foo.rs").run();
    });
    test("test bin", || {
        rustc().arg("../foo.rs").arg("--test").run();
    });
    test("fat lto bin", || {
        rustc().arg("../foo.rs").arg("-Clto=fat").run();
    });
    test("thin lto bin", || {
        rustc().arg("../foo.rs").arg("-Clto=thin").run();
    });
    test("incremental fat lto bin", || {
        rustc().arg("../foo.rs").arg("-Clto=fat").arg("-Cincremental=incr").run();
    });
    test("incremental thin lto bin", || {
        rustc().arg("../foo.rs").arg("-Clto=thin").arg("-Cincremental=incr").run();
    });
}
