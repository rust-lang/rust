// LTO counterpart to no-intermediate-extras, see that test for more info.

//@ ignore-cross-compile
//@ ignore-backends: gcc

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
        if path.file_name().unwrap() == &*bin_name("foo")
            || path.file_name().unwrap() == "foo.pdb"
            || path.file_name().unwrap() == "incr"
        {
            return;
        }

        panic!("{name}: files leftover in the out dir: {}", path.display())
    });

    set_current_dir(original_cwd);
}

fn main() {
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
