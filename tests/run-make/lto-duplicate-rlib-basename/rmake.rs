// Regression test for #168111.
// Filtering upstream rlibs during LTO must not overwrite bundled native
// objects when two distinct crates have the same crate name and rlib filename.

//@ needs-target-std
//@ needs-run-enabled
// FIXME: LTO currently does not work with the GCC backend.
//@ ignore-backends: gcc

use run_make_support::{build_native_static_lib, rfs, run, rustc};

fn main() {
    rfs::create_dir("other");

    for (name, output) in [("answer", "libdep.rlib"), ("extra", "other/libdep.rlib")] {
        build_native_static_lib(name);
        rustc()
            .input(format!("{name}.rs"))
            .crate_type("rlib")
            .crate_name("dep")
            .metadata(name)
            .output(output)
            .run();
    }

    for mode in ["off", "thin", "fat"] {
        rustc()
            .input("main.rs")
            .extern_("answer", "libdep.rlib")
            .extern_("extra", "other/libdep.rlib")
            .lto(mode)
            .run();
        run("main");
    }
}
