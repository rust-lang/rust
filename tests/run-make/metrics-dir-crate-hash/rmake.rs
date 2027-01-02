// Unstable feature usage metrics dumps are named from the build configuration
// (StableCrateId, tracked options, --cfg set), not the crate hash, so sessions
// that never encode metadata can name them, and distinct configurations get
// distinct files. See <https://github.com/rust-lang/rust/issues/163426>.

//@ ignore-cross-compile

use run_make_support::rfs::create_dir_all;
use run_make_support::{has_extension, rfs, rustc, rustdoc, shallow_find_files};

fn count_metrics(dir: &str) -> usize {
    shallow_find_files(dir, |path| has_extension(path, "json")).len()
}

fn main() {
    // Sessions that never encode metadata, with and without the legacy crate hash.
    create_dir_all("rustdoc");
    create_dir_all("rustdoc-legacy");
    rustdoc().input("lib.rs").arg("-Zmetrics-dir=rustdoc").run();
    assert_eq!(count_metrics("rustdoc"), 1);
    rustdoc()
        .input("lib.rs")
        .arg("-Zmetrics-dir=rustdoc-legacy")
        .arg("-Zmetadata-crate-hash=no")
        .run();
    assert_eq!(count_metrics("rustdoc-legacy"), 1);

    create_dir_all("bin");
    create_dir_all("bin-legacy");
    rustc().input("main.rs").arg("-Zmetrics-dir=bin").run();
    assert_eq!(count_metrics("bin"), 1);
    rustc().input("main.rs").arg("-Zmetrics-dir=bin-legacy").arg("-Zmetadata-crate-hash=no").run();
    assert_eq!(count_metrics("bin-legacy"), 1);

    create_dir_all("shared");
    rustc().input("lib.rs").crate_type("rlib").arg("-Zmetrics-dir=shared").run();
    assert_eq!(count_metrics("shared"), 1);

    // Same configuration after an edit replaces the dump.
    let source = rfs::read_to_string("lib.rs");
    rfs::write("lib.rs", format!("{source}\npub fn added() {{}}\n"));
    rustc().input("lib.rs").crate_type("rlib").arg("-Zmetrics-dir=shared").run();
    assert_eq!(count_metrics("shared"), 1);

    // A new --cfg, and rustdoc on the same crate, are new configurations.
    rustc().input("lib.rs").crate_type("rlib").cfg("some_cfg").arg("-Zmetrics-dir=shared").run();
    assert_eq!(count_metrics("shared"), 2);
    rustdoc().input("lib.rs").arg("-Zmetrics-dir=shared").run();
    assert_eq!(count_metrics("shared"), 3);
}
