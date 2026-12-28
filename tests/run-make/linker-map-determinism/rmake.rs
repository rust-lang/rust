// Repeated dylib links must produce identical linker maps.
//
// Regression test for #142989: rustc used to pass a metadata object
// from a randomly named temporary directory to the linker, leaking
// that directory name into the map file.
//
//@ only-linux
//@ ignore-cross-compile
//@ ignore-backends: gcc

use std::fs;
use std::path::PathBuf;

use run_make_support::{cwd, has_prefix, has_suffix, rustc, shallow_find_files};

fn linker_objects() -> Vec<PathBuf> {
    let mut objects = shallow_find_files(cwd(), |path| {
        has_prefix(path, "libfoo.rustc_link_") && has_suffix(path, ".rcgu.o")
    });
    objects.sort();
    objects
}

fn main() {
    let build = |map: &str| -> Vec<u8> {
        let map_arg = format!("-Wl,-Map={map}");

        rustc().input("lib.rs").crate_type("dylib").output("libfoo.so").link_arg(&map_arg).run();

        fs::read("libfoo.so").unwrap()
    };

    let first_binary = build("first.map");
    let second_binary = build("second.map");

    // Linker maps must be identical across repeated builds, including the
    // paths recorded for synthetic metadata and linked-symbol objects.
    assert_eq!(
        fs::read("first.map").unwrap(),
        fs::read("second.map").unwrap(),
        "complete linker maps differ between identical builds"
    );

    assert_eq!(first_binary, second_binary, "linked dylibs differ between identical builds");

    // Normal linking removes synthetic objects.
    assert!(linker_objects().is_empty());

    // -C save-temps retains them.
    rustc().input("lib.rs").crate_type("dylib").output("libfoo.so").arg("-Csave-temps").run();

    let saved = linker_objects();

    // The metadata object is always linked for this dylib. The symbols
    // object is only generated when linked symbols need to be retained.
    let metadata = saved
        .iter()
        .find(|path| has_prefix(path, "libfoo.rustc_link_metadata."))
        .expect("missing saved metadata object");

    let filename = metadata.file_name().unwrap().to_str().unwrap();
    for map in ["first.map", "second.map"] {
        let contents = fs::read_to_string(map).unwrap();
        assert!(contents.contains(filename), "metadata object missing from {map}");
    }

    // Regression test for #167425. Two links sharing an output stem used
    // to share synthetic objects. Keeping the first link's temporaries
    // lets us reproduce the conflicting cleanup without racing two processes.
    rustc().input("lib.rs").crate_type("dylib").output("libfoo.other.so").run();

    assert_eq!(linker_objects(), saved, "second link removed saved linker objects");

    // A subsequent normal build removes them again.
    rustc().input("lib.rs").crate_type("dylib").output("libfoo.so").run();

    assert!(linker_objects().is_empty());

    // A linker failure must also clean up the generated objects.
    rustc()
        .input("lib.rs")
        .crate_type("dylib")
        .output("libfoo.so")
        .arg("-Clink-arg=-Wl,--invalid-linker-map-test-option")
        .run_fail();

    assert!(linker_objects().is_empty());
}
