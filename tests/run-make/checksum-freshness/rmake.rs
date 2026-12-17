// Note: multiple filenames with spaces are used to test that they are escaped where needed (e.g.
// makefile rules) and not escaped where needed (e.g. `checksum` comments).
//
//@ needs-target-std
use run_make_support::{rfs, rustc};

// FIXME: handling of filenames with spaces
fn main() {
    rustc()
        .input("my lib.rs")
        .crate_name("my_lib") // the crate name cannot contain a space
        .arg("-Zchecksum-hash-algorithm=blake3")
        .emit("dep-info=my lib.d")
        .run();
    let make_file_contents = rfs::read_to_string("my lib.d");
    let expected_contents = rfs::read_to_string("expected.d");
    assert_eq!(make_file_contents, expected_contents);
    assert!(!expected_contents.is_empty());
}
