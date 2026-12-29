// Test msvc's link.exe not present.

//@ only-msvc

use run_make_support::{diff, rustc};

fn main() {
    // Ok
    rustc().input("foo.rs").crate_type("bin").linker("link.exe").linker_flavor("msvc").run();

    // linker not found
    let out = rustc()
        .input("foo.rs")
        .crate_type("bin")
        .linker("link_.exe")
        .linker_flavor("msvc")
        .run_fail();
    diff().expected_file("missing_link.stderr").actual_text("(linker)", out.stderr()).run();
}
