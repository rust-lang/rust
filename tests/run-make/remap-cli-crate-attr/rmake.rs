//@ needs-target-std

// Check that filenames associated with command-line crate attributes and
// doctests do not retain local paths in crate metadata after path remapping.

use run_make_support::{cwd, rfs, rustc};

#[derive(Clone, Copy, Debug)]
enum Input {
    CliCrateAttr,
    DocTest,
}

fn build(dir: &str, absolute: bool, input: Input) -> Vec<u8> {
    let root = cwd().join(dir);
    rfs::create_dir_all(&root);

    let source = "#![no_std]\npub fn answer() -> u32 { 42 }\n";
    rfs::write(root.join("lib.rs"), source);

    let path = if absolute { root.join("lib.rs") } else { "lib.rs".into() };

    let mut cmd = rustc();
    cmd.current_dir(&root)
        .crate_name("probe")
        .crate_type("rlib")
        .emit("metadata")
        .remap_path_prefix(&root, "/rustc/test")
        .output("libprobe.rmeta");

    match input {
        Input::CliCrateAttr => {
            cmd.input(path).arg(r#"-Zcrate-attr=doc(html_root_url="https://example.com/")"#);
        }
        Input::DocTest => {
            // Exercise rustc's doctest input path while emitting crate metadata.
            cmd.input("-")
                .stdin_buf(source)
                .env("UNSTABLE_RUSTDOC_TEST_PATH", path)
                .env("UNSTABLE_RUSTDOC_TEST_LINE", "0");
        }
    }

    cmd.run();

    rfs::read(root.join("libprobe.rmeta"))
}

fn main() {
    for input in [Input::CliCrateAttr, Input::DocTest] {
        for absolute in [false, true] {
            let a = build("a", absolute, input);
            let b = build("longer-directory", absolute, input);

            assert!(a == b, "metadata differs for {input:?} with absolute={absolute}");
        }
    }
}
