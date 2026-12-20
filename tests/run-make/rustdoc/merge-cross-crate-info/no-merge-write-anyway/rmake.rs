//@ needs-target-std

// When `--read-doc-meta-dir` is never used, but `--write-doc-meta-dir` is used,
// the cross-crate metadata is not merged.
//
// Test rustdoc's `--write-doc-meta-dir` / `--read-doc-meta-dir` feature.

use run_make_support::{cwd, htmldocck, path, rfs, rust_lib_name, rustc, rustdoc};

fn read_out_dir(out_dir: impl AsRef<std::path::Path>) -> Vec<String> {
    let mut contents = rfs::read_dir(&out_dir)
        .collect::<Result<Vec<_>, _>>()
        .unwrap()
        .into_iter()
        .map(|entry| entry.file_name().into_string().unwrap())
        .collect::<Vec<String>>();
    contents.sort();
    contents
}

fn main() {
    let out_dir = path("out");

    rustc().input("quebec.rs").crate_name("quebec").crate_type("rlib").run();
    rustdoc()
        .input("quebec.rs")
        .crate_name("quebec")
        .out_dir(&out_dir)
        .arg("-Zunstable-options")
        // all these invocations of rustdoc write the parts,
        // but none of them ever reads them
        .arg("--write-doc-meta-dir=parts-unused")
        .run();

    assert_eq!(read_out_dir(&out_dir), vec!["quebec", "src",]);

    rustc()
        .input("tango.rs")
        .crate_name("tango")
        .crate_type("rlib")
        .extern_("quebec", rust_lib_name("quebec"))
        .run();
    rustdoc()
        .input("tango.rs")
        .crate_name("tango")
        .extern_("quebec", rust_lib_name("quebec"))
        .out_dir(&out_dir)
        .arg("-Zunstable-options")
        .arg("--write-doc-meta-dir=parts-unused")
        .run();

    assert_eq!(read_out_dir(&out_dir), vec!["quebec", "src", "tango",]);

    rustdoc()
        .input("sierra.rs")
        .crate_name("sierra")
        .extern_("tango", rust_lib_name("tango"))
        .library_search_path(cwd())
        .out_dir(&out_dir)
        .arg("-Zunstable-options")
        .arg("--write-doc-meta-dir=parts-unused")
        .run();

    assert_eq!(read_out_dir(&out_dir), vec!["quebec", "sierra", "src", "tango",]);

    htmldocck().arg(&out_dir).arg("sierra.rs").run();
}
