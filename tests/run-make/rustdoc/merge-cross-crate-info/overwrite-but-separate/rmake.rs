//@ needs-target-std

// When `--read-doc-meta-dir` is used, separately for each crate,
// the result should have metadata for all of the crates.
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
        .arg(format!("--write-doc-meta-dir=info/doc.parts/quebec"))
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
        .arg(format!("--write-doc-meta-dir=info/doc.parts/tango"))
        .run();

    assert_eq!(read_out_dir(&out_dir), vec!["quebec", "src", "tango",]);

    rustdoc()
        .input("sierra.rs")
        .crate_name("sierra")
        .extern_("tango", rust_lib_name("tango"))
        .library_search_path(cwd())
        .out_dir(&out_dir)
        .arg("-Zunstable-options")
        .arg(format!("--write-doc-meta-dir=info/doc.parts/sierra"))
        .run();

    assert_eq!(read_out_dir(&out_dir), vec!["quebec", "sierra", "src", "tango",]);

    rustdoc()
        .arg("-Zunstable-options")
        .out_dir(&out_dir)
        .arg(format!("--read-doc-meta-dir=info/doc.parts/tango"))
        .arg(format!("--read-doc-meta-dir=info/doc.parts/quebec"))
        .arg(format!("--read-doc-meta-dir=info/doc.parts/sierra"))
        .arg("--enable-index-page")
        .run();

    htmldocck().arg(&out_dir).arg("sierra.rs").run();
}
