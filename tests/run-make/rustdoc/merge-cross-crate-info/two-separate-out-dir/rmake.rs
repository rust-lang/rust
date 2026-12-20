//@ needs-target-std

// When two crates are documented into separate output directories,
// the crate that's left out will have cross-crate metadata generated,
// even though the HTML files won't be there.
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
    let alt_out_dir = path("alt-out");

    rustc().input("foxtrot.rs").crate_name("foxtrot").crate_type("rlib").run();
    rustdoc()
        .input("foxtrot.rs")
        .crate_name("foxtrot")
        .out_dir(&alt_out_dir)
        .arg("-Zunstable-options")
        .arg("--write-doc-meta-dir=info/doc.parts/foxtrot")
        .run();

    assert_eq!(read_out_dir(&alt_out_dir), vec!["foxtrot", "src",]);

    rustdoc()
        .input("echo.rs")
        .crate_name("echo")
        .extern_("foxtrot", rust_lib_name("foxtrot"))
        .out_dir(&out_dir)
        .arg("-Zunstable-options")
        .arg("--write-doc-meta-dir=info/doc.parts/echo")
        .run();

    assert_eq!(read_out_dir(&alt_out_dir), vec!["foxtrot", "src",]);
    assert_eq!(read_out_dir(&out_dir), vec!["echo", "src",]);

    assert_eq!(read_out_dir(&alt_out_dir.join("src")), vec!["foxtrot",]);
    assert_eq!(read_out_dir(&out_dir.join("src")), vec!["echo",]);

    rustdoc()
        .arg("-Zunstable-options")
        .out_dir(&out_dir)
        .arg("--read-doc-meta-dir=info/doc.parts/echo")
        .arg("--read-doc-meta-dir=info/doc.parts/foxtrot")
        .arg("--enable-index-page")
        .run();

    htmldocck().arg(&out_dir).arg("echo.rs").run();
}
