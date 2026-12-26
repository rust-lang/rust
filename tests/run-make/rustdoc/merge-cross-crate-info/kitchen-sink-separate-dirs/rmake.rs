//@ needs-target-std

// Test rustdoc's `--write-doc-meta-dir` / `--read-doc-meta-dir` feature (kitchen sink).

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
        .out_dir("quebec-out")
        .arg("-Zunstable-options")
        .arg(format!("--write-doc-meta-dir=info/doc.parts/quebec"))
        .arg("--enable-index-page")
        .run();

    // because index page is a shared resource, it's not written when doc meta is used,
    // even though the CLI option is enabled
    assert_eq!(read_out_dir("quebec-out"), vec!["quebec", "src",]);

    assert_eq!(read_out_dir("quebec-out/src"), vec!["quebec",]);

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
        .out_dir("tango-out")
        .arg("-Zunstable-options")
        .arg(format!("--write-doc-meta-dir=info/doc.parts/tango"))
        .arg("--enable-index-page")
        .run();

    assert_eq!(read_out_dir("quebec-out"), vec!["quebec", "src",]);
    assert_eq!(read_out_dir("tango-out"), vec!["src", "tango",]);
    assert_eq!(read_out_dir("quebec-out/src"), vec!["quebec",]);
    assert_eq!(read_out_dir("tango-out/src"), vec!["tango",]);

    rustc()
        .input("sierra.rs")
        .crate_name("sierra")
        .crate_type("rlib")
        .extern_("tango", rust_lib_name("tango"))
        .library_search_path(cwd())
        .run();
    rustdoc()
        .input("sierra.rs")
        .crate_name("sierra")
        .extern_("tango", rust_lib_name("tango"))
        .library_search_path(cwd())
        .out_dir("sierra-out")
        .arg("-Zunstable-options")
        .arg(format!("--write-doc-meta-dir=info/doc.parts/sierra"))
        .arg("--enable-index-page")
        .run();

    assert_eq!(read_out_dir("quebec-out"), vec!["quebec", "src",]);
    assert_eq!(read_out_dir("tango-out"), vec!["src", "tango",]);
    assert_eq!(read_out_dir("sierra-out"), vec!["sierra", "src",]);
    assert_eq!(read_out_dir("quebec-out/src"), vec!["quebec",]);
    assert_eq!(read_out_dir("tango-out/src"), vec!["tango",]);
    assert_eq!(read_out_dir("sierra-out/src"), vec!["sierra",]);

    rustc()
        .input("romeo.rs")
        .crate_name("romeo")
        .crate_type("rlib")
        .extern_("sierra", rust_lib_name("sierra"))
        .library_search_path(cwd())
        .run();
    rustdoc()
        .input("romeo.rs")
        .crate_name("romeo")
        .extern_("sierra", rust_lib_name("sierra"))
        .library_search_path(cwd())
        .out_dir("romeo-out")
        .arg("-Zunstable-options")
        .arg(format!("--write-doc-meta-dir=info/doc.parts/romeo"))
        .arg("--enable-index-page")
        .run();

    assert_eq!(read_out_dir("quebec-out"), vec!["quebec", "src",]);
    assert_eq!(read_out_dir("tango-out"), vec!["src", "tango",]);
    assert_eq!(read_out_dir("sierra-out"), vec!["sierra", "src",]);
    assert_eq!(read_out_dir("romeo-out"), vec!["romeo", "src",]);
    assert_eq!(read_out_dir("quebec-out/src"), vec!["quebec",]);
    assert_eq!(read_out_dir("tango-out/src"), vec!["tango",]);
    assert_eq!(read_out_dir("sierra-out/src"), vec!["sierra",]);
    assert_eq!(read_out_dir("romeo-out/src"), vec!["romeo",]);

    rustdoc()
        .input("indigo.rs")
        .crate_name("indigo")
        .out_dir(&out_dir)
        .arg("-Zunstable-options")
        .arg(format!("--write-doc-meta-dir=info/doc.parts/indigo"))
        .arg("--enable-index-page")
        .run();

    assert_eq!(read_out_dir("quebec-out"), vec!["quebec", "src",]);
    assert_eq!(read_out_dir("tango-out"), vec!["src", "tango",]);
    assert_eq!(read_out_dir("sierra-out"), vec!["sierra", "src",]);
    assert_eq!(read_out_dir("romeo-out"), vec!["romeo", "src",]);
    assert_eq!(read_out_dir(&out_dir), vec!["indigo", "src",]);
    assert_eq!(read_out_dir("quebec-out/src"), vec!["quebec",]);
    assert_eq!(read_out_dir("tango-out/src"), vec!["tango",]);
    assert_eq!(read_out_dir("sierra-out/src"), vec!["sierra",]);
    assert_eq!(read_out_dir("romeo-out/src"), vec!["romeo",]);
    assert_eq!(read_out_dir(&out_dir.join("src")), vec!["indigo",]);

    rustdoc()
        .arg("-Zunstable-options")
        .out_dir(&out_dir)
        .arg("--read-doc-meta-dir=info/doc.parts/tango")
        .arg("--read-doc-meta-dir=info/doc.parts/romeo")
        .arg("--read-doc-meta-dir=info/doc.parts/quebec")
        .arg("--read-doc-meta-dir=info/doc.parts/sierra")
        .arg("--read-doc-meta-dir=info/doc.parts/indigo")
        .arg("--enable-index-page")
        .run();

    htmldocck().arg(&out_dir).arg("indigo.rs").run();
}
