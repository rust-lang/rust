//@ needs-target-std

// A single crate works.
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
    let parts_out_dir = path("parts");
    let out_dir = path("out");

    rustdoc()
        .input("quebec.rs")
        .crate_name("quebec")
        .out_dir(&out_dir)
        .arg("-Zunstable-options")
        .arg(format!("--write-doc-meta-dir={}", parts_out_dir.display()))
        .run();
    assert!(parts_out_dir.join("quebec.json").exists());

    assert_eq!(read_out_dir(&out_dir), vec!["quebec", "src",]);

    rustdoc()
        .arg("-Zunstable-options")
        .out_dir(&out_dir)
        .arg(format!("--read-doc-meta-dir={}", parts_out_dir.display()))
        .arg("--enable-index-page")
        .run();

    htmldocck().arg(&out_dir).arg("quebec.rs").run();
}
