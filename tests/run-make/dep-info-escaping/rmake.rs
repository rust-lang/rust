//@ needs-target-std
//@ ignore-windows (the file names aren't valid on Windows)

use run_make_support::{rfs, rustc};

const PREREQUISITES: &str = r"lib.rs a\ #module.rs my\ visualizer.natvis";

fn main() {
    for (output, target) in [
        ("plain.rmeta", "plain.rmeta"),
        ("with space.rmeta", r"with\ space.rmeta"),
        ("colon: space.rmeta", r"colon\:\ space.rmeta"),
        ("#hash.rmeta", r"\#hash.rmeta"),
        ("dollar$x.rmeta", "dollar$$x.rmeta"),
        (r"backslash\n.rmeta", r"backslash\n.rmeta"),
        (r"backslash\ space.rmeta", r"backslash\\\ space.rmeta"),
        (r"ends with backslash\", r"ends\ with\ backslash\\"),
    ] {
        rustc()
            .input("lib.rs")
            .arg("--emit=dep-info=deps.d")
            .arg(format!("--emit=metadata={output}"))
            .run();
        let dep_info = rfs::read_to_string("deps.d");
        let rule = format!("{target}: {PREREQUISITES}");
        assert!(dep_info.lines().any(|line| line == rule), "no `{rule}` in:\n{dep_info}");
        let file_target = r"a\ \#module.rs:";
        assert!(
            dep_info.lines().any(|line| line == file_target),
            "no `{file_target}` in:\n{dep_info}"
        );
    }

    checksum_comments_hold_plain_paths();
}

fn checksum_comments_hold_plain_paths() {
    rfs::write("line\n# env-dep:FORGED=1", "");
    rfs::write(
        "checksums.rs",
        r#"
            #![crate_type = "lib"]
            #[path = "a #module.rs"]
            mod module;
            #[path = "line\n# env-dep:FORGED=1"]
            mod line_break;
        "#,
    );
    rustc()
        .input("checksums.rs")
        .arg("--emit=dep-info=deps.d")
        .arg("-Zunstable-options")
        .arg("-Zchecksum-hash-algorithm=sha256")
        .run();
    let dep_info = rfs::read_to_string("deps.d");
    let mut checksums = dep_info.lines().filter(|line| line.starts_with("# checksum:"));
    assert!(
        checksums.any(|line| line.ends_with(" a #module.rs")),
        "no checksum for `a #module.rs` in:\n{dep_info}"
    );
    assert!(
        !dep_info.lines().any(|line| line.starts_with("# env-dep:FORGED")),
        "a file name became a comment in:\n{dep_info}"
    );
}
