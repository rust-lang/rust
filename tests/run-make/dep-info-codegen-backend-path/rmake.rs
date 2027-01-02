//@ needs-target-std
//@ needs-backends: cranelift
//@ ignore-cross-compile
//@ ignore-windows (the file name isn't valid on Windows)

use std::path::Path;

use run_make_support::{dynamic_lib_extension, has_extension, rfs, rustc, shallow_find_files};

fn main() {
    let libdir = rustc().print("target-libdir").run().stdout_utf8();
    let backends = Path::new(libdir.trim()).with_file_name("codegen-backends");
    let extension = dynamic_lib_extension();
    let backend = shallow_find_files(&backends, |path| has_extension(path, extension))
        .pop()
        .expect("the sysroot has a codegen backend");
    rfs::copy(backend, format!("my #backend.{extension}"));

    rustc()
        .input("lib.rs")
        .emit("dep-info=deps.d,metadata")
        .arg("-Zbinary-dep-depinfo")
        .arg(format!("-Zcodegen-backend=my #backend.{extension}"))
        .run();

    let dep_info = rfs::read_to_string("deps.d");
    let rule = dep_info.lines().next().unwrap();
    let prerequisite = format!(r" my\ #backend.{extension}");
    assert!(rule.contains(&prerequisite), "no `{prerequisite}` in the first rule of:\n{dep_info}");
    let target = format!(r"my\ \#backend.{extension}:");
    assert!(dep_info.lines().any(|line| line == target), "no `{target}` in:\n{dep_info}");
}
