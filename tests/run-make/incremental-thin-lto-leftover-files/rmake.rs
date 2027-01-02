//! `-Csave-temps` leaves files behind that can be hard links to files in the incremental cache.
//! With `-Clto=thin`, these include files for the codegen units of upstream crates. A later build
//! must replace such files instead of writing to them. Otherwise, a build that fails afterwards
//! would leave a damaged cache.

//@ needs-target-std
//@ ignore-cross-compile
//@ ignore-backends: gcc cranelift

use std::fs;
use std::path::{Path, PathBuf};

use run_make_support::{
    Rustc, has_suffix, rfs, run_in_tmpdir, rust_lib_name, rustc, shallow_find_files,
};

fn main() {
    run_in_tmpdir(leftover_files_are_replaced);
    run_in_tmpdir(|| pre_lto_bitcode_that_cannot_be_replaced(None));
    run_in_tmpdir(|| pre_lto_bitcode_that_cannot_be_replaced(Some("changed_main")));
}

fn build_main() -> Rustc {
    let mut rustc = rustc();
    rustc
        .input("main.rs")
        .edition("2021")
        .extern_("dep", rust_lib_name("dep"))
        .incremental("incr")
        .arg("-Clto=thin")
        .arg("-Csave-temps")
        .emit("link,obj,asm,llvm-ir,llvm-bc");
    rustc
}

fn leftover_files_are_replaced() {
    rustc().input("dep.rs").run();
    build_main().run();

    rfs::create_dir("links");
    let mut cached_files = Vec::new();
    collect_files(Path::new("incr"), &mut cached_files);
    let cached_files: Vec<_> = cached_files
        .into_iter()
        .enumerate()
        .map(|(index, path)| {
            let link = Path::new("links").join(index.to_string());
            fs::hard_link(&path, &link).unwrap();
            let contents = rfs::read(&link);
            (path, link, contents)
        })
        .collect();
    assert!(
        cached_files.iter().any(|(path, _, _)| {
            let name = path.file_name().unwrap().to_str().unwrap();
            name.starts_with("dep.") && name.ends_with(".o")
        }),
        "the cache has no object file for the upstream crate"
    );

    rustc().input("dep.rs").cfg("changed").run();
    build_main().cfg("changed_main").run();

    for (path, link, contents) in cached_files {
        assert!(rfs::read(link) == contents, "the build wrote to {}", path.display());
    }
}

fn pre_lto_bitcode_that_cannot_be_replaced(cfg: Option<&str>) {
    rustc().input("dep.rs").run();
    build_main().run();

    let leftovers = shallow_find_files(".", |path| has_suffix(path, ".pre-lto.bc"));
    assert!(!leftovers.is_empty(), "`-Csave-temps` keeps the bitcode");
    for leftover in leftovers {
        rfs::remove_file(&leftover);
        rfs::create_dir(&leftover);
    }

    let mut rustc = build_main();
    if let Some(cfg) = cfg {
        rustc.cfg(cfg);
    }
    rustc
        .run_fail()
        .assert_exit_code(1)
        .assert_not_ice()
        .assert_stderr_not_contains("panicked")
        .assert_stderr_contains("pre-lto.bc");
}

fn collect_files(dir: &Path, files: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            collect_files(&path, files);
        } else {
            files.push(path);
        }
    }
}
