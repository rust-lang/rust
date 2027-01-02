//! Check when BPF targets fall back to `bpf-linker` instead of linking in
//! rustc. The linker is read from `--print link-args`, which prints nothing
//! when rustc links itself, so `bpf-linker` doesn't need to be installed.

//@ min-llvm-version: 24
//@ needs-llvm-components: bpf
//@ ignore-backends: gcc cranelift

use std::path::{Path, PathBuf};

use run_make_support::{Rustc, rfs, rustc, rustc_minicore};

const TARGET: &str = "bpfel-unknown-none";
const UNSTABLE: &str = "-Zunstable-options";

fn main() {
    rfs::create_dir_all("minicore");
    rustc_minicore().target(TARGET).opt_level("2").out_dir("minicore").run();
    rfs::create_dir_all("deps");

    // The default.
    let out = link_args("prog.rs", &[]);
    assert!(out.is_empty(), "rustc ran a linker: {out}");
    assert!(out_path("prog.rs").is_file());

    // The options that select `bpf-linker` instead.
    for args in [
        &["-Clinker=bpf-linker"][..],
        &[UNSTABLE, "-Clinker-flavor=bpf"],
        &["-Clink-arg=--btf"],
        &["-Clink-args=--btf"],
        &["-Zpre-link-arg=--btf"],
        &[UNSTABLE, "-llink-arg=--btf"],
    ] {
        assert_eq!(linker(args), "bpf-linker", "with {args:?}");
    }

    check_crate_link_args();
    check_native_libs();
}

fn out_path(input: &str) -> PathBuf {
    Path::new("out").join(Path::new(input).with_extension("o"))
}

fn rustc_bpf(input: &str, args: &[&str]) -> Rustc {
    let out = out_path(input);
    rfs::create_dir_all(out.parent().unwrap());
    let mut cmd = rustc();
    cmd.target(TARGET)
        .opt_level("2")
        .input(input)
        .output(out)
        .extern_("minicore", "minicore/libminicore.rlib")
        .library_search_path("minicore")
        .library_search_path("deps")
        .args(args);
    cmd
}

/// The linker command line. Linking with `bpf-linker` fails if it isn't
/// installed, which doesn't matter here.
fn link_args(input: &str, args: &[&str]) -> String {
    rustc_bpf(input, args).print("link-args").run_unchecked().stdout_utf8()
}

/// The linker, the first quoted word after environment settings like `LC_ALL="C"`.
fn first_arg(link_args: &str) -> &str {
    let start = link_args
        .match_indices(" \"")
        .map(|(i, _)| i + 2)
        .chain(link_args.starts_with('"').then_some(1))
        .min()
        .expect("no linker command");
    let len = link_args[start..].find('"').expect("unterminated linker");
    &link_args[start..start + len]
}

fn linker(args: &[&str]) -> String {
    first_arg(&link_args("prog.rs", args)).to_owned()
}

fn dep(src: &str) {
    rustc()
        .target(TARGET)
        .opt_level("2")
        .input(src)
        .out_dir("deps")
        .extern_("minicore", "minicore/libminicore.rlib")
        .run();
}

/// Linker arguments from a crate, including one being linked, select
/// `bpf-linker` and are passed to it.
fn check_crate_link_args() {
    dep("link_arg.rs");
    dep("link_arg_cfg.rs");
    let uses = |name: &str| {
        let extern_ = format!("dep=deps/lib{name}.rlib");
        link_args("uses_dep.rs", &["--extern", &extern_])
    };

    let out = uses("link_arg");
    assert_eq!(first_arg(&out), "bpf-linker");
    assert!(out.contains(r#""--verbose""#), "{out}");

    let out = link_args("local_link_arg.rs", &[]);
    assert_eq!(first_arg(&out), "bpf-linker");
    assert!(out.contains(r#""--verbose""#), "{out}");

    // A link arg whose `cfg` doesn't match is ignored.
    let out = uses("link_arg_cfg");
    assert!(out.is_empty(), "rustc ran a linker: {out}");
}

/// rustc links the bitcode of static libraries itself, so it reports one that
/// is missing.
fn check_native_libs() {
    rustc_bpf("prog.rs", &["-lstatic=foo"])
        .run_fail()
        .assert_stderr_contains("could not find native static library `foo`");
}
