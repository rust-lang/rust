//! Check which linker BPF targets use, and what `rust-lld` is passed.
//!
//! `rust-lld` from the sysroot is the default, and `bpf-linker` is used where
//! `rust-lld` can't take over. The linker is read from `--print link-args`, so
//! `bpf-linker` doesn't need to be installed. Fake sysroots provide either
//! `rust-lld` (the compiler's own, or `lld` from `$LLVM_BIN_DIR`), no
//! `rust-lld`, or a script that writes something other than bitcode.

//@ min-llvm-version: 24
//@ needs-llvm-components: bpf
//@ ignore-backends: gcc cranelift
//@ ignore-windows

use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use run_make_support::llvm::llvm_bin_dir;
use run_make_support::{Rustc, rfs, rustc, rustc_minicore};

const TARGET: &str = "bpfel-unknown-none";
const UNSTABLE: &str = "-Zunstable-options";

fn main() {
    rfs::create_dir_all("minicore");
    rustc_minicore().target(TARGET).opt_level("2").out_dir("minicore").run();
    rfs::create_dir_all("deps");

    let lld = sysroot("sysroot-lld", Some(Lld::Real));
    let empty = sysroot("sysroot-empty", None);
    let lld_path = lld_path(&lld);

    // The default, and the options that select `bpf-linker` instead.
    assert_eq!(linker(&lld, &[]), lld_path);
    assert_eq!(linker(&empty, &[]), own_lld().as_deref().unwrap_or("bpf-linker"));
    for args in [
        &["-Clinker=bpf-linker"][..],
        &[UNSTABLE, "-Clinker-flavor=bpf"],
        &[UNSTABLE, "-Clinker-features=-lld"],
        &["-Clink-arg=--btf"],
        &["-Clink-args=--btf"],
        &["-Zpre-link-arg=--btf"],
        &[UNSTABLE, "-llink-arg=--btf"],
    ] {
        assert_eq!(linker(&lld, args), "bpf-linker", "with {args:?}");
    }
    // `+lld` passes the linker arguments to `rust-lld`.
    let out =
        link_args(&lld, "prog.rs", &[UNSTABLE, "-Clinker-features=+lld", "-Clink-arg=--verbose"]);
    assert_eq!(first_arg(&out), lld_path);
    assert!(out.contains(r#""--verbose""#));

    check_lld_args(&lld);
    check_crate_link_args(&lld);
    check_unreadable_bitcode();
}

fn host() -> &'static str {
    static HOST: OnceLock<String> = OnceLock::new();
    HOST.get_or_init(|| rustc().print("host-tuple").run().stdout_utf8().trim().to_owned())
}

fn lld_path(sysroot: &Path) -> String {
    sysroot.join("lib/rustlib").join(host()).join("bin/rust-lld").to_str().unwrap().to_owned()
}

/// `rust-lld` in the compiler's own sysroot, which rustc also searches when
/// `--sysroot` is given.
fn own_lld() -> Option<String> {
    let sysroot = rustc().print("sysroot").run().stdout_utf8();
    let lld = lld_path(Path::new(sysroot.trim()));
    Path::new(&lld).is_file().then_some(lld)
}

enum Lld {
    /// The compiler's own `rust-lld`, or `lld` from `$LLVM_BIN_DIR`.
    Real,
    /// A script that writes something other than bitcode.
    Garbage,
}

fn sysroot(name: &str, lld: Option<Lld>) -> PathBuf {
    let sysroot = PathBuf::from(name);
    let bin = sysroot.join("lib/rustlib").join(host()).join("bin");
    rfs::create_dir_all(&bin);
    let script = match lld {
        None => return sysroot,
        Some(Lld::Real) => {
            let lld = own_lld().map_or_else(|| llvm_bin_dir().join("lld"), PathBuf::from);
            assert!(lld.is_file(), "{} is missing", lld.display());
            symlink(lld, bin.join("rust-lld")).unwrap();
            return sysroot;
        }
        Some(Lld::Garbage) => {
            r#"while [ $# -gt 0 ]; do
    [ "$1" = -o ] && { echo garbage > "$2"; exit 0; }
    shift
done"#
        }
    };
    let path = bin.join("rust-lld");
    rfs::write(&path, format!("#!/bin/sh\n{script}\nexit 1\n"));
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    sysroot
}

fn out_path(sysroot: &Path, input: &str) -> PathBuf {
    let dir = Path::new(sysroot.file_name().unwrap()).with_extension("out");
    dir.join(Path::new(input).with_extension("o"))
}

fn rustc_bpf(sysroot: &Path, input: &str, args: &[&str]) -> Rustc {
    let out = out_path(sysroot, input);
    rfs::create_dir_all(out.parent().unwrap());
    let mut cmd = rustc();
    cmd.sysroot(sysroot)
        .target(TARGET)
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
fn link_args(sysroot: &Path, input: &str, args: &[&str]) -> String {
    rustc_bpf(sysroot, input, args).print("link-args").run_unchecked().stdout_utf8()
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

fn linker(sysroot: &Path, args: &[&str]) -> String {
    first_arg(&link_args(sysroot, "prog.rs", args)).to_owned()
}

/// What `rust-lld` is passed for the optimization level, the target CPU,
/// `-C llvm-args` and the exported symbols.
fn check_lld_args(lld: &Path) {
    for (opt_level, lto) in [("0", 0), ("1", 1), ("2", 2), ("3", 3), ("s", 2), ("z", 2)] {
        let out = rustc_bpf(lld, "prog.rs", &[&format!("-Copt-level={opt_level}")])
            .print("link-args")
            .run()
            .stdout_utf8();
        assert!(out.contains(&format!(r#""--lto-O{lto}""#)), "-Copt-level={opt_level}: {out}");
    }

    rustc_bpf(lld, "prog.rs", &["-Ctarget-cpu=v3", "-Cllvm-args=-bpf-expand-memcpy-in-order"])
        .print("link-args")
        .run()
        .assert_stdout_contains(r#""--lto-emit-llvm""#)
        .assert_stdout_contains(r#""--export-dynamic-symbol=prog""#)
        .assert_stdout_contains(r#""--export-dynamic-symbol=LICENSE""#)
        .assert_stdout_contains(r#""-plugin-opt=mcpu=v3""#)
        .assert_stdout_contains(r#""-mllvm" "-bpf-expand-memcpy-in-order""#);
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

/// Linker arguments from a crate are only known when linking, too late to
/// choose `bpf-linker`, so rustc asks for an explicit choice.
fn check_crate_link_args(lld: &Path) {
    dep("link_arg.rs");
    dep("link_arg_cfg.rs");
    let uses = |name: &str, args: &[&str]| {
        let mut args = args.to_vec();
        let extern_ = format!("dep=deps/lib{name}.rlib");
        args.extend(["--extern", &extern_]);
        rustc_bpf(lld, "uses_dep.rs", &args)
    };

    uses("link_arg", &[])
        .run_unchecked()
        .assert_exit_code(1)
        .assert_stderr_contains("crate `link_arg` passes linker arguments")
        .assert_stderr_contains("pass `-C linker=bpf-linker` to link with `bpf-linker`");
    let out = uses("link_arg", &[UNSTABLE, "-Clinker-features=+lld"]).print("link-args").run();
    assert_eq!(first_arg(&out.stdout_utf8()), lld_path(lld));
    out.assert_stdout_contains(r#""--verbose""#);

    // The choice that the help suggests.
    let out = uses("link_arg", &["-Clinker=bpf-linker"]).print("link-args").run_unchecked();
    out.assert_stderr_not_contains("passes linker arguments");
    assert_eq!(first_arg(&out.stdout_utf8()), "bpf-linker");
    out.assert_stdout_contains(r#""--verbose""#);

    rustc_bpf(lld, "local_link_arg.rs", &[])
        .run_fail()
        .assert_stderr_contains("crate `local_link_arg` passes linker arguments");

    // A link arg whose `cfg` doesn't match is ignored, so no choice is needed.
    uses("link_arg_cfg", &[]).run();
}

/// Bitcode that rustc can't read gets an error that names `rust-lld`, and no
/// output is left behind.
fn check_unreadable_bitcode() {
    let sysroot = sysroot("sysroot-garbage", Some(Lld::Garbage));
    let obj = out_path(&sysroot, "prog.rs");
    rustc_bpf(&sysroot, "prog.rs", &[])
        .run_fail()
        .assert_stderr_contains("failed to read the BPF bitcode linked by `")
        .assert_stderr_contains("it may come from a newer LLVM than rustc's");
    assert!(!obj.exists(), "{} was left behind", obj.display());
}
