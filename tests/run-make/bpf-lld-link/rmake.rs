//! Link eBPF programs with `rust-lld`, the default linker for BPF targets, and
//! check the objects it produces.
//!
//! The test sysroot holds the compiler's own `rust-lld`, or `lld` from
//! `$LLVM_BIN_DIR`, so that the default path is taken with an `lld` that can
//! link BPF bitcode.

//@ min-llvm-version: 24
//@ needs-llvm-components: bpf
//@ ignore-backends: gcc cranelift
//@ ignore-windows

use std::env;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};

use run_make_support::llvm::llvm_bin_dir;
use run_make_support::object::{self, Object};
use run_make_support::{
    Rustc, llvm_filecheck, llvm_nm, llvm_objcopy, llvm_objdump, python_command, rfs, rustc,
    rustc_minicore, source_root,
};

const BPFEL: &str = "bpfel-unknown-none";
const BPFEB: &str = "bpfeb-unknown-none";

fn main() {
    let sysroot = sysroot_with_lld();

    let obj = build_prog("bpfel", &sysroot, BPFEL, "2");
    check_btf(&obj);
    check_symbols(&obj, "prog.rs");
    assert_bpf_object(&obj, false);

    let obj = build_prog("bpfeb", &sysroot, BPFEB, "2");
    check_btf(&obj);
    assert_bpf_object(&obj, true);

    // Without debug info there is no BTF, but the link must still work.
    let obj = build_prog("no-debuginfo", &sysroot, BPFEL, "0");
    assert_bpf_object(&obj, false);
    let data = rfs::read(&obj);
    let file = object::File::parse(&*data).unwrap();
    assert!(file.section_by_name(".BTF").is_none(), "{} has BTF", obj.display());

    check_path_lookup();
    check_internal_symbols(&sysroot);
    check_compiler_builtins(&sysroot);
    check_promoted_symbols(&sysroot);
    check_llvm_args(&sysroot);
    check_save_temps(&sysroot);
    check_codegen_error(&sysroot);
    check_cdylib(&sysroot);
}

fn host() -> String {
    rustc().print("host-tuple").run().stdout_utf8().trim().to_owned()
}

fn lld() -> PathBuf {
    let lld = own_lld().unwrap_or_else(|| llvm_bin_dir().join("lld"));
    assert!(lld.is_file(), "{} is missing", lld.display());
    lld
}

/// `rust-lld` in the compiler's own sysroot, which rustc also searches when
/// `--sysroot` is given.
fn own_lld() -> Option<PathBuf> {
    let sysroot = rustc().print("sysroot").run().stdout_utf8();
    let lld = Path::new(sysroot.trim()).join("lib/rustlib").join(host()).join("bin/rust-lld");
    lld.is_file().then_some(lld)
}

fn sysroot_with_lld() -> PathBuf {
    let sysroot = PathBuf::from("sysroot");
    let bin = sysroot.join("lib/rustlib").join(host()).join("bin");
    rfs::create_dir_all(&bin);
    symlink(lld(), bin.join("rust-lld")).unwrap();
    sysroot
}

fn minicore(target: &str) -> PathBuf {
    let dir = PathBuf::from(format!("minicore-{target}"));
    if !dir.exists() {
        rfs::create_dir_all(&dir);
        rustc_minicore().target(target).opt_level("2").out_dir(&dir).run();
    }
    dir
}

fn rlib(target: &str, input: &str, dir: &Path) -> Rustc {
    rfs::create_dir_all(dir);
    let mut cmd = rustc();
    cmd.target(target)
        .opt_level("2")
        .input(input)
        .out_dir(dir)
        .extern_("minicore", minicore(target).join("libminicore.rlib"));
    cmd
}

fn rustc_bpf(sysroot: &Path, target: &str, input: &str, out: &Path) -> Rustc {
    rfs::create_dir_all(out.parent().unwrap());
    let core = minicore(target);
    let mut cmd = rustc();
    cmd.sysroot(sysroot)
        .target(target)
        .opt_level("2")
        .input(input)
        .output(out)
        .extern_("minicore", core.join("libminicore.rlib"))
        .library_search_path(&core);
    cmd
}

fn build_prog(name: &str, sysroot: &Path, target: &str, debuginfo: &str) -> PathBuf {
    let dir = Path::new(name);
    rlib(target, "helpers.rs", dir).debuginfo(debuginfo).run();

    let obj = dir.join("prog.o");
    rustc_bpf(sysroot, target, "prog.rs", &obj)
        .debuginfo(debuginfo)
        .extern_("helpers", dir.join("libhelpers.rlib"))
        .run();
    obj
}

fn check_btf(obj: &Path) {
    let btf_path = obj.parent().unwrap().join("prog.btf");
    llvm_objcopy().dump_section(".BTF", &btf_path).arg(obj).arg("/dev/null").run();

    let print_btf = source_root().join("src/llvm-project/llvm/test/CodeGen/BPF/BTF/print_btf.py");
    let dump = python_command().arg(print_btf).arg(&btf_path).run().stdout_utf8();
    llvm_filecheck().patterns("prog.rs").check_prefix("CHECK-BTF").stdin_buf(dump).run();
}

fn check_symbols(obj: &Path, source: &str) {
    let nm = llvm_nm().input(obj).arg("--demangle").run().stdout_utf8();
    llvm_filecheck().patterns(source).check_prefix("CHECK-SYM").stdin_buf(nm).run();
}

/// With `-C linker-features=+lld` and no `rust-lld` in the sysroot, it is
/// looked up in `PATH`.
fn check_path_lookup() {
    if own_lld().is_some() {
        return;
    }
    let sysroot = PathBuf::from("sysroot-empty");
    rfs::create_dir_all(&sysroot);
    let tools = env::current_dir().unwrap().join("tools");
    rfs::create_dir_all(&tools);
    symlink(lld(), tools.join("rust-lld")).unwrap();

    let obj = Path::new("path-lookup/memcpy.o");
    rustc_bpf(&sysroot, BPFEL, "memcpy.rs", obj)
        .env("PATH", format!("{}:{}", tools.display(), env::var("PATH").unwrap_or_default()))
        .args(&["-Zunstable-options", "-Clinker-features=+lld"])
        .print("link-args")
        .run()
        .assert_stdout_contains(r#""rust-lld" "-flavor""#);
    assert_bpf_object(obj, false);
}

/// rustc's internal symbols, such as the panic handler, are not needed by the
/// loader, so they become static: the kernel checks global functions on their
/// own.
fn check_internal_symbols(sysroot: &Path) {
    let dir = Path::new("internal");
    rlib(BPFEL, "internal.rs", dir).run();

    let obj = dir.join("uses_internal.o");
    rustc_bpf(sysroot, BPFEL, "uses_internal.rs", &obj)
        .extern_("internal", dir.join("libinternal.rlib"))
        .run();
    check_symbols(&obj, "uses_internal.rs");
}

/// LTO keeps every library call that `compiler_builtins` defines. Only those
/// that BPF code generation may call are left, as static functions.
fn check_compiler_builtins(sysroot: &Path) {
    let dir = Path::new("builtins");
    rlib(BPFEL, "builtins.rs", dir).run();

    let obj = dir.join("uses_builtins.o");
    rustc_bpf(sysroot, BPFEL, "uses_builtins.rs", &obj)
        .extern_("builtins", dir.join("libbuiltins.rlib"))
        .run();
    check_symbols(&obj, "uses_builtins.rs");
}

/// rustc doesn't run ThinLTO over the codegen units of a crate, since `lld`
/// optimizes all crates together. With `-Z thinlto`, a function that ThinLTO
/// made global under a new name (`.llvm.<hash>`) keeps its definition. A summary
/// in the bitcode would keep its GUID from before the rename, which its callers
/// no longer use, so `lld` would drop it.
fn check_promoted_symbols(sysroot: &Path) {
    let cases: [(&str, &[&str], &str); 2] =
        [("promoted", &[], "CHECK-SYM"), ("thinlto", &["-Zthinlto=yes"], "CHECK-THIN")];
    for (dir, args, prefix) in cases {
        let dir = Path::new(dir);
        rlib(BPFEL, "promoted.rs", dir).codegen_units(2).args(args).run();

        let obj = dir.join("uses_promoted.o");
        rustc_bpf(sysroot, BPFEL, "uses_promoted.rs", &obj)
            .extern_("promoted", dir.join("libpromoted.rlib"))
            .run();
        let nm = llvm_nm().input(&obj).arg("--demangle").run().stdout_utf8();
        llvm_filecheck().patterns("uses_promoted.rs").check_prefix(prefix).stdin_buf(nm).run();
    }
}

/// `-C llvm-args` reach code generation, which then expands the copy in
/// `memcpy.rs` in order.
fn check_llvm_args(sysroot: &Path) {
    let obj = Path::new("llvm-args/memcpy.o");
    rustc_bpf(sysroot, BPFEL, "memcpy.rs", obj)
        .arg("-Cllvm-args=-bpf-expand-memcpy-in-order")
        .run();
    let dump = llvm_objdump().disassemble().input(obj).run().stdout_utf8();
    llvm_filecheck().patterns("memcpy.rs").stdin_buf(dump).run();
}

/// `-C save-temps` keeps the bitcode linked by `rust-lld` next to the object.
fn check_save_temps(sysroot: &Path) {
    let obj = Path::new("save-temps/memcpy.o");
    rustc_bpf(sysroot, BPFEL, "memcpy.rs", obj).arg("-Csave-temps").run();
    assert_bpf_object(obj, false);
    let bitcode = rfs::read(obj.with_extension("linked.bc"));
    assert!(bitcode.starts_with(b"BC\xC0\xDE"), "not LLVM bitcode");

    let obj = Path::new("no-save-temps/memcpy.o");
    rustc_bpf(sysroot, BPFEL, "memcpy.rs", obj).run();
    assert!(!obj.with_extension("linked.bc").exists());
}

/// A code generation error, here the BPF stack limit, is reported by rustc,
/// and leaves no output behind.
fn check_codegen_error(sysroot: &Path) {
    let obj = Path::new("codegen-error/big.o");
    rustc_bpf(sysroot, BPFEL, "big.rs", obj)
        .run_fail()
        .assert_stderr_contains("error: ")
        .assert_stderr_contains("BPF stack limit")
        .assert_stderr_not_contains("LLVM ERROR");
    assert!(!obj.exists(), "{} was left behind", obj.display());
}

fn check_cdylib(sysroot: &Path) {
    let obj = Path::new("cdylib/memcpy.o");
    rustc_bpf(sysroot, BPFEL, "memcpy.rs", obj).crate_type("cdylib").run();
    assert_bpf_object(obj, false);
}

fn assert_bpf_object(path: &Path, big_endian: bool) {
    let data = rfs::read(path);
    let file = object::File::parse(&*data).unwrap();
    assert_eq!(file.architecture(), object::Architecture::Bpf, "{}", path.display());
    assert_eq!(file.kind(), object::ObjectKind::Relocatable, "{}", path.display());
    assert_eq!(file.is_little_endian(), !big_endian, "byte order of {}", path.display());
}
