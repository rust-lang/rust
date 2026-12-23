//! Link eBPF programs in rustc, the default for BPF targets, and check the
//! objects it produces.

//@ min-llvm-version: 24
//@ needs-llvm-components: bpf
//@ ignore-backends: gcc cranelift

use std::path::{Path, PathBuf};

use run_make_support::object::{self, Object};
use run_make_support::{
    Rustc, llvm_ar, llvm_filecheck, llvm_nm, llvm_objcopy, llvm_objdump, python_command, rfs,
    rustc, rustc_minicore, source_root,
};

const BPFEL: &str = "bpfel-unknown-none";
const BPFEB: &str = "bpfeb-unknown-none";

fn main() {
    let obj = build_prog("bpfel", BPFEL, "2");
    check_btf(&obj);
    check_symbols(&obj, "prog.rs");
    assert_bpf_object(&obj, false);

    let obj = build_prog("bpfeb", BPFEB, "2");
    check_btf(&obj);
    assert_bpf_object(&obj, true);

    // Without debug info there is no BTF, but the link must still work.
    let obj = build_prog("no-debuginfo", BPFEL, "0");
    assert_bpf_object(&obj, false);
    let data = rfs::read(&obj);
    let file = object::File::parse(&*data).unwrap();
    assert!(file.section_by_name(".BTF").is_none(), "{} has BTF", obj.display());

    check_internal_symbols();
    check_compiler_builtins();
    check_static_libs();
    check_promoted_symbols();
    check_lto();
    check_llvm_args();
    check_save_temps();
    check_codegen_error();
    check_cdylib();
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

fn rustc_bpf(target: &str, input: &str, out: &Path) -> Rustc {
    rfs::create_dir_all(out.parent().unwrap());
    let core = minicore(target);
    let mut cmd = rustc();
    cmd.target(target)
        .opt_level("2")
        .input(input)
        .output(out)
        .extern_("minicore", core.join("libminicore.rlib"))
        .library_search_path(&core);
    cmd
}

fn build_prog(name: &str, target: &str, debuginfo: &str) -> PathBuf {
    let dir = Path::new(name);
    rlib(target, "helpers.rs", dir).debuginfo(debuginfo).run();

    let obj = dir.join("prog.o");
    rustc_bpf(target, "prog.rs", &obj)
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

/// rustc's internal symbols, such as the panic handler, are not needed by the
/// loader, so they become static: the kernel checks global functions on their
/// own.
fn check_internal_symbols() {
    let dir = Path::new("internal");
    rlib(BPFEL, "internal.rs", dir).run();

    let obj = dir.join("uses_internal.o");
    rustc_bpf(BPFEL, "uses_internal.rs", &obj)
        .extern_("internal", dir.join("libinternal.rlib"))
        .run();
    check_symbols(&obj, "uses_internal.rs");
}

/// Of the library calls that `compiler_builtins` defines, only those that BPF
/// code generation may call are left, as static functions. A call to one of
/// them stays a call, since BPF targets are `no_builtins`.
fn check_compiler_builtins() {
    let dir = Path::new("builtins");
    rlib(BPFEL, "builtins.rs", dir).run();

    let obj = dir.join("uses_builtins.o");
    rustc_bpf(BPFEL, "uses_builtins.rs", &obj)
        .extern_("builtins", dir.join("libbuiltins.rlib"))
        .run();
    check_symbols(&obj, "uses_builtins.rs");

    let obj = dir.join("uses_memcpy.o");
    rustc_bpf(BPFEL, "uses_memcpy.rs", &obj)
        .extern_("builtins", dir.join("libbuiltins.rlib"))
        .run();
    let dump = llvm_objdump().disassemble().input(&obj).run().stdout_utf8();
    llvm_filecheck().patterns("uses_memcpy.rs").stdin_buf(dump).run();
}

/// rustc links the bitcode of static libraries: of the crate itself, and of its
/// dependencies, whether they bundle them into their rlib or not. A library is
/// left out if its `cfg` doesn't hold, and LTO doesn't drop the libraries that
/// rlibs bundle.
fn check_static_libs() {
    let dir = Path::new("static");
    let lib = dir.join("lib");
    rfs::create_dir_all(&lib);
    let obj = dir.join("bc_helper.o");
    rustc()
        .target(BPFEL)
        .opt_level("2")
        .input("bc_helper.rs")
        .crate_type("rlib")
        .emit("obj")
        .output(&obj)
        .extern_("minicore", minicore(BPFEL).join("libminicore.rlib"))
        .run();
    // Members that aren't bitcode are ignored.
    let notes = dir.join("notes.txt");
    rfs::write(&notes, "not an object");
    llvm_ar().obj_to_ar().output_input(lib.join("libbc_helper.a"), &obj).arg(&notes).run();

    let out = dir.join("uses_static.o");
    rustc_bpf(BPFEL, "uses_static.rs", &out).library_search_path(&lib).run();
    check_symbols(&out, "uses_static.rs");

    for (cfg, prefix) in [
        ("loose", "CHECK-SYM"),
        ("packed", "CHECK-SYM"),
        ("unbundled", "CHECK-SYM"),
        ("cfg_false", "CHECK-CFG"),
    ] {
        let dep_dir = dir.join(cfg);
        rlib(BPFEL, "static_dep.rs", &dep_dir).cfg(cfg).library_search_path(&lib).run();
        for lto in ["no", "fat", "thin"] {
            let out = dep_dir.join(format!("uses_static_dep-{lto}.o"));
            let mut cmd = rustc_bpf(BPFEL, "uses_static_dep.rs", &out);
            cmd.extern_("static_dep", dep_dir.join("libstatic_dep.rlib"))
                .arg(format!("-Clto={lto}"));
            if cfg == "unbundled" {
                cmd.library_search_path(&lib);
            }
            cmd.run();
            let nm = llvm_nm().input(&out).arg("--demangle").run().stdout_utf8();
            llvm_filecheck()
                .patterns("uses_static_dep.rs")
                .check_prefix(prefix)
                .stdin_buf(nm)
                .run();
        }
    }
}

/// With `-C lto`, the crates are already merged before linking, so their rlibs
/// aren't linked again, which would define `global_helper` twice. The library
/// calls that code generation may call are still kept.
fn check_lto() {
    for lto in ["fat", "thin"] {
        let dir = PathBuf::from(format!("lto-{lto}"));
        rlib(BPFEL, "helpers.rs", &dir).run();
        rlib(BPFEL, "builtins.rs", &dir).run();
        let lto = format!("-Clto={lto}");

        let obj = dir.join("prog.o");
        rustc_bpf(BPFEL, "prog.rs", &obj)
            .arg(&lto)
            .extern_("helpers", dir.join("libhelpers.rlib"))
            .run();
        check_symbols(&obj, "prog.rs");

        let obj = dir.join("uses_builtins.o");
        rustc_bpf(BPFEL, "uses_builtins.rs", &obj)
            .arg(&lto)
            .extern_("builtins", dir.join("libbuiltins.rlib"))
            .run();
        check_symbols(&obj, "uses_builtins.rs");
    }
}

/// rustc doesn't run ThinLTO over the codegen units of a crate, since all
/// crates are optimized together when they are linked. With `-Z thinlto`, a
/// function that ThinLTO made global under a new name (`.llvm.<hash>`) keeps
/// its definition.
fn check_promoted_symbols() {
    let cases: [(&str, &[&str], &str); 2] =
        [("promoted", &[], "CHECK-SYM"), ("thinlto", &["-Zthinlto=yes"], "CHECK-THIN")];
    for (dir, args, prefix) in cases {
        let dir = Path::new(dir);
        rlib(BPFEL, "promoted.rs", dir).codegen_units(2).args(args).run();

        let obj = dir.join("uses_promoted.o");
        rustc_bpf(BPFEL, "uses_promoted.rs", &obj)
            .extern_("promoted", dir.join("libpromoted.rlib"))
            .run();
        let nm = llvm_nm().input(&obj).arg("--demangle").run().stdout_utf8();
        llvm_filecheck().patterns("uses_promoted.rs").check_prefix(prefix).stdin_buf(nm).run();
    }
}

/// `-C llvm-args` reach code generation, which then expands the copy in
/// `memcpy.rs` in order.
fn check_llvm_args() {
    let obj = Path::new("llvm-args/memcpy.o");
    rustc_bpf(BPFEL, "memcpy.rs", obj).arg("-Cllvm-args=-bpf-expand-memcpy-in-order").run();
    let dump = llvm_objdump().disassemble().input(obj).run().stdout_utf8();
    llvm_filecheck().patterns("memcpy.rs").stdin_buf(dump).run();
}

/// `-C save-temps` keeps the linked bitcode next to the object.
fn check_save_temps() {
    let obj = Path::new("save-temps/memcpy.o");
    rustc_bpf(BPFEL, "memcpy.rs", obj).arg("-Csave-temps").run();
    assert_bpf_object(obj, false);
    let bitcode = rfs::read(obj.with_extension("linked.bc"));
    assert!(bitcode.starts_with(b"BC\xC0\xDE"), "not LLVM bitcode");

    let obj = Path::new("no-save-temps/memcpy.o");
    rustc_bpf(BPFEL, "memcpy.rs", obj).run();
    assert!(!obj.with_extension("linked.bc").exists());
}

/// A code generation error, here the BPF stack limit, is reported by rustc,
/// and leaves no output behind.
fn check_codegen_error() {
    let obj = Path::new("codegen-error/big.o");
    rustc_bpf(BPFEL, "big.rs", obj)
        .run_fail()
        .assert_stderr_contains("error: ")
        .assert_stderr_contains("BPF stack limit")
        .assert_stderr_not_contains("LLVM ERROR");
    assert!(!obj.exists(), "{} was left behind", obj.display());
}

fn check_cdylib() {
    let obj = Path::new("cdylib/memcpy.o");
    rustc_bpf(BPFEL, "memcpy.rs", obj).crate_type("cdylib").run();
    assert_bpf_object(obj, false);
}

fn assert_bpf_object(path: &Path, big_endian: bool) {
    let data = rfs::read(path);
    let file = object::File::parse(&*data).unwrap();
    assert_eq!(file.architecture(), object::Architecture::Bpf, "{}", path.display());
    assert_eq!(file.kind(), object::ObjectKind::Relocatable, "{}", path.display());
    assert_eq!(file.is_little_endian(), !big_endian, "byte order of {}", path.display());
}
