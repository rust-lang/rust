//! Link a two-crate eBPF program with `ld.lld` instead of `bpf-linker`.
//!
//! `-C linker-flavor=ld.lld` switches BPF targets from the default
//! `bpf-linker` to `ld.lld`.
//!
//! - It links with `-r`, since libbpf loads relocatable objects, and with
//!   `--no-gc-sections`, since `-r` has no entry point to keep sections alive.
//! - It forces fat LTO, so every crate is merged into one LLVM module,
//!   internalized and stripped of unused code before `ld.lld` sees it.
//!
//! This test links the program and checks that its BTF holds the types of
//! both crates.
//!
//! BPF support in `ld.lld` requires LLVM 24 or later, so the test needs such
//! an `ld.lld` in `$LLVM_BIN_DIR`. GNU `ld` is not supported.

//@ min-llvm-version: 24
//@ needs-llvm-components: bpf
//@ ignore-backends: gcc

use std::path::{Path, PathBuf};

use run_make_support::llvm::llvm_bin_dir;
use run_make_support::{
    llvm_filecheck, llvm_objcopy, python_command, rfs, rustc, rustc_minicore, source_root,
};

const TARGET: &str = "bpfel-unknown-none";

fn main() {
    let lld = llvm_bin_dir().join("ld.lld");
    assert!(lld.exists(), "this test needs ld.lld from LLVM 24+ at {}", lld.display());

    // The stable spelling.
    let obj = build("stable", &lld, &["-Clinker-flavor=ld.lld"], "2");
    check_btf(&obj);

    // The unstable spelling resolves to the same flavor.
    let obj = build("gnu-lld", &lld, &["-Zunstable-options", "-Clinker-flavor=gnu-lld"], "2");
    check_btf(&obj);

    // LTO is forced: asking for none still yields a single merged module.
    let obj = build("lto-no", &lld, &["-Clinker-flavor=ld.lld", "-Clto=no"], "2");
    check_btf(&obj);

    // Without debug info there is no BTF, but the link must still work.
    build("no-debuginfo", &lld, &["-Clinker-flavor=ld.lld"], "0");
}

/// Build minicore, `helpers` and `prog` into `name/` and link the program.
/// Returns the linked object.
fn build(name: &str, lld: &Path, flags: &[&str], debuginfo: &str) -> PathBuf {
    let dir = PathBuf::from(name);
    rfs::create_dir_all(&dir);

    rustc_minicore().target(TARGET).opt_level("2").out_dir(&dir).run();

    rustc()
        .target(TARGET)
        .opt_level("2")
        .debuginfo(debuginfo)
        .input("helpers.rs")
        .out_dir(&dir)
        .extern_("minicore", dir.join("libminicore.rlib"))
        .run();

    let obj = dir.join("prog.o");
    rustc()
        .target(TARGET)
        .opt_level("2")
        .debuginfo(debuginfo)
        .crate_type("bin")
        .input("prog.rs")
        .output(&obj)
        .extern_("minicore", dir.join("libminicore.rlib"))
        .extern_("helpers", dir.join("libhelpers.rlib"))
        .library_search_path(&dir)
        .linker(lld.to_str().unwrap())
        .args(flags)
        .run();
    obj
}

fn check_btf(obj: &Path) {
    let dir = obj.parent().unwrap();
    let btf_path = dir.join("prog.btf");
    llvm_objcopy().dump_section(".BTF", &btf_path).arg(obj).arg(dir.join("scratch.o")).run();

    let dump = python_command().arg(print_btf_script()).arg(&btf_path).run().stdout_utf8();
    llvm_filecheck().patterns("prog.rs").check_prefix("CHECK-BTF").stdin_buf(dump).run();
}

/// LLVM's `print_btf.py`, which prints BTF like `bpftool btf dump`.
fn print_btf_script() -> PathBuf {
    source_root().join("src/llvm-project/llvm/test/CodeGen/BPF/BTF/print_btf.py")
}
