//@ needs-target-std
//@ ignore-cross-compile
//
// Regression test for rust-lang/rust#168154.
//
// `source_map` is encoded in `CrateRootUnhashed` so that `SourceFile` checksums,
// line tables, and lengths do not change a crate's SVH when only comments or
// inactive `#[cfg]` code change. Active signature, `const fn`, generic, and
// `#[inline]` body edits must still change the SVH and trigger E0460 when
// linking against a downstream crate compiled with the old version.

use run_make_support::{bin_name, diff, rfs, run, rustc};

const BASE_DEP: &str = r#"pub fn active() -> u32 { 42 }
pub const fn active_const() -> u32 { 1 }
pub fn active_generic<T>(x: T) -> T { x }
#[inline]
pub fn active_inline() -> u32 { 7 }
pub const fn caller_loc() -> (u32, u32) {
    /*aa*/ let l = std::panic::Location::caller();
    (l.line(), l.column())
}

#[cfg(any())]
pub fn inactive() -> u32 { 1 }
"#;

const COMMENT_DEP: &str = r#"pub fn active() -> u32 { 42 }
pub const fn active_const() -> u32 { 1 }
pub fn active_generic<T>(x: T) -> T { x }
#[inline]
pub fn active_inline() -> u32 { 7 }
pub const fn caller_loc() -> (u32, u32) {
    /*aa*/ let l = std::panic::Location::caller();
    (l.line(), l.column())
}

#[cfg(any())]
pub fn inactive() -> u32 { 1 }
// trailing comment with é and
// extra line
"#;

const INACTIVE_CFG_DEP: &str = r#"pub fn active() -> u32 { 42 }
pub const fn active_const() -> u32 { 1 }
pub fn active_generic<T>(x: T) -> T { x }
#[inline]
pub fn active_inline() -> u32 { 7 }
pub const fn caller_loc() -> (u32, u32) {
    /*aa*/ let l = std::panic::Location::caller();
    (l.line(), l.column())
}

#[cfg(any())]
pub fn inactive() -> u32 { 2 }
"#;

const SAME_LEN_ASCII_COMMENT_DEP: &str = r#"pub fn active() -> u32 { 42 }
pub const fn active_const() -> u32 { 1 }
pub fn active_generic<T>(x: T) -> T { x }
#[inline]
pub fn active_inline() -> u32 { 7 }
pub const fn caller_loc() -> (u32, u32) {
    /*bb*/ let l = std::panic::Location::caller();
    (l.line(), l.column())
}

#[cfg(any())]
pub fn inactive() -> u32 { 1 }
"#;

const MULTIBYTE_COMMENT_DEP: &str = r#"pub fn active() -> u32 { 42 }
pub const fn active_const() -> u32 { 1 }
pub fn active_generic<T>(x: T) -> T { x }
#[inline]
pub fn active_inline() -> u32 { 7 }
pub const fn caller_loc() -> (u32, u32) {
    /*é*/ let l = std::panic::Location::caller();
    (l.line(), l.column())
}

#[cfg(any())]
pub fn inactive() -> u32 { 1 }
"#;

const NEWLINE_COMMENT_DEP: &str = r#"pub fn active() -> u32 { 42 }
pub const fn active_const() -> u32 { 1 }
pub fn active_generic<T>(x: T) -> T { x }
#[inline]
pub fn active_inline() -> u32 { 7 }
pub const fn caller_loc() -> (u32, u32) {
    /*a
*/ let l = std::panic::Location::caller();
    (l.line(), l.column())
}

#[cfg(any())]
pub fn inactive() -> u32 { 1 }
"#;

const SIG_CHANGED_DEP: &str = r#"pub fn active() -> u64 { 42 }
pub const fn active_const() -> u32 { 1 }
pub fn active_generic<T>(x: T) -> T { x }
#[inline]
pub fn active_inline() -> u32 { 7 }
pub const fn caller_loc() -> (u32, u32) {
    /*aa*/ let l = std::panic::Location::caller();
    (l.line(), l.column())
}

#[cfg(any())]
pub fn inactive() -> u32 { 1 }
"#;

const CONST_CHANGED_DEP: &str = r#"pub fn active() -> u32 { 42 }
pub const fn active_const() -> u32 { 2 }
pub fn active_generic<T>(x: T) -> T { x }
#[inline]
pub fn active_inline() -> u32 { 7 }
pub const fn caller_loc() -> (u32, u32) {
    /*aa*/ let l = std::panic::Location::caller();
    (l.line(), l.column())
}

#[cfg(any())]
pub fn inactive() -> u32 { 1 }
"#;

const GENERIC_CHANGED_DEP: &str = r#"pub fn active() -> u32 { 42 }
pub const fn active_const() -> u32 { 1 }
pub fn active_generic<T>(x: T) -> T { let _ = &x; x }
#[inline]
pub fn active_inline() -> u32 { 7 }
pub const fn caller_loc() -> (u32, u32) {
    /*aa*/ let l = std::panic::Location::caller();
    (l.line(), l.column())
}

#[cfg(any())]
pub fn inactive() -> u32 { 1 }
"#;

const INLINE_CHANGED_DEP: &str = r#"pub fn active() -> u32 { 42 }
pub const fn active_const() -> u32 { 1 }
pub fn active_generic<T>(x: T) -> T { x }
#[inline]
pub fn active_inline() -> u32 { 8 }
pub const fn caller_loc() -> (u32, u32) {
    /*aa*/ let l = std::panic::Location::caller();
    (l.line(), l.column())
}

#[cfg(any())]
pub fn inactive() -> u32 { 1 }
"#;

const MID_SRC: &str = r#"pub fn call_all() -> (u32, (u32, u32)) {
    const LOC: (u32, u32) = dep::caller_loc();
    (dep::active() + dep::active_const() + dep::active_generic(1u32) + dep::active_inline(), LOC)
}
"#;

const APP_SRC: &str = r#"fn main() {
    let (_, loc) = mid::call_all();
    assert_eq!(loc, dep::caller_loc());
}
"#;

fn svh(rlib: &str) -> String {
    let dump = rustc().arg("-Zls=root").input(rlib).run().stdout_utf8();
    dump.lines()
        .find(|line| line.starts_with("hash "))
        .expect("`-Zls=root` printed no `hash` line")
        .to_owned()
}

fn build_dep(dir: &str, src: &str) -> (String, String) {
    rfs::create_dir(dir);
    rfs::write("dep.rs", src);
    rustc().input("dep.rs").crate_name("dep").crate_type("rlib").out_dir(dir).run();
    let rlib = format!("{dir}/libdep.rlib");
    let hash = svh(&rlib);
    (rlib, hash)
}

fn link_app_cmd(dep_dir: &str, out_dir: &str) -> run_make_support::Rustc {
    rfs::create_dir(out_dir);
    let mut cmd = rustc();
    cmd.input("app.rs")
        .crate_name("app")
        .crate_type("bin")
        .extern_("mid", "mid/libmid.rlib")
        .extern_("dep", format!("{dep_dir}/libdep.rlib"))
        .arg(format!("-Ldependency={dep_dir}"))
        .out_dir(out_dir);
    cmd
}

fn main() {
    rfs::write("mid.rs", MID_SRC);
    rfs::write("app.rs", APP_SRC);

    let (base_rlib, base_svh) = build_dep("dep_base", BASE_DEP);

    rfs::create_dir("mid");
    rustc()
        .input("mid.rs")
        .crate_name("mid")
        .crate_type("rlib")
        .extern_("dep", &base_rlib)
        .out_dir("mid")
        .run();

    // (a) Trailing comments, inactive `#[cfg]` edits, and same-byte-length ASCII
    // comments that preserve `(line, column)` keep SVH identical and relink with 0 E0460.
    for (name, src) in [
        ("comment", COMMENT_DEP),
        ("inactive_cfg", INACTIVE_CFG_DEP),
        ("same_len_ascii", SAME_LEN_ASCII_COMMENT_DEP),
    ] {
        let dep_dir = format!("dep_{name}");
        let (_, new_svh) = build_dep(&dep_dir, src);
        diff().expected_text("base", &base_svh).actual_text(name, &new_svh).run();

        let out_dir = format!("app_{name}");
        link_app_cmd(&dep_dir, &out_dir).run();
        run(&format!("{out_dir}/{}", bin_name("app")));
    }

    // (b) Active signature, `const fn`, generic, `#[inline]`, and same-byte-length
    // multibyte/newline comment edits that shift `Location::caller()` `(line, column)`
    // must change SVH and trigger E0460 against the cached `mid.rlib`.
    for (name, src) in [
        ("sig", SIG_CHANGED_DEP),
        ("const", CONST_CHANGED_DEP),
        ("generic", GENERIC_CHANGED_DEP),
        ("inline", INLINE_CHANGED_DEP),
        ("multibyte_comment", MULTIBYTE_COMMENT_DEP),
        ("newline_comment", NEWLINE_COMMENT_DEP),
    ] {
        let dep_dir = format!("dep_{name}");
        let (_, new_svh) = build_dep(&dep_dir, src);
        diff().expected_text("base", &base_svh).actual_text(name, &new_svh).run_fail();

        link_app_cmd(&dep_dir, &format!("app_{name}")).run_fail().assert_stderr_contains("E0460");
    }

    // (c) Remapped source file paths are still hashed via `source_file_names`:
    // same virtual prefix from two directories yields the same SVH, while a
    // different virtual prefix yields a different SVH.
    rfs::create_dir("src_a");
    rfs::create_dir("src_b");
    rfs::write("src_a/dep.rs", BASE_DEP);
    rfs::write("src_b/dep.rs", BASE_DEP);

    let build_remapped = |src_dir: &str, virtual_prefix: &str, out_dir: &str| {
        rfs::create_dir(out_dir);
        rustc()
            .input(format!("{src_dir}/dep.rs"))
            .crate_name("dep")
            .crate_type("rlib")
            .arg(format!("--remap-path-prefix={src_dir}={virtual_prefix}"))
            .out_dir(out_dir)
            .run();
        svh(&format!("{out_dir}/libdep.rlib"))
    };

    let remap_a = build_remapped("src_a", "/virtual", "dep_remap_a");
    let remap_b = build_remapped("src_b", "/virtual", "dep_remap_b");
    let remap_other = build_remapped("src_a", "/other", "dep_remap_other");

    diff().expected_text("remap_a", &remap_a).actual_text("remap_b", &remap_b).run();
    diff().expected_text("remap_a", &remap_a).actual_text("remap_other", &remap_other).run_fail();
}
